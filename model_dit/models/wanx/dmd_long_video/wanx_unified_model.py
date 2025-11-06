from model_dit.models.wanx.dmd_long_video.wanx_guidance import WANXGuidance
from model_dit.models.wanx.dmd_long_video.lora import lora_false
from model_dit.models.wanx.dmd_long_video.self_forcing_training import SelfForcingTrainingPipeline
import copy
import os
import torch
from torch import nn
import torch.nn.functional as F
from model_dit.utils.loss import compute_loss_weighting_for_sd3
from omegaconf import DictConfig
from torchvision.io import write_video
from einops import rearrange
import numpy as np
import deepspeed

from model_dit.models.wanx.dmd_long_video.lora import replace_linear_with_lora, lora_false, lora_true, weak_lora


import queue
from model_dit.models.wanx.dmd_long_video.demo_utils.constant import ZERO_VAE_CACHE

def get_x0_from_velocity(sample, model_output, timesteps, scheduler):
    sigma = timesteps / scheduler.config.num_train_timesteps
    B = sample.shape[0]
    pred_original_sample = sample - sigma.view(B, 1, 1, 1, 1) * model_output
    return pred_original_sample

class WANXUniModel(nn.Module):
    def __init__(self,
                 config: DictConfig,
                 train_noise_scheduler,
                 device,
                 feedforward_model: nn.Module, 
                 vae: nn.Module,
                 global_rank: int,
                 ):
        super().__init__()

        self.config = config
        if config.is_inference == False:
            feedforward_model.gradient_checkpointing = True
            self.guidance_model = WANXGuidance(config, train_noise_scheduler, device, feedforward_model) 
        else:
            feedforward_model.gradient_checkpointing = False
            self.guidance_model = None

        #采用lora训练
        # replace_linear_with_lora(feedforward_model, rank=128, weak_lora_alpha=1.0)
        # lora_true(feedforward_model, alpha=1.0)

        self.conditioning_timestep = self.config.dmd.conditioning_timestep

        self.denoising_timestep = self.config.dmd.denoising_timestep 
        self.num_train_timesteps = train_noise_scheduler.num_train_timesteps
        # self.noise_scheduler = self.guidance_model.scheduler

        self.noise_scheduler = train_noise_scheduler
        self.num_denoising_step = self.config.dmd.num_denoising_step
        self.feedforward_model = feedforward_model
        
        self.inference_pipeline = None
        
        self.count_step = 0
        self.use_vsa = self.config.dmd.get("use_vsa", False)

        self.device = device
        self.scheduler = copy.deepcopy(train_noise_scheduler)
        tmp_scheduler = copy.deepcopy(self.scheduler)
        if self.config.dmd.use_scheduler_sd3:
            tmp_scheduler.set_timesteps(self.num_denoising_step)
            self.denoising_step_list = tmp_scheduler.timesteps
        else:
            self.denoising_step_list = torch.tensor(
                list(range(self.denoising_timestep-1, 0, -(self.denoising_timestep//self.num_denoising_step))),
                dtype=torch.long,
                device=device
            )

        self.vae = vae
        self.network_context_manager = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        self.global_rank = global_rank
        self.dtype = torch.bfloat16

        # long video 新增
        self.feedforward_model.scheduler = self.noise_scheduler #TODO long video 新增

    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        latents = [latents.squeeze(0)]
        image = self.vae.decode(latents)[0]
        return image

    def _broadcast_object(self, obj, src=0):
        """Broadcast a Python object from src rank to all processes"""
        if not torch.distributed.is_initialized():
            return obj
            
        # Create a list to hold the object for broadcasting
        obj_list = [obj] if self.global_rank == src else [None]
            
        # Broadcast object
        torch.distributed.broadcast_object_list(obj_list, src=src)
        return obj_list[0]  #

    @torch.no_grad()
    def prepare_denoising_data(self, real_train_dict, noise, visual=False):
        assert real_train_dict is not None
        
        indices = torch.randint(
            0, self.num_denoising_step, (noise.shape[0],), device=noise.device, dtype=torch.long
        )

        timesteps = self.denoising_step_list.to(noise.device)[indices]
        ref_image_latents = real_train_dict["ref_image_latents"]
        clean_videos = real_train_dict['videos'].to(noise.device)

        B = clean_videos.shape[0]
        noise = torch.randn_like(clean_videos)
        sigmas = timesteps / 1000

        noisy_latents = sigmas.view(B, 1, 1, 1, 1) * noise + (1.0 - sigmas.view(B, 1, 1, 1, 1)) * clean_videos
        noisy_latents = noisy_latents.to(noise.dtype)

        if self.config.dmd.use_scheduler_sd3:
            pure_noise_mask = (timesteps == self.denoising_step_list[0])
        else:
            pure_noise_mask = (timesteps == (self.denoising_timestep-1))
        next_noisy_latents = noisy_latents
        next_timesteps = timesteps
        
        noisy_latents[pure_noise_mask] = noise[pure_noise_mask]
        return timesteps, sigmas, ref_image_latents, real_train_dict, noisy_latents, pure_noise_mask, next_noisy_latents, next_timesteps

    def compute_loss(self, model_pred, latents, sigmas):
        target = latents
        base_loss_pre_weight = F.mse_loss(model_pred.float(), target.float(), reduction="none")
        base_loss_pre_weight = base_loss_pre_weight.mean(dim=list(range(1, len(base_loss_pre_weight.shape))))
        mse_loss_weights = compute_loss_weighting_for_sd3(
            weighting_scheme=self.config.scheduler.weighting_scheme, sigmas=sigmas
        )
        base_loss = (base_loss_pre_weight * mse_loss_weights.squeeze())
        return base_loss.mean()


    # 得到自回归结果
    def _run_generator(self, 
                        image_or_video_shape, 
                        conditional_dict: dict,
                        compute_generator_gradient=True):
        #TODO 对于image_or_video_shape，将[batch_size, channel_size, time_size, w, h] 改为 [batch_size, time_size, channel_size, w, h]
        #TODO 为了契合self forcing框架
        image_or_video_shape = [image_or_video_shape[0], image_or_video_shape[2], image_or_video_shape[1], 
             image_or_video_shape[3], image_or_video_shape[4]]

        assert getattr(self.config.longvideo, "backward_simulation", True), "Backward simulation needs to be enabled"
        noise_shape = [image_or_video_shape[0], image_or_video_shape[1] - 1, *image_or_video_shape[2:]]
        min_num_frames = self.config.longvideo.min_num_training_frames
        max_num_frames = self.config.longvideo.num_training_frames
       
        assert max_num_frames % self.config.longvideo.num_frame_per_block == 0, f"must ensure {max_num_frames % self.config.longvideo.num_frame_per_block} == 0"
        assert min_num_frames % self.config.longvideo.num_frame_per_block == 0, f"must ensure {min_num_frames % self.config.longvideo.num_frame_per_block} == 0"
        max_num_blocks = max_num_frames // self.config.longvideo.num_frame_per_block
        min_num_blocks = min_num_frames // self.config.longvideo.num_frame_per_block
        num_generated_blocks = torch.randint(min_num_blocks, max_num_blocks + 1, (1,), device=self.device)

        num_generated_blocks = self._broadcast_object(num_generated_blocks, src=0)  #将训练长度广播出去
        num_generated_blocks = num_generated_blocks.item()
        num_generated_frames = num_generated_blocks * self.config.longvideo.num_frame_per_block # 2*3
        noise_shape[1] = num_generated_frames # 4

        output_velocity, pred_image_or_video, denoised_timestep_from, denoised_timestep_to = self._consistency_backward_simulation(
            noise=torch.randn(noise_shape,
                              device=self.device, dtype=self.dtype),
            compute_generator_gradient=compute_generator_gradient,
            **conditional_dict,
        )

        # Slice last 21 frames
        # print(f"(DEBUG) pred_image_or_video.shape: {pred_image_or_video.shape}, {self.config.longvideo.last_suffix_frames_gradient}")
        if pred_image_or_video.shape[1] > self.config.longvideo.last_suffix_frames_gradient:
            with torch.no_grad():
                # Reencode to get image latent
                latent_to_decode = pred_image_or_video[:, -(self.config.longvideo.last_suffix_frames_gradient):-(self.config.longvideo.last_suffix_frames_gradient-1), ...]
                # Deccode to video
                pixels = self.vae.decode_to_pixel(latent_to_decode)
                frame = pixels[:, -1:, ...].to(self.dtype)
                frame = rearrange(frame, "b t c h w -> b c t h w")
                # Encode frame to get image latent
                image_latent = self.vae.encode_to_latent(frame).to(self.dtype)
                # print(f"(DEBUG) image_latent.shape: {latent_to_decode.shape}, {image_latent.shape}")
            pred_image_or_video_last_21 = torch.cat([image_latent, pred_image_or_video[:, -(self.config.longvideo.last_suffix_frames_gradient-1):, ...]], dim=1)
            output_velocity_last_21 = output_velocity[:, -(self.config.longvideo.last_suffix_frames_gradient):, ...]
        else:
            pred_image_or_video_last_21 = pred_image_or_video
            output_velocity_last_21 = output_velocity

        gradient_mask = None
        pred_image_or_video_last_21 = pred_image_or_video_last_21.to(self.dtype)
        output_velocity_last_21 = output_velocity_last_21.to(self.dtype)
        return output_velocity_last_21, pred_image_or_video_last_21, gradient_mask, denoised_timestep_from, denoised_timestep_to


    def _initialize_inference_pipeline(self):
        """
        Lazy initialize the inference pipeline during the first backward simulation run.
        Here we encapsulate the inference code with a model-dependent outside function.
        We pass our FSDP-wrapped modules into the pipeline to save memory.
        """
        self.inference_pipeline = SelfForcingTrainingPipeline(
            denoising_step_list=self.denoising_step_list,
            scheduler=self.scheduler,
            generator=self.feedforward_model,
            num_frame_per_block=self.config.longvideo.num_frame_per_block,
            last_suffix_frames_gradient=self.config.longvideo.last_suffix_frames_gradient,
            same_step_across_blocks=self.config.longvideo.same_step_across_blocks,
            last_step_only=self.config.longvideo.last_step_only,
            num_max_frames=self.config.longvideo.num_training_frames,
            context_noise=self.config.longvideo.context_noise,
            frame_seq_length = self.config.longvideo.frame_seq_length
        )
        
    def _consistency_backward_simulation(
        self,
        noise: torch.Tensor,
        compute_generator_gradient = True,
        **conditional_dict: dict
    ) -> torch.Tensor:
        """
        Simulate the generator's input from noise to avoid training/inference mismatch.
        See Sec 4.5 of the DMD2 paper (https://arxiv.org/abs/2405.14867) for details.
        Here we use the consistency sampler (https://arxiv.org/abs/2303.01469)
        Input:
            - noise: a tensor sampled from N(0, 1) with shape [B, F, C, H, W] where the number of frame is 1 for images.
            - conditional_dict: a dictionary containing the conditional information (e.g. text embeddings, image embeddings).
        Output:
            - output: a tensor with shape [B, T, F, C, H, W].
            T is the total number of timesteps. output[0] is a pure noise and output[i] and i>0
            represents the x0 prediction at each timestep.
        """
        if self.inference_pipeline is None:
            self._initialize_inference_pipeline()

        return self.inference_pipeline.inference_with_trajectory(
            noise=noise, compute_generator_gradient=compute_generator_gradient, **conditional_dict
        )

    def forward(self, 
        noise, 
        ref_image_latents=None, 
        visual=False,
        real_train_dict=None,
        compute_generator_gradient=True,
        generator_turn=False,
        guidance_turn=False,
        guidance_data_dict=None    
    ):
        assert (generator_turn and not guidance_turn) or (guidance_turn and not generator_turn) 

        if generator_turn:
            timesteps, sigmas, ref_image_latents, real_train_dict, noisy_latents, pure_noise_mask, next_noisy_latents, next_timesteps = self.prepare_denoising_data(
                    real_train_dict, noise, visual
            )
            
            # noisy_latents[0][:,:1,...] = ref_image_latents
            FRAME_REPLACE = False

            if compute_generator_gradient:
                with self.network_context_manager:
                    generated_velocity, generated_video, gradient_mask, denoised_timestep_from, denoised_timestep_to = self._run_generator(
                        image_or_video_shape=noise.shape,
                        conditional_dict={"prompt_embeds": real_train_dict["context"], "seq_len": real_train_dict["seq_len"]},
                        compute_generator_gradient=compute_generator_gradient
                    )
            else:
                with torch.no_grad() and self.network_context_manager:
                    generated_velocity, generated_video, gradient_mask, denoised_timestep_from, denoised_timestep_to = self._run_generator(
                        image_or_video_shape=noise.shape,
                        conditional_dict={"prompt_embeds": real_train_dict["context"], "seq_len": real_train_dict["seq_len"]},
                        compute_generator_gradient=compute_generator_gradient
                    )

            #TODO 将ref_image_latents["videos"] 进行阶段，这是权宜之计，后续需要将这一部分加入到训练中，即_run_generator中
            target_frames = generated_video.shape[1]
            trunk_start_idx = torch.randint(0, real_train_dict["videos"].shape[2] - target_frames + 1, (1,)).item()
            trunk_end_idx = trunk_start_idx + target_frames
            print(f'(DEBUG) [SST] wanx_unified_model line 301 {real_train_dict["videos"].shape} {trunk_start_idx} {trunk_end_idx} {target_frames}')
            real_train_dict["videos"] = real_train_dict["videos"][:, :, trunk_start_idx:trunk_end_idx]

            generated_video = generated_video.float().permute(0, 2, 1, 3, 4).contiguous()
            generated_velocity = generated_velocity.float().permute(0, 2, 1, 3, 4).contiguous()

            if compute_generator_gradient:
                real_train_dict['count_step'] = self.count_step
                generator_data_dict = {
                    "videos": generated_video,
                    "ref_image_latents": ref_image_latents,
                    "real_train_dict": real_train_dict,
                    "FRAME_REPLACE": FRAME_REPLACE,
                } 
                
                loss_dict, log_dict = self.guidance_model(
                    generator_turn=True,
                    guidance_turn=False,
                    generator_data_dict=generator_data_dict
                )
                self.count_step += 1  
            else:
                loss_dict = {}
                log_dict = {} 

            log_dict["guidance_data_dict"] = {
                "videos": generated_video.detach(),
                "ref_image_latents": ref_image_latents,
                "real_train_dict": real_train_dict,
                "FRAME_REPLACE": FRAME_REPLACE,
            }

            log_dict['denoising_timestep'] = timesteps

        elif guidance_turn:
            assert guidance_data_dict is not None 
            loss_dict, log_dict = self.guidance_model(
                generator_turn=False,
                guidance_turn=True,
                guidance_data_dict=guidance_data_dict
            )   
        return loss_dict, log_dict
    

    def inference(self, noise, arg_c, arg_null, return_latents=True, low_memory=True):
        if self.inference_pipeline is None:
            self._initialize_inference_pipeline()

        all_video = []
        num_generated_frames = 0  # Number of generated (latent) frames
        
        noise = noise.permute(0,2,1,3,4)
        conditional_dict = {"prompt_embeds": arg_c['context']}

        latents = self.inference_pipeline.inference_endless(
            noise=noise,
            conditional_dict=conditional_dict,
            low_memory=low_memory,
        )   # [batch_size, timestep, channel_head, h, w]

        #convert video
        print(f'wanx_unified_model line 349 latents shape {latents.shape}....')

        video = self.vae.decode_to_pixel(latents, use_cache=False) # [batch_size, num_frames, num_channels, height, width]
        video = (video * 0.5 + 0.5).clamp(0, 1)

        current_video = rearrange(video, 'b t c h w -> b t h w c').cpu()
        all_video.append(current_video)
        num_generated_frames += latents.shape[1]

        # Final output video
        video = 255.0 * torch.cat(all_video, dim=1)

        # Clear VAE cache
        self.vae.model.clear_cache()

        if return_latents:
            return video, latents
        else:
            return video