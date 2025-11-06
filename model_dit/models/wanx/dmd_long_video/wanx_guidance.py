
from typing import Any, Dict, Tuple
import torch
import torch.nn as nn
import copy
import types
from omegaconf import DictConfig
from torch.nn import functional as F
import os
import torch.distributed

import random
from model_dit.utils.loss import compute_density_for_timestep_sampling, compute_loss_weighting_for_sd3
from model_dit.models.wanx.dmd_long_video.wanx_forward_14B import classify_forward as classify_forward_14B
from model_dit.models.wanx.dmd_long_video.wanx_forward_1p3B import classify_forward as classify_forward_1p3B
from model_dit.models.wanx.dmd_long_video.lora import replace_linear_with_lora, lora_false, lora_true, weak_lora
from model_dit.models.wanx.modules.model import WanModel, Head


def get_x0_from_velocity(sample, model_output, timesteps, scheduler):
    # noisy_latent - sigmas * fake_noise_pred
    sigma = (timesteps) / scheduler.config.num_train_timesteps
    alpha = 1 - sigma  
    B = sample.shape[0]
    pred_original_sample = sample - sigma.view(B, 1, 1, 1, 1) * model_output # TODO (DMD2): = alpha_t x_0 + sigma_t x_1 - sigma_t x_1 + sigma_t x_0
    return pred_original_sample


def predict_noise_or_velocity(dit, 
                              noisy_latents,
                              ref_image_latents, 
                              context,
                              clip_fea,
                              seq_len,
                              audio_feature,
                              timesteps, 
                              scheduler, 
                              guidance_scale=1.0, 
                              return_velocity=True):
    CFG_GUIDANCE = guidance_scale != 1.0
    sigma = (timesteps) / scheduler.config.num_train_timesteps
    B = noisy_latents.shape[0]
    
    if CFG_GUIDANCE:
        neg_context = copy.deepcopy(dit.neg_prompt_embed)
        neg_context = [neg_context.to(device=dit.device, dtype=dit.dtype)]
        context_null = neg_context

        batch_size = noisy_latents.shape[0]
        guidance_scale1 = torch.clip(torch.randn(batch_size, device=noisy_latents.device) * 0.25 + guidance_scale, 0, 100)
        if audio_feature is not None:
            audio_tag = True
        else:
            audio_tag = False

        if not audio_tag:
            text_uncond = dit([noisy_latents[0]],
                            t=timesteps, 
                            context=context_null,
                            seq_len=seq_len)
            text_uncond = torch.stack(text_uncond, dim=0)
            text_cond = dit([noisy_latents[0]], 
                            t=timesteps, 
                            context=context, 
                            seq_len=seq_len)
            text_cond = torch.stack(text_cond, dim=0)
            if timesteps > 750:
                ve_A = (text_cond - text_uncond) * torch.clip(guidance_scale1, 1, 100) * 1.5 + text_uncond
            else:
                ve_A = (text_cond - text_uncond) * torch.clip(guidance_scale1, 1, 100) * (5/6) + text_uncond
            noise_pred = ve_A
        else:
            text_uncond = dit([noisy_latents[0]],
                            t=timesteps, 
                            context=context_null,
                            seq_len=seq_len, 
                            audio_feature=audio_feature,
                            txt_uncond=None)
            text_uncond = torch.stack(text_uncond, dim=0)
            text_cond = dit([noisy_latents[0]], 
                            t=timesteps, 
                            context=context, 
                            seq_len=seq_len, 
                            audio_feature=audio_feature,
                            txt_uncond=None)
            text_cond = torch.stack(text_cond, dim=0)
            audio_uncond_text_uncond = dit([noisy_latents[0]], 
                            t=timesteps, 
                            context=context_null,
                            seq_len=seq_len, 
                            audio_feature=torch.zeros_like(audio_feature),
                            txt_uncond=None)
            audio_uncond_text_uncond = torch.stack(audio_uncond_text_uncond, dim=0)
            ve_A = (text_cond - audio_uncond_text_uncond) * torch.clip(guidance_scale1, 1, 100) +audio_uncond_text_uncond #+ (text_uncond - audio_uncond_text_uncond) * torch.clip(guidance_scale1, 1, 100) + audio_uncond_text_uncond
            noise_pred = ve_A

    else:
        if audio_feature is not None:
            audio_tag = True
        else:
            audio_tag = False
        if not audio_tag:
            noise_pred = dit([noisy_latents[0]], 
                            t=timesteps, 
                            context=context, 
                            seq_len=seq_len)
            noise_pred = torch.stack(noise_pred, dim=0)        
        else:
            noise_pred = dit([noisy_latents[0]], 
                            t=timesteps, 
                            context=context, 
                            seq_len=seq_len, 
                            audio_feature=audio_feature,
                            txt_uncond=None)
            noise_pred = torch.stack(noise_pred, dim=0)
    if return_velocity:
        return noise_pred
    else:
        velocity_pred = noise_pred  # z_1 - z_0 (sigma_t z_1 + alpha_t z_0)
        return velocity_pred * sigma.view(B, 1, 1, 1, 1) + noisy_latents

class EasyDisDiT(nn.Module):
    def __init__(self, new_head):
        super().__init__()
        self.conv1 = nn.Conv3d(16, 64, 3, 1, 1)
        self.silu = nn.SiLU()
        self.conv2 = nn.Conv3d(64, 256, 3, 1, 1)
        self.conv3 = nn.Conv3d(256, 1024, 1, 1, 0)
        self.shortcut = nn.Conv3d(16, 1024, 5, 1, 2)
        self.larger_norm1 = nn.LayerNorm(64)
        self.larger_norm2 = nn.LayerNorm(256)
        self.larger_norm3 = nn.LayerNorm(1024)
        self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.flatten = nn.Flatten(start_dim=1, end_dim=-1)
        self.new_head = new_head
        self.linear = nn.Linear(1024, 1)
    
    def forward(self, x):
        _ori_x = x
        x = self.conv1(x)
        x = self.silu(x)
        x = x.permute(0, 2, 3, 4, 1)
        x = self.larger_norm1(x)
        x = x.permute(0, 4, 1, 2, 3)
        x = self.conv2(x)
        x = self.silu(x)
        x = x.permute(0, 2, 3, 4, 1)
        x = self.larger_norm2(x)
        x = x.permute(0, 4, 1, 2, 3)
        x = self.conv3(x)
        x = self.silu(x)
        x = x.permute(0, 2, 3, 4, 1)
        x = self.larger_norm3(x)
        x = x.permute(0, 4, 1, 2, 3)
        x = x + self.shortcut(_ori_x)
        x = self.pool(x)
        x = self.flatten(x)
        x = self.linear(x)
        return x

def sst_load_state_dict(pretrained_model_path):
    def modify_state_dict(state_dict):  # TODO (DMD2): debug
        new_state_dict = {}
        crucial_key = ["vae", "module"]     
        crucial_dict = [dict(), dict()]
        if any("wanx_unimodel.guidance_model.feedforward_model." in key for key in state_dict.keys()):
            tag = 1
        else:
            tag = 0
        for key, value in state_dict.items():
            if tag == 1:
                if "wanx_unimodel.guidance_model.feedforward_model." in key:
                    new_key = key.replace("wanx_unimodel.guidance_model.feedforward_model.", "")
                    crucial_dict[1][new_key] = value
                elif "vae." in key:
                    new_key = key.replace("vae.", "")
                    crucial_dict[0][new_key] = value  
                else:
                    new_state_dict[key] = value
            else:
                if "model." in key:
                    new_key = key[6:]
                    if not new_key in crucial_dict[1]:
                        crucial_dict[1][new_key] = value
                elif "model_ema." in key:
                    new_key = key[10:]
                    crucial_dict[1][new_key] = value
                elif "vae." in key:
                    new_key = key.replace("vae.", "")
                    crucial_dict[0][new_key] = value  
                else:
                    new_state_dict[key] = value
        new_state_dict[crucial_key[0]] = crucial_dict[0]
        new_state_dict[crucial_key[1]] = crucial_dict[1]
        return new_state_dict

    load_keys = ["state_dict", "module", 'generator']
    try:
        model_path = os.path.join(pretrained_model_path, "mp_rank_00_model_states.pt")
        state_dict = torch.load(model_path, map_location="cpu")
    except:
        try:
            model_path = os.path.join(pretrained_model_path, "pytorch_model.bin") if not pretrained_model_path.endswith(".pth") else pretrained_model_path
            state_dict = torch.load(model_path, map_location="cpu")
        except:
            model_path = pretrained_model_path
            state_dict = torch.load(model_path, map_location="cpu")
            
    for load_key in load_keys:
        if load_key in state_dict:
            state_dict = state_dict[load_key]
            break
        else:
            print(f"### WanX 3D Transformer: missing key: {load_key} in the checkpoint: {model_path}.")
    _state_dict  = modify_state_dict(state_dict)["module"] # TODO DEBUG
    if not len(_state_dict.keys()) == 0:
        state_dict = _state_dict
    return state_dict


class WANXGuidance(nn.Module):
    def __init__(self, config: DictConfig, train_noise_scheduler, device, feedforward_model):
        super().__init__()
        self.config = config 
        self.gan_alone = config.dmd.gan_alone 
        self.feedforward_model = feedforward_model
        self.train_noise_scheduler = train_noise_scheduler
        self.device = device
        self.global_rank = getattr(torch.distributed.get_rank() if torch.distributed.is_initialized() else 0, 'global_rank', 0)
        
        self.real_dit = self._load_model_distributed(config)
        
        if self.global_rank == 0:
            print("[WANXGuidance]Loading neg_prompt_embed on rank 0...")
            neg_prompt_embed = torch.load(config.model.neg_prompt_embed_path).to(device="cpu", dtype=eval(config.model.dtype))
            print(f"[WANXGuidance]neg_prompt_embed shape: {neg_prompt_embed.shape}")
            print("[WANXGuidance]neg_prompt_embed loaded successfully on rank 0")
            self._neg_prompt_embed_to_broadcast = neg_prompt_embed
        else:
            print(f"[WANXGuidance]Rank {self.global_rank}: Creating placeholder neg_prompt_embed...")
            neg_prompt_embed = torch.zeros(1, 512, device="cpu", dtype=eval(config.model.dtype))
            
        self.real_dit.neg_prompt_embed = neg_prompt_embed
        self.real_dit.gradient_checkpointing = True
        self.count_step = 0
        self.real_dit.requires_grad_(False)

        if self.config.dmd.cls_on_clean_image:
            assert self.config.dmd.cls_pre_type == "transformer"
            new_head = Head(
                dim=5120, 
                out_dim=16, 
                patch_size=(1, 2, 2), 
                eps=1e-06
            )     
            self.cls_pred_branch = EasyDisDiT(new_head=new_head) # TODO (DMD2): Using MMSingleStreamBlock as an alternative to the discriminator
            self.cls_pred_branch.requires_grad_(True)
        
        replace_linear_with_lora(self.real_dit, rank=128, weak_lora_alpha=self.config.dmd.weak_lora_alpha)
        if self.config.dmd.weak_lora:
            if self.global_rank == 0:
                print("Set weak lora!")
            weak_lora(self.real_dit, alpha=self.config.dmd.weak_lora_alpha * max(0, (1500 - self.count_step) / 1500))
        self.fake_dit = self.real_dit

        if self.gan_alone:
            del self.real_dit

        if self.config.dmd.cls_on_clean_image:
            self.fake_dit.forward = types.MethodType(
                classify_forward_14B, self.fake_dit
            ) # TODO (DMD2): [2, 63088, 3072]

        self.scheduler = self.train_noise_scheduler
        self.num_train_timesteps = self.scheduler.num_train_timesteps 
        self.min_step = float(self.config.dmd.min_step_percent * self.scheduler.num_train_timesteps)
        self.max_step = float(self.config.dmd.max_step_percent * self.scheduler.num_train_timesteps)
        
        self.real_guidance_scale = self.config.dmd.real_guidance_scale 
        self.fake_guidance_scale = self.config.dmd.fake_guidance_scale

        self.cls_on_clean_image = self.config.dmd.cls_on_clean_image 
        self.gen_cls_loss = self.config.dmd.gen_cls_loss

        self.diffusion_gan = self.config.dmd.diffusion_gan 
        self.diffusion_gan_max_timestep = self.config.dmd.diffusion_gan_max_timestep

    def on_train_start(self):
        """Called when training starts - now we can safely use distributed operations"""
        # Broadcast model weights if needed
        if hasattr(self, '_model_to_broadcast') and self._model_to_broadcast is not None:
            if torch.distributed.is_initialized():
                print(f"[WANXGuidance]Rank {self.global_rank}: Broadcasting model weights...")
                self.real_dit = self._broadcast_model_state_dict(self.real_dit, src=0)
                if self.global_rank == 0:
                    print("[WANXGuidance]Model weights broadcasted successfully")
                del self._model_to_broadcast
        
        # Broadcast neg_prompt_embed if needed
        if hasattr(self, '_neg_prompt_embed_to_broadcast') and self._neg_prompt_embed_to_broadcast is not None:
            if torch.distributed.is_initialized():
                print(f"[WANXGuidance]Rank {self.global_rank}: Broadcasting neg_prompt_embed...")
                neg_prompt_embed = self._broadcast_tensor(self._neg_prompt_embed_to_broadcast, src=0)
                self.real_dit.neg_prompt_embed = neg_prompt_embed
                if self.global_rank == 0:
                    print("[WANXGuidance]neg_prompt_embed broadcasted successfully")
                del self._neg_prompt_embed_to_broadcast

    def _load_model_distributed(self, config):
        """Load model only on rank 0 and store for later broadcast"""
        if self.global_rank == 0:
            print("[WANXGuidance]Loading model on rank 0...")
            if config.model.load_teacher_model_path.endswith(".bin") or config.model.load_teacher_model_path.endswith(".pth"):
                model = WanModel.from_dir_config(os.path.join(config.model.base_model_path))
                if config.model.load_teacher_model_path.endswith("_lightweight.bin"):
                    state_dict = torch.load(config.model.load_teacher_model_path, map_location="cpu")
                    m, u = model.load_state_dict(state_dict, strict=False)
                    print("[WANXGuidance]missing keys:", m[:10])
                    print("[WANXGuidance]unexpected keys:", u[:10])
                else:
                    state_dict = sst_load_state_dict(config.model.load_teacher_model_path)
                    m, u = model.load_state_dict(state_dict, strict=False)
                    print("[WANXGuidance]missing keys:", m[:10])
                print("[WANXGuidance]unexpected keys:", u[:10])
            else:
                model = WanModel.from_pretrained(os.path.join(config.model.load_teacher_model_path))
                print("[WANXGuidance]load model from pretrained")
            print("[WANXGuidance]Model loaded successfully on rank 0")
            self._model_to_broadcast = model
        else:
            print(f"[WANXGuidance]Rank {self.global_rank}: Creating empty model structure...")
            if config.model.load_teacher_model_path.endswith(".bin"):
                model = WanModel.from_dir_config(config.model.base_model_path)
            else:
                model = WanModel.from_pretrained(config.model.load_teacher_model_path)
        return model
    
    
    def _broadcast_model_state_dict(self, model, src=0):
        """Broadcast model state dict from src rank to all processes"""
        if not torch.distributed.is_initialized():
            return model
            
        # Get state dict from src rank
        if self.global_rank == src:
            state_dict = model.state_dict()
            # Convert state dict to a single tensor for efficient broadcasting
            state_dict_tensor = self._state_dict_to_tensor(state_dict)
            state_dict_info = {
                'shapes': {k: v.shape for k, v in state_dict.items()},
                'dtypes': {k: v.dtype for k, v in state_dict.items()},
                'keys': list(state_dict.keys())
            }
        else:
            state_dict_tensor = None
            state_dict_info = None
        
        # Broadcast state dict info
        if torch.distributed.is_initialized():
            state_dict_info = self._broadcast_object(state_dict_info, src=src)
        
        # Broadcast the concatenated tensor
        if torch.distributed.is_initialized():
            state_dict_tensor = self._broadcast_tensor(state_dict_tensor, src=src)
        
        # Reconstruct state dict on non-src processes
        if self.global_rank != src:
            state_dict = self._tensor_to_state_dict(state_dict_tensor, state_dict_info)
            model.load_state_dict(state_dict, strict=False)
            
        return model
    
    def _state_dict_to_tensor(self, state_dict):
        """Convert state dict to a single concatenated tensor"""
        tensors = []
        for key in sorted(state_dict.keys()):
            tensor = state_dict[key].flatten()
            tensors.append(tensor)
        
        # Concatenate all tensors
        concatenated = torch.cat(tensors)
        return concatenated
    
    def _tensor_to_state_dict(self, concatenated_tensor, state_dict_info):
        """Convert concatenated tensor back to state dict"""
        state_dict = {}
        start_idx = 0
        
        for key in state_dict_info['keys']:
            shape = state_dict_info['shapes'][key]
            dtype = state_dict_info['dtypes'][key]
            num_elements = torch.prod(torch.tensor(shape)).item()
            
            # Extract tensor slice
            tensor_slice = concatenated_tensor[start_idx:start_idx + num_elements]
            tensor = tensor_slice.reshape(shape).to(dtype)
            
            state_dict[key] = tensor
            start_idx += num_elements
            
        return state_dict
    
    def _broadcast_object(self, obj, src=0):
        """Broadcast a Python object from src rank to all processes"""
        if not torch.distributed.is_initialized():
            return obj
            
        # Create a list to hold the object for broadcasting
        obj_list = [obj] if self.global_rank == src else [None]
            
        # Broadcast object
        torch.distributed.broadcast_object_list(obj_list, src=src)
        return obj_list[0]  # Extract from list
    
    def _broadcast_tensor(self, tensor, src=0):
        """Broadcast a tensor from src rank to all processes"""
        if not torch.distributed.is_initialized():
            return tensor
            
        # Ensure tensor is on the correct device (GPU for distributed operations)
        if tensor is not None:
            # Get the current device from the model
            device = next(self.real_dit.parameters()).device
            tensor = tensor.to(device)
            
        # Broadcast the tensor
        torch.distributed.broadcast(tensor, src=src)
        return tensor

    def compute_cls_logits(self, 
                            video, 
                            ref_image_latents,
                            context,
                            clip_fea,
                            seq_len,
                            audio_feature,
                           ):
        # we are operating on the VAE latent space, no further normalization needed for now 
        if self.diffusion_gan:
            timesteps = torch.randint(
                0, self.diffusion_gan_max_timestep, [video.shape[0]], device=video.device, dtype=torch.long
            )
            noise = torch.randn_like(video)
            sigmas = compute_density_for_timestep_sampling(
                weighting_scheme=self.config.scheduler.weighting_scheme,
                batch_size=video.shape[0],
                logit_mean=self.config.scheduler.logit_mean,
                logit_std=self.config.scheduler.logit_std,
                mode_scale=self.config.scheduler.mode_scale,
            )
            sigmas = self.scheduler.sd3_sigma_shift(sigmas).to(device=video.device)
            timesteps = self.scheduler._sigma_to_t(sigmas).to(device=video.device)
            B = video.shape[0]
            video = sigmas.view(B, 1, 1, 1, 1) * noise + (1.0 - sigmas.view(B, 1, 1, 1, 1)) * video # TODO (DMD2): follow the implementation of file /home/efficiency/video-dit/model_dit/lightning/retiflow_CC_hunyuan_DeepSpeed.py
        else:
            timesteps = torch.zeros([video.shape[0]], dtype=torch.long, device=video.device)

        lora_false(self.fake_dit)
        # video[0][:,:1,...]  = ref_image_latents # TODO
        with torch.autocast(
                    device_type="cuda", dtype=self.fake_dit.dtype, enabled=True
                ):
            if audio_feature is not None:
                rep = self.fake_dit.forward(
                    [video.to(dtype=self.fake_dit.dtype)[0]],
                    t=timesteps, 
                    context=context, 
                    seq_len=seq_len,
                    audio_feature=audio_feature,
                    txt_uncond=None,
                    classify_mode=True,
                    new_head=self.cls_pred_branch.new_head
                )
                rep = torch.stack(rep, dim=0)  # list to tensor
            else:
                rep = self.fake_dit.forward(
                    [video.to(dtype=self.fake_dit.dtype)[0]],
                    t=timesteps, 
                    context=context, 
                    seq_len=seq_len,
                    classify_mode=True,
                    new_head=self.cls_pred_branch.new_head
                )
                rep = torch.stack(rep, dim=0)  # list to tensor

        with torch.autocast(device_type="cuda", dtype=self.fake_dit.dtype, enabled=True):
            logits = self.cls_pred_branch(rep)
        return logits

    def compute_distribution_matching_loss(
        self, 
        latents,
        ref_image_latents, # TODO (DMD2): loss for generator_loss
        real_train_dict,
    ):
        original_latents = latents
        ground_truth_latents = real_train_dict["videos"]
        context = real_train_dict["context"]
        clip_fea = real_train_dict["clip_fea"]
        seq_len = real_train_dict["seq_len"]
        audio_feature = real_train_dict["audio_feature"]
        noise = torch.randn_like(latents)
        ground_truth_velocity = (noise - original_latents)
        ground_truth_velocity_1 = (noise - ground_truth_latents)
        with torch.no_grad():
            sigmas = compute_density_for_timestep_sampling(
                weighting_scheme="standard",
                batch_size=latents.shape[0],
                logit_mean=self.config.scheduler.logit_mean,
                logit_std=self.config.scheduler.logit_std,
                mode_scale=self.config.scheduler.mode_scale,
            )
            sigmas = torch.clip(sigmas, min=self.config.dmd.min_step_percent, max=self.config.dmd.max_step_percent).to(device=latents.device)
            sigmas = self.scheduler.sd3_sigma_shift(sigmas).to(device=latents.device)
            timesteps = self.scheduler._sigma_to_t(sigmas).to(device=latents.device)
            B = latents.shape[0]
            noisy_latents = sigmas.view(B, 1, 1, 1, 1) * noise + (1.0 - sigmas.view(B, 1, 1, 1, 1)) * latents # TODO (DMD2): follow the implementation of file /home/efficiency/video-dit/model_dit/lightning/retiflow_CC_hunyuan_DeepSpeed.py
            # if count_step % 3 == 0:  # TODO: token replace
            # noisy_latents[0][:,:1,...]  = ref_image_latents  # TODO: token replace
            # run at full precision as autocast and no_grad doesn't work well together 
            lora_true(self.real_dit, alpha=1.0)
            pred_fake_velocity = predict_noise_or_velocity(
                self.real_dit, 
                noisy_latents.to(self.real_dit.dtype), 
                ref_image_latents, 
                [t.to(self.real_dit.dtype) for t in context],
                clip_fea,
                seq_len,
                audio_feature,
                timesteps,
                self.scheduler,
                guidance_scale=self.fake_guidance_scale,
                return_velocity=self.config.dmd.return_velocity,
            )
            pred_fake_image = get_x0_from_velocity(
                noisy_latents.double(), pred_fake_velocity.double(), timesteps, self.scheduler
            )
            print("SST(DEBUG) pred_fake_image", pred_fake_image.mean(), pred_fake_image.contiguous().view(-1).std(dim=0))

            if self.config.dmd.use_fp16_for_real_inference:
                lora_true(self.real_dit, alpha=self.config.dmd.weak_lora_alpha)
                pred_real_velocity = predict_noise_or_velocity(
                        self.real_dit, 
                        noisy_latents.to(torch.bfloat16), 
                        ref_image_latents, 
                        [t.to(torch.bfloat16) for t in context],
                        clip_fea,
                        seq_len,
                        audio_feature,
                        timesteps.to(torch.bfloat16),
                        self.scheduler,
                        guidance_scale=self.real_guidance_scale,
                        return_velocity=self.config.dmd.return_velocity,
                    )
            else:
                lora_true(self.real_dit, alpha=self.config.dmd.weak_lora_alpha)
                pred_real_velocity = predict_noise_or_velocity(
                        self.real_dit, 
                        noisy_latents, 
                        ref_image_latents, 
                        context,
                        clip_fea,
                        seq_len,
                        audio_feature,
                        timesteps,
                        self.scheduler,
                        guidance_scale=self.real_guidance_scale,
                        return_velocity=self.config.dmd.return_velocity,
                    )  

            pred_real_image = get_x0_from_velocity(
                noisy_latents.double(), pred_real_velocity.double(), timesteps, self.scheduler
            )
            print("SST(DEBUG) pred_real_image", pred_real_image.mean(), pred_real_image.contiguous().view(-1).std(dim=0))

            if self.config.dmd.match_in_score_function:
                p_real = (latents - pred_real_image)
                p_fake = (latents - pred_fake_image)
                grad = (p_real - p_fake) / torch.abs(p_real).mean(dim=[1, 2, 3, 4], keepdim=True) 
                grad = torch.nan_to_num(grad)
            else:
                p_real = (ground_truth_velocity - pred_real_velocity)
                p_fake = (ground_truth_velocity - pred_fake_velocity)
                grad = (p_real - p_fake) / torch.abs(p_real).mean(dim=[1, 2, 3, 4], keepdim=True)
                grad = torch.nan_to_num(grad)
                # grad = torch.clip(grad, min=_mean-_std, max=_mean+_std)
        sigma_t = (timesteps) / self.scheduler.config.num_train_timesteps     
        if self.config.dmd.match_in_score_function:
            loss = 0.5 * F.mse_loss(original_latents.double(), (original_latents-grad).detach().double(), reduction="mean")     
        else:
            loss = 0.5 * F.mse_loss(ground_truth_velocity.double(), (ground_truth_velocity-grad).detach().double(), reduction="mean")   
            loss = loss.mean(dim=list(range(1, len(loss.shape)))) # TODO (DMD2): remove this
            mse_loss_weights = compute_loss_weighting_for_sd3(
                weighting_scheme=self.config.scheduler.weighting_scheme, sigmas=sigmas
            )
            print("SST(DEBUG) mse_loss_weights", mse_loss_weights, sigmas)
            loss = (loss * mse_loss_weights.squeeze())    

        if self.config.dmd.match_with_ground_truth:
            if self.config.dmd.match_in_score_function:
                with torch.no_grad():
                    p_gt = (latents - ground_truth_latents)     
                    grad_gt = (p_gt - p_fake) / torch.abs(p_gt).mean(dim=[1, 2, 3, 4], keepdim=True)
                    grad_gt = torch.nan_to_num(grad_gt)
                loss += 0.025 * max(0, (1500 - self.count_step) / 1500) * (sigma_t).mean() * \
                    F.mse_loss(original_latents.double(), (original_latents-grad_gt).detach().double(), reduction="mean")
            else:
                with torch.no_grad():
                    p_gt = (ground_truth_velocity - ground_truth_velocity_1)
                    grad_gt = (p_gt - p_fake) /  torch.abs(p_gt).mean(dim=[1, 2, 3, 4], keepdim=True)
                    grad_gt = torch.nan_to_num(grad_gt)
                loss += 0.025 * max(0, (1500 - self.count_step) / 1500) * (sigma_t).mean() * \
                    F.mse_loss(ground_truth_velocity.double(), (ground_truth_velocity-grad_gt).detach().double(), reduction="mean")
             
        loss_dict = {
            "loss_dm": loss.mean()
        }
        print("LOGO(SST) loss_dm", loss, sigmas)
        dm_log_dict = {
            "dmtrain_noisy_latents": noisy_latents.detach().float(),
            "dmtrain_pred_real_video": pred_real_image.detach().float(),
            "dmtrain_pred_fake_video": pred_fake_image.detach().float(),
            "dmtrain_grad": grad.detach().float(),
            "dmtrain_gradient_norm": torch.norm(grad).item()
        }

        return loss_dict, dm_log_dict

    def compute_loss_fake(
        self,
        latents,
        ref_image_latents,
        context,
        clip_fea,
        seq_len,
        audio_feature,
        gt_video,
    ):        
        noise = torch.randn_like(latents)
        sigmas = compute_density_for_timestep_sampling(
            weighting_scheme=self.config.scheduler.weighting_scheme,
            batch_size=latents.shape[0],
            logit_mean=self.config.scheduler.logit_mean,
            logit_std=self.config.scheduler.logit_std,
            mode_scale=self.config.scheduler.mode_scale,
        )
        sigmas = self.scheduler.sd3_sigma_shift(sigmas).to(device=latents.device)
        timesteps = self.scheduler._sigma_to_t(sigmas).to(device=latents.device)
        B = latents.shape[0]
        noisy_latents = sigmas.view(B, 1, 1, 1, 1) * noise + (1.0 - sigmas.view(B, 1, 1, 1, 1)) * latents # TODO (DMD2): follow the implementation of file /home/efficiency/video-dit/model_dit/lightning/retiflow_CC_hunyuan_DeepSpeed.py
        # # if random.random() < 0.5:
        # noisy_latents[0][:,:1,...]  = ref_image_latents # TODO: token replace

        lora_true(self.fake_dit, alpha=1.0)
        with torch.autocast(
                    device_type="cuda", dtype=self.fake_dit.dtype, enabled=True
                ):
            fake_noise_pred = predict_noise_or_velocity(
                self.fake_dit, 
                noisy_latents, 
                ref_image_latents,
                context,
                clip_fea,
                seq_len,
                audio_feature,
                timesteps, self.scheduler, guidance_scale=1, # no guidance for training dfake 
                return_velocity=self.config.dmd.return_velocity,
            )
        fake_noise_pred = fake_noise_pred.float()
        fake_x0_pred = get_x0_from_velocity(
            noisy_latents.double(), fake_noise_pred.double(), timesteps, self.scheduler
        )
        mse_loss_weights = compute_loss_weighting_for_sd3(weighting_scheme=self.config.scheduler.weighting_scheme, sigmas=sigmas)
        target = latents
        base_loss_pre_weight = F.mse_loss(fake_x0_pred.float()[:,:,1:,...], target.float()[:,:,1:,...], reduction="none")
        base_loss = base_loss_pre_weight.mean(dim=list(range(1, len(base_loss_pre_weight.shape)))) * mse_loss_weights
        loss_fake = torch.mean(base_loss) # TODO (DMD2): This is right
        loss_dict = {
            "loss_fake_mean": loss_fake,
        }
        print("LOGO(SST) loss_fake_mean", loss_fake)
        fake_log_dict = {
            "faketrain_latents": latents.detach().float(),
            "faketrain_noisy_latents": noisy_latents.detach().float(),
        }
        return loss_dict, fake_log_dict

    def compute_generator_clean_cls_loss(
        self, 
        fake_video, 
        ref_image_latents=None, # TODO (DMD2): loss for generator_loss
        context=None,
        clip_fea=None,
        seq_len=None,
        audio_feature=None,
    ):
        loss_dict = {} 

        pred_realism_on_fake_with_grad = self.compute_cls_logits(
            fake_video, 
            ref_image_latents=ref_image_latents,
            context=context,
            clip_fea=clip_fea,
            seq_len=seq_len,
            audio_feature=audio_feature,
        )
        loss_dict["gen_cls_loss"] = F.softplus(-pred_realism_on_fake_with_grad).mean()
        print("LOGO(SST) gen_cls_loss", loss_dict["gen_cls_loss"])
        return loss_dict 

    def generator_forward(
        self,
        video,
        ref_image_latents,
        real_train_dict,
    ):
        loss_dict = {}
        log_dict = {}

        context = real_train_dict["context"]
        clip_fea = real_train_dict["clip_fea"]
        seq_len = real_train_dict["seq_len"]
        audio_feature = real_train_dict["audio_feature"]
        if not self.gan_alone:
            with torch.autocast(device_type="cuda", dtype=self.fake_dit.dtype, enabled=True):
                dm_dict, dm_log_dict = self.compute_distribution_matching_loss(
                    video, ref_image_latents, real_train_dict
                )

            loss_dict.update(dm_dict)
            log_dict.update(dm_log_dict)

        if self.cls_on_clean_image:
            with torch.autocast(device_type="cuda", dtype=self.fake_dit.dtype, enabled=True):
                clean_cls_loss_dict = self.compute_generator_clean_cls_loss(
                    video, 
                    ref_image_latents,
                    context,
                    clip_fea,
                    seq_len,
                    audio_feature,
                )
            loss_dict.update(clean_cls_loss_dict)

        return loss_dict, log_dict 

    def compute_guidance_clean_cls_loss(
            self, real_video, fake_video, 
            real_ref_image_latents, 
            fake_ref_image_latents,
            context,
            clip_fea,
            seq_len,
            audio_feature,
        ):
        pred_realism_on_real = self.compute_cls_logits(
            real_video.detach(), 
            ref_image_latents=real_ref_image_latents,
            context=context,
            clip_fea=clip_fea,
            seq_len=seq_len,
            audio_feature=audio_feature,
        )
        pred_realism_on_fake = self.compute_cls_logits(
            fake_video.detach(), 
            ref_image_latents=fake_ref_image_latents,
            context=context,
            clip_fea=clip_fea,
            seq_len=seq_len,
            audio_feature=audio_feature,
        )

        log_dict = {
            "pred_realism_on_real": torch.sigmoid(pred_realism_on_real).squeeze(dim=1).detach(),
            "pred_realism_on_fake": torch.sigmoid(pred_realism_on_fake).squeeze(dim=1).detach()
        }

        classification_loss = F.softplus(pred_realism_on_fake).mean() + F.softplus(-pred_realism_on_real).mean()
        loss_dict = {
            "guidance_cls_loss": classification_loss
        }
        print("LOGO(SST) classification_loss", classification_loss)
        return loss_dict, log_dict 

    def guidance_forward(
        self,
        video,
        ref_image_latents,
        real_train_dict=None,
    ):
        context = real_train_dict["context"]
        clip_fea = real_train_dict["clip_fea"]
        seq_len = real_train_dict["seq_len"]

        fake_dict, fake_log_dict = self.compute_loss_fake(
            video, 
            ref_image_latents,
            context,
            clip_fea,
            seq_len,
            real_train_dict["audio_feature"],
            gt_video=real_train_dict['videos']
        )

        loss_dict = fake_dict 
        log_dict = fake_log_dict

        if self.cls_on_clean_image:
            clean_cls_loss_dict, clean_cls_log_dict = self.compute_guidance_clean_cls_loss(
                real_video=real_train_dict['videos'], 
                fake_video=video,
                real_ref_image_latents=real_train_dict['ref_image_latents'],
                fake_ref_image_latents=ref_image_latents, 
                context=context,
                clip_fea=clip_fea,
                seq_len=seq_len,
                audio_feature=real_train_dict["audio_feature"]
            )
            loss_dict.update(clean_cls_loss_dict)
            log_dict.update(clean_cls_log_dict)

        return loss_dict, log_dict 

    def forward(
        self,
        generator_turn=False,
        guidance_turn=False,
        generator_data_dict=None, 
        guidance_data_dict=None
    ):    
        if generator_turn:
            loss_dict, log_dict = self.generator_forward(
                video=generator_data_dict["videos"],
                ref_image_latents=generator_data_dict["ref_image_latents"],
                real_train_dict=generator_data_dict["real_train_dict"]
            )   
        elif guidance_turn:
            loss_dict, log_dict = self.guidance_forward(
                video=guidance_data_dict["videos"],
                ref_image_latents=guidance_data_dict["ref_image_latents"],
                real_train_dict=guidance_data_dict["real_train_dict"]
            ) 
        else:
            raise NotImplementedError
        self.count_step += 1
        return loss_dict, log_dict 
