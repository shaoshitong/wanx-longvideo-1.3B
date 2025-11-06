import os
from typing import Any, Dict, Tuple
import torch
from lightning import LightningModule, seed_everything
from omegaconf import DictConfig
from torch.nn import functional as F
from tqdm import tqdm
import torch.distributed as dist
from contextlib import contextmanager
from model_dit.utils.loss import compute_snr, compute_density_for_timestep_sampling, compute_loss_weighting_for_sd3
import random
import sys
import random, math
from model_dit.models.wanx.modules.model_casual import CausalWanModel
from model_dit.models.wanx.modules.t5 import T5EncoderModel
from model_dit.models.wanx.modules.vae import WanVAE
from model_dit.models.wanx.utils.fm_solvers import (FlowDPMSolverMultistepScheduler,
                               get_sampling_sigmas, retrieve_timesteps)
from model_dit.models.wanx.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from model_dit.models.wanx.utils.hy_solvers import FlowMatchDiscreteScheduler
from model_dit.models.wanx.utils.dmd_solvers import DMDMultistepScheduler
from torch.nn import functional as torch_F
from model_dit.models.wanx.dmd_long_video.lora import LinearWithLoRA, lora_true, LoRALayer, replace_linear_with_lora
from model_dit.models.wanx.dmd_long_video.wanx_unified_model import WANXUniModel
from model_dit.models.wanx.dmd_long_video.wanx_guidance import sst_load_state_dict
from deepspeed.utils import safe_set_local_grad

class EmoLitModule(LightningModule):
    def __init__(
        self,
        config: DictConfig,
        device=None,
    ) -> None:
        super().__init__()
        self.config = config
        self.to(device)
        self._init_model(device)
        self.step_count = 0
        self.automatic_optimization = False
        self.accumulate_grad_batches = 2
        self.norm_ratio = None
        
    def on_train_start(self) -> None:
        # Get the rank of the current process after the trainer is attached
        rank = self.global_rank

        # Set a different seed for each process
        base_seed = self.config.seed
        seed = base_seed + rank
        seed_everything(seed)
        print(f"Seed set to {seed} for process {rank}")
        
        # Now that Lightning has initialized distributed environment, do the broadcasts
        if hasattr(self, '_feedforward_state_dict') and self._feedforward_state_dict is not None:
            # Broadcast feedforward state dict
            if torch.distributed.is_initialized():
                state_dict = self._broadcast_state_dict(self._feedforward_state_dict, src=0)
                m, u = self.model.load_state_dict(state_dict, strict=False)
                if self.global_rank == 0:
                    print(f"[LIGHTNING]Rank {rank}: missing keys: {m[:10]}")
                    print(f"[LIGHTNING]Rank {rank}: unexpected keys: {u[:10]}")
                    print("[LIGHTNING]Broadcasted feedforward state dict")
                del self._feedforward_state_dict
        
        if hasattr(self, '_neg_prompt_embed') and self._neg_prompt_embed is not None:
            # Broadcast neg_prompt_embed
            if torch.distributed.is_initialized():
                neg_prompt_embed = self._broadcast_tensor(self._neg_prompt_embed, src=0)
                self.model.neg_prompt_embed = neg_prompt_embed
                if self.global_rank == 0:
                    print("[LIGHTNING]Broadcasted neg_prompt_embed")
                del self._neg_prompt_embed
        
        # Call WANXGuidance's on_train_start for synchronization
        if hasattr(self, 'wanx_unimodel') and hasattr(self.wanx_unimodel, 'guidance_model'):
            if hasattr(self.wanx_unimodel.guidance_model, 'on_train_start'):
                print(f"[LIGHTNING]Rank {rank}: Calling WANXGuidance on_train_start...")
                self.wanx_unimodel.guidance_model.on_train_start()
                print(f"[LIGHTNING]Rank {rank}: WANXGuidance synchronization completed")

    def _init_model(self, device):
        config = self.config

        #NOTE: Some useful variables for WanX Model Inference
        self.vae_stride = tuple(config.model.vae_stride)
        self.patch_size = tuple(config.model.patch_size)
        self.sp_size = int(config.model.sp_size)
        self.t5_cpu = config.model.t5_cpu_offload

        # Load model with distributed optimization
        self.model = self._load_model_distributed(config)

        if self.config.dmd.get("use_vsa", False):
            assert hasattr(self.config.dmd, "resume_feedforward_model") is not None, "resume_feedforward_model is required when use_vsa is True"
            print(f"[LIGHTNING]Loading feedforward model from {self.config.dmd.resume_feedforward_model}")
            
        if hasattr(self.config.dmd, "resume_feedforward_model"):
            # Load feedforward model with distributed optimization
            print(f"[LIGHTNING]Loading feedforward model from {self.config.dmd.resume_feedforward_model}")
            if self.global_rank == 0:
                if self.config.dmd.resume_feedforward_model.endswith("_lightweight.bin"):
                    state_dict = torch.load(self.config.dmd.resume_feedforward_model, map_location="cpu")
                    m, u = self.model.load_state_dict(state_dict, strict=False)
                    print("[LIGHTNING]missing keys:", m[:10])
                    print("[LIGHTNING]unexpected keys:", u[:10])
                else:
                    state_dict = sst_load_state_dict(self.config.dmd.resume_feedforward_model)
                    m, u = self.model.load_state_dict(state_dict, strict=False)
                    print("[LIGHTNING]missing keys:", m[:10])
                    print("[LIGHTNING]unexpected keys:", u[:10])
                    
        if dist.is_initialized():
            dist.barrier()
                
        self.model.requires_grad_(True)
        self.model.train()
        self.model.to(device="cpu", dtype=eval(config.model.dtype))
        
        # Load neg_prompt_embed only on rank 0 and broadcast
        if self.global_rank == 0:
            neg_prompt_embed = torch.load(config.model.neg_prompt_embed_path).to(device="cpu", dtype=eval(config.model.dtype))
        else:
            neg_prompt_embed = None
            
        # Store for later broadcast in on_train_start
        self._neg_prompt_embed = neg_prompt_embed
            
        # Set a placeholder for now, will be updated after broadcast
        if neg_prompt_embed is not None:
            self.model.neg_prompt_embed = neg_prompt_embed
        else:
            # Create a placeholder tensor with correct shape and dtype
            placeholder = torch.zeros(1, 512, device="cpu", dtype=eval(config.model.dtype))
            self.model.neg_prompt_embed = placeholder
        self.train_noise_scheduler = self._get_scheduler()

        # # VAE
        self.vae = WanVAE(
        vae_pth=os.path.join(config.model.base_model_path, config.model.vae_checkpoint),
        device=self.device)
        self.vae.model.requires_grad_(False)
        self.vae.model.to(device=device, dtype=eval(config.model.vae_dtype))

        if "strategy" in self.config.trainer and "deep" in self.config.trainer.strategy:
            self.use_deepspeed = True
        else:
            self.use_deepspeed = False

        self.wanx_unimodel = WANXUniModel(  self.config,  
                                            self.train_noise_scheduler,
                                            self.device, 
                                            self.model, 
                                            self.vae,
                                            global_rank = self.global_rank)
                    
        if config.is_inference:
            self.model.gradient_checkpointing = False
            checkpoint_dir = self.config.model.base_model_path
            self.text_encoder = T5EncoderModel(
                text_len=config.model.text_len,
                dtype=eval(config.model.t5_dtype),
                device=torch.device('cpu'),
                checkpoint_path=os.path.join(checkpoint_dir, self.config.model.t5_checkpoint),
                tokenizer_path=os.path.join(checkpoint_dir, self.config.model.t5_tokenizer),
                shard_fn= None,
            )
            self.text_encoder.model.to("cpu")
            torch.cuda.empty_cache()
        else:
            checkpoint_dir = self.config.model.base_model_path
            self.model.gradient_checkpointing = True
            self.vae = None
            self.text_encoder = None
            self.configure_model()

    def _load_model_distributed(self, config):
        """Load model only on rank 0 and broadcast to other processes"""
        if self.global_rank == 0:
            if config.model.load_model_path.endswith(".bin") or config.model.load_model_path.endswith(".pth"):
                if config.model.load_model_path.endswith("_lightweight.bin"):
                    model = CausalWanModel.from_dir_config(os.path.join(config.model.base_model_path))
                    state_dict = torch.load(config.model.load_model_path, map_location="cpu")
                    m, u = model.load_state_dict(state_dict, strict=False)
                    print("[LIGHTNING]missing keys:", m[:10])
                    print("[LIGHTNING]unexpected keys:", u[:10])
                else:
                    model = CausalWanModel.from_dir_config(os.path.join(config.model.base_model_path))
                    state_dict = sst_load_state_dict(self.config.model.load_model_path)
                    m, u = model.load_state_dict(state_dict, strict=False)
                print("[LIGHTNING]missing keys:", m[:10])
                print("[LIGHTNING]unexpected keys:", u[:10])
            else:
                model = CausalWanModel.from_pretrained(os.path.join(config.model.load_model_path))
                print("[LIGHTNING]load model from pretrained")

        else:
            # Create empty model on non-rank-0 processes
            if config.model.load_model_path.endswith(".bin"):
                model = CausalWanModel.from_dir_config(os.path.join(config.model.base_model_path))
            else:
                model = CausalWanModel.from_pretrained(os.path.join(config.model.load_model_path))
        
        model.set_local_window_size(config.longvideo.kv_cache_size)
        # Store model for later broadcast in on_train_start
        self._model_to_broadcast = model if self.global_rank == 0 else None
            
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
    
    def _broadcast_state_dict(self, state_dict, src=0):
        """Broadcast state dict from src rank to all processes"""
        if not torch.distributed.is_initialized():
            return state_dict
            
        # Create a list to hold the state dict for broadcasting
        state_dict_list = [state_dict] if self.global_rank == src else [{}]
            
        # Broadcast state dict
        torch.distributed.broadcast_object_list(state_dict_list, src=src)
        return state_dict_list[0]  # Extract from list
    
    def _broadcast_tensor(self, tensor, src=0):
        """Broadcast a tensor from src rank to all processes"""
        if not torch.distributed.is_initialized():
            return tensor
            
        # Ensure tensor is on the correct device (GPU for distributed operations)
        if tensor is not None:
            # Get the current device from the model
            device = next(self.model.parameters()).device
            tensor = tensor.to(device)
            
        # Broadcast the tensor
        torch.distributed.broadcast(tensor, src=src)
        return tensor

    def _get_scheduler(self) -> Any:
        return FlowMatchDiscreteScheduler(shift=self.config.scheduler.shift, reverse=True, solver="euler")
        
    def configure_model(self):
        config = self.config
        self.model.requires_grad_(True)
        trainable_params = config.model.trainable_params
        for name, module in self.model.named_modules():
            for search_name in trainable_params:
                if search_name in name:
                    for params in module.parameters():
                        params.requires_grad = True

        #TODO 只采用lora训练，因此此处先全部设置为False，在configure_optimizers中再改回来
        # self.model.requires_grad_(False)
        # for param in self.model.parameters():
        #     param.requires_grad = False

    def configure_optimizers(self) -> Dict[str, Any]:
        feedforward_params_to_update = [p for p in self.wanx_unimodel.feedforward_model.parameters() if p.requires_grad]
        
        #TODO 采用lora训练
        # lora_true(self.wanx_unimodel.feedforward_model)
        # feedforward_params_to_update = [p for n, p in self.wanx_unimodel.feedforward_model.named_parameters() if p.requires_grad]

        total_params = sum(p.numel() for p in feedforward_params_to_update)
        print(f'wanx22_dmd_long_video_fuguang line 332. feedforward model trainable parameter is: {total_params}')

        # lora_true(self.wanx_unimodel.guidance_model.fake_dit)
        guidance_params_to_update = [p for n, p in self.wanx_unimodel.guidance_model.fake_dit.named_parameters() if p.requires_grad] + \
            ([p for p in self.wanx_unimodel.guidance_model.cls_pred_branch.parameters() if p.requires_grad] if self.config.dmd.cls_on_clean_image else [])

        if "strategy" in self.config.trainer \
            and "deep" in self.config.trainer.strategy  \
            and "offload" in self.config.trainer.strategy:
            import deepspeed
            optimizer = deepspeed.ops.adam.DeepSpeedCPUAdam(
                feedforward_params_to_update + guidance_params_to_update,
                lr=self.config.optimizer.lr,
                weight_decay=self.config.optimizer.weight_decay,
                betas=(self.config.optimizer.adam_beta1, self.config.optimizer.adam_beta2),
                eps=self.config.optimizer.adam_epsilon,
                adamw_mode=True,
                fp32_optimizer_states=False,
            )

        else:
            optimizer = torch.optim.AdamW(
                feedforward_params_to_update + guidance_params_to_update,
                lr=self.config.optimizer.lr,
                weight_decay=self.config.optimizer.weight_decay,
                betas=(self.config.optimizer.adam_beta1, self.config.optimizer.adam_beta2),
                eps=self.config.optimizer.adam_epsilon,
            )


        def lr_lambda(current_step):
            warmup_steps = self.config.optimizer.warmup_steps
            if current_step < warmup_steps:
                warmup_factor = current_step / warmup_steps
                return warmup_factor
            else:
                return 1

        lr_scheduler = {
            "scheduler": torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda),
            "interval": "step",
            "frequency": 1,
        }

        return [optimizer], [lr_scheduler]

    def training_step(self, batch: Dict, batch_idx: int) -> torch.Tensor:

        (latents,
        noisy_latents,
        noise,
        first_image_latent,
        short_embedding,
        long_embedding,
        timesteps,
        sigmas) = self.prepare_latents(batch)
        context = long_embedding

        timesteps = timesteps.long()
        lat_f, lat_h, lat_w = latents.shape[2:5]
        seq_len = lat_f * lat_h * lat_w // (self.config.model.patch_size[0] * self.config.model.patch_size[1] * self.config.model.patch_size[2])
        latents = latents.to(device=self.device, dtype=self.model.dtype)

        visual = self.step_count % self.config.dmd.visual_iters == 0 # 0,1     2,3,4,5,6,7,8,8
        COMPUTE_GENERATOR_GRADIENT = self.step_count % (self.config.dmd.dfake_gen_update_ratio * self.accumulate_grad_batches) < self.accumulate_grad_batches

        noisy_latents.requires_grad_(False)
        clip_fea = None

        # if (first_image_latent.shape[-2] != latents.shape[-2]) or (first_image_latent.shape[-1] != latents.shape[-1]):
        #     new_first_image_latent = first_image_latent.permute(0, 1, 3, 2)
        #     print(f"Mismatch shape of first_image_latent and latents, permute first_image_latent, {first_image_latent.shape} -> {new_first_image_latent.shape}")
        #     first_image_latent = new_first_image_latent

        ref_image_latents = first_image_latent
        real_train_dict = dict(videos=latents, 
                               ref_image_latents=first_image_latent,
                               context=context,
                               clip_fea=clip_fea,
                               seq_len=seq_len,
                               audio_uncond=None,
                               audio_feature=None,
                               pixel_values_pose=None,
                               txt_uncond=False)
        
        generator_loss_dict, generator_log_dict = self.wanx_unimodel(
                                                    noise, 
                                                    ref_image_latents, 
                                                    visual=visual,
                                                    compute_generator_gradient=COMPUTE_GENERATOR_GRADIENT,
                                                    real_train_dict=real_train_dict,
                                                    generator_turn=True,
                                                    guidance_turn=False)
        
        tag1 = self.step_count % (self.config.dmd.dfake_gen_update_ratio * self.accumulate_grad_batches) == self.accumulate_grad_batches - 1
        tag2 = self.step_count % (self.accumulate_grad_batches) == self.accumulate_grad_batches - 1
        print(f"Compute generator's gradient: {COMPUTE_GENERATOR_GRADIENT}, Update generator: {tag1}, Update guidance: {tag2}")
        
        generator_loss = 0.0     
        if COMPUTE_GENERATOR_GRADIENT:  # Generator optimization
            if not self.config.dmd.gan_alone:
                generator_loss += generator_loss_dict["loss_dm"] * self.config.dmd.dm_loss_weight

            if self.config.dmd.cls_on_clean_image and self.config.dmd.gen_cls_loss:
                generator_loss += generator_loss_dict["gen_cls_loss"] * self.config.dmd.gen_cls_loss_weight
                
            # TODO (DMD2): backward + step
            self.manual_backward(generator_loss / self.accumulate_grad_batches)
            if self.config.dmd.cls_on_clean_image:
                with torch.no_grad():
                    for name, lp in self.wanx_unimodel.guidance_model.cls_pred_branch.named_parameters():
                        if hasattr(lp, "ds_tensor"):
                            zero_tensor_local = torch.zeros_like(lp.ds_tensor)
                            safe_set_local_grad(lp, zero_tensor_local)
                        else:
                            if lp is not None and lp.grad is not None:
                                lp.grad.data.zero_()
            
            if tag1:
                torch.nn.utils.clip_grad_norm_(self.wanx_unimodel.feedforward_model.parameters(), 0.1)
                self.optimizers().step()
                self.optimizers().zero_grad()
                self.log("train/generator_loss_1", generator_loss)
                self.lr_schedulers().step()

        guidance_loss_dict, guidance_log_dict = self.wanx_unimodel(
            noise, 
            ref_image_latents, 
            visual=visual,
            real_train_dict=real_train_dict,
            compute_generator_gradient=COMPUTE_GENERATOR_GRADIENT,
            generator_turn=False,
            guidance_turn=True,
            guidance_data_dict=generator_log_dict['guidance_data_dict']
        )

        guidance_loss = 0
        guidance_loss += guidance_loss_dict["loss_fake_mean"]

        if self.config.dmd.cls_on_clean_image:
            guidance_loss += guidance_loss_dict["guidance_cls_loss"] * self.config.dmd.guidance_cls_loss_weight

        # TODO (DMD2): backward + step
        self.log("train/guidance_loss_2", guidance_loss)
        self.manual_backward(guidance_loss * 10000 / self.accumulate_grad_batches)

        if tag2:
            torch.nn.utils.clip_grad_norm_(self.wanx_unimodel.guidance_model.parameters(), max_norm=0.1)
            self.optimizers().step()            
            self.optimizers().zero_grad()
            self.lr_schedulers().step()
        
        self.step_count += 1
        
        return guidance_loss + generator_loss

    def test_step(self, batch: Dict, batch_idx: int) -> torch.Tensor:
        pass

    def validation_step(self, batch: Dict, batch_idx: int) -> torch.Tensor:
        pass
 
    @torch.no_grad()
    def prepare_latents(self, batch):
        video_latent, image_latent, short_embedding, long_embedding = batch["video_latent"], batch["image_latent"], batch["short_embedding"], batch["long_embedding"]
        video_latent, noisy_video_latent, timesteps, noise, sigmas = self.get_noisy_model_input_and_timesteps(video_latent)

        return (video_latent,
                noisy_video_latent,
                noise,
                image_latent,
                short_embedding,
                long_embedding,
                timesteps,
                sigmas)

    @torch.no_grad()
    def get_noisy_model_input_and_timesteps(
        self, latents: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        get noisy latents
        """

        B = latents.shape[0]
        noise = torch.randn_like(latents)
        sigmas = compute_density_for_timestep_sampling(
            weighting_scheme=self.config.scheduler.weighting_scheme,
            batch_size=B,
            logit_mean=self.config.scheduler.logit_mean,
            logit_std=self.config.scheduler.logit_std,
            mode_scale=self.config.scheduler.mode_scale,
        )

        sigmas = self.train_noise_scheduler.sd3_sigma_shift(sigmas).to(device=latents.device)
        timesteps = self.train_noise_scheduler._sigma_to_t(sigmas).to(device=latents.device)
        while len(sigmas.shape) < len(latents.shape):
            sigmas = sigmas.unsqueeze(-1)
        noisy_latents = sigmas * noise + (1.0 - sigmas) * latents
        return latents, noisy_latents, timesteps, noise, sigmas
        
    @torch.no_grad()
    def predict_step(self, batch: Dict, guidance_scale: float, second_guidance_scale: float = 1.0, ema_infer: bool = True,
                     offload_model=True, size=None, seed=42, use_cfg_zero_star=True, use_zero_init=False,
                     zero_steps=1, ti2v_mode=True, with_subtitles=False, frame_num=121, is_en = True):
        print(f"TI2V MODE: {ti2v_mode}, passing 541")
        if batch['image'] is not None:
            size = (batch["image"].shape[-1], batch["image"].shape[-2])
        else:
            size = (960, 544)
        
        #TODO 强制固定为960,544
        # size = (960,544)
        size = (480,272)

        model_infer = self.model
        if hasattr(self, "model_ema"):
            self.model_ema.to("cpu")

        model_infer.to(self.device)
        torch.cuda.empty_cache()
        
        #TODO 英文 or 中文 prompt
        if is_en:
            input_prompt = batch["long_prompt"][0]
        else:
            input_prompt = batch["short_prompt"][0]

        print(f"batch['image'] shape: {batch['image'].shape}, input_prompt: {input_prompt}, frame_num:{frame_num}")
        import torch.nn.functional as F
        img = torch_F.interpolate(batch["image"].to(self.device).sub_(0.5).div_(0.5), size=[size[1], size[0]],
                            mode="bilinear")
        img = img.squeeze(0).unsqueeze(1).to(self.device)
        print(f"img shape: {img.shape}")

        first_image_latent = self.vae.encode([img])[0]
        shift = self.config.scheduler.shift
        sample_solver = self.config.sample_solver
        sampling_steps = self.config.inference.num_inference_steps
        guide_scale = guidance_scale

        if with_subtitles:
            n_prompt = "色调艳丽,过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，稳定s的背景，三条腿，背景人很多，倒着走"
        else:
            n_prompt = "有字幕，with subtitles，色调艳丽,过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，稳定s的背景，三条腿，背景人很多，倒着走"
        F = frame_num

        target_shape = (self.vae.model.z_dim, F // self.vae_stride[0],
                        size[1] // self.vae_stride[1],
                        size[0] // self.vae_stride[2])
        
        print(f'wanx22_dmd_long_video_fuguang line 575, target_shape {target_shape}...')

        seq_len = math.ceil((target_shape[2] * target_shape[3]) /
                            (self.patch_size[1] * self.patch_size[2]) *
                            target_shape[1] / self.sp_size) * self.sp_size

        if n_prompt == "":
            n_prompt = self.sample_neg_prompt
        seed = seed if seed >= 0 else random.randint(0, sys.maxsize)
        seed_g = torch.Generator(device=self.device)
        seed_g.manual_seed(seed)

        if not self.t5_cpu:
            self.text_encoder.model.to(self.device)
            context = self.text_encoder([input_prompt], self.device)
            context_null = self.text_encoder([n_prompt], self.device)
            if offload_model:
                self.text_encoder.model.cpu()
        else:
            context = self.text_encoder([input_prompt], torch.device('cpu'))
            context_null = self.text_encoder([n_prompt], torch.device('cpu'))
            context = [t.to(self.device) for t in context]
            context_null = [t.to(self.device) for t in context_null]


        noise = torch.randn(
                1,
                target_shape[0],
                target_shape[1],
                target_shape[2],
                target_shape[3],
                dtype=torch.float32,
                device=self.device,
                generator=seed_g)

        @contextmanager
        def noop_no_sync():
            yield

        no_sync = getattr(self.model, 'no_sync', noop_no_sync)

        # evaluation mode
        with torch.autocast(device_type="cuda", dtype=self.model.dtype, enabled=True), torch.no_grad(), no_sync():
            arg_c = {'context': context, 'seq_len': seq_len}
            arg_null = {'context': context_null, 'seq_len': seq_len}

            video, final_latents = self.wanx_unimodel.inference(noise, arg_c, arg_null, return_latents=True, low_memory=False)
            
        return video #if self.rank == 0 else None
