import ffmpeg
import imageio
from typing import Union
import numpy as np
from einops import repeat, rearrange

import argparse
import copy
import logging
import math
import os
import os.path as osp
import random
import time
import warnings
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

import wandb
import mlflow
import diffusers

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs
from diffusers import AutoencoderKL, DDIMScheduler, AutoencoderKLTemporalDecoder
from diffusers.optimization import get_scheduler
from diffusers.utils import check_min_version
from diffusers.utils.import_utils import is_xformers_available
from diffusers.models.embeddings import SinusoidalPositionalEmbedding
from diffusers.models.attention_processor import Attention
from omegaconf import OmegaConf
from PIL import Image
from tqdm.auto import tqdm
from transformers import CLIPVisionModelWithProjection

from datasets.emo_video import (CommonVideoDataset, EmoVideoDatasetAlex,
                                EmoVideoDatasetAlexJoint)

warnings.filterwarnings("ignore")

# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.10.0.dev0")

logger = get_logger(__name__, log_level="INFO")

def torch_dfs(model: torch.nn.Module):
    result = [model]
    for child in model.children():
        result += torch_dfs(child)
    return result


def compute_snr(noise_scheduler, timesteps):
    """
    Computes SNR as per
    https://github.com/TiankaiHang/Min-SNR-Diffusion-Training/blob/521b624bd70c67cee4bdf49225915f5945a872e3/guided_diffusion/gaussian_diffusion.py#L847-L849
    """
    alphas_cumprod = noise_scheduler.alphas_cumprod
    sqrt_alphas_cumprod = alphas_cumprod**0.5
    sqrt_one_minus_alphas_cumprod = (1.0 - alphas_cumprod) ** 0.5

    # Expand the tensors.
    # Adapted from https://github.com/TiankaiHang/Min-SNR-Diffusion-Training/blob/521b624bd70c67cee4bdf49225915f5945a872e3/guided_diffusion/gaussian_diffusion.py#L1026
    sqrt_alphas_cumprod = sqrt_alphas_cumprod.to(device=timesteps.device)[
        timesteps
    ].float()
    while len(sqrt_alphas_cumprod.shape) < len(timesteps.shape):
        sqrt_alphas_cumprod = sqrt_alphas_cumprod[..., None]
    alpha = sqrt_alphas_cumprod.expand(timesteps.shape)

    sqrt_one_minus_alphas_cumprod = sqrt_one_minus_alphas_cumprod.to(
        device=timesteps.device
    )[timesteps].float()
    while len(sqrt_one_minus_alphas_cumprod.shape) < len(timesteps.shape):
        sqrt_one_minus_alphas_cumprod = sqrt_one_minus_alphas_cumprod[..., None]
    sigma = sqrt_one_minus_alphas_cumprod.expand(timesteps.shape)

    # Compute SNR.
    snr = (alpha / sigma) ** 2
    return snr


def open_gradient_of_module(net):
    for name, module in net.named_modules():
        for params in module.parameters():
            params.requires_grad = True



def main(cfg, args):
    
    # 2.4 Load dataset
    train_dataset = eval(cfg.data.dataloader)(
        n_sample_frames=cfg.data.n_sample_frames,
        past_n=cfg.data.past_n,
        width=cfg.data.train_width,
        height=cfg.data.train_height,
        img_scale=(1.0, 1.0),
        cfg=cfg,
        audio_fea_type=cfg.data.audio_fea_type,

    )

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=cfg.data.train_bs,
        shuffle=True,
        num_workers=16,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=8,
    )
    
    for step, batch in tqdm(enumerate(train_dataloader)):
        continue
        pixel_values_vid = batch["pixel_values_vid"].cpu()[0]
        # [26, 3, 512, 512] [-1, 1]
        pixel_values_pose = batch["pixel_values_pose"].cpu()[0, :1]
        # [3, 512, 512] [0, 1]
        pixel_values_ref_img = batch["pixel_values_ref_img"].cpu()[0]
        # [9, 3, 512, 512] [-1, 1]
        
        target_wav_fea = batch["target_wav_fea"]
        # pixel_values_pose = batch["pixel_values_pose"]
        
        video_length = pixel_values_vid.shape[0]
        im_to_write_clip = []
        for idx in range(video_length):
            ref_im_np = ((pixel_values_ref_img[0] + 1) * 127.5).permute(1,2,0).numpy().astype(np.uint8)
            im_np = ((pixel_values_vid[idx] + 1) * 127.5).permute(1,2,0).numpy().astype(np.uint8)
            mask_im_np = (pixel_values_pose * 255.).permute(1,2,0).repeat(1, 1, 3).numpy().astype(np.uint8)
            im_concat = np.concatenate([ref_im_np, im_np, mask_im_np], axis=1)
            im_to_write_clip.append(im_concat)
        imageio.mimwrite(f"./{step}.mp4", im_to_write_clip, fps=10)
        # (bs, c, f, H, W) -> (bs, 3, 1, 512, 512)
        # pixel_values_pose = pixel_values_pose.unsqueeze(
        #     2).to(weight_dtype)
        # print(f"{pixel_values_vid.shape=}, {pixel_values_vid.unique()=}")
        # print(f"{pixel_values_pose.shape=}, {pixel_values_pose.unique()=}")
        # print(f"{pixel_values_ref_img.shape=}, {pixel_values_ref_img.unique()=}")

def decode_latents(vae, latents):
    video_length = latents.shape[2]
    latents = 1 / vae.config.scaling_factor * latents
    latents = rearrange(latents, "b c f h w -> (b f) c h w")
    # video = self.vae.decode(latents).sample
    video = []
    for frame_idx in tqdm(range(latents.shape[0])):
        video.append(vae.decode(latents[frame_idx: frame_idx + 1]).sample)
    video = torch.cat(video)
    video = rearrange(video, "(b f) c h w -> b c f h w", f=video_length)
    video = (video / 2 + 0.5).clamp(0, 1)
    # we always cast to float32 as this does not cause significant overhead and is compatible with bfloa16
    video = video.cpu().float().numpy()
    return video


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str,
                        default="./configs/training/emo_stage2.yaml")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    if args.config[-5:] == ".yaml":
        config = OmegaConf.load(args.config)
    else:
        raise ValueError("Do not support this format config file")
    config.config_input_path = args.config
    main(
        config,
        args,
    )
