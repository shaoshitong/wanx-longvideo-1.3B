from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F


class RectifiedFlow:
    def __init__(
        self, base_shift: float, max_shift: float, base_num_pixels: int, max_num_pixels: int, num_pixels_per_patch: int
    ):
        self.base_shift = base_shift
        self.num_pixels_per_patch = num_pixels_per_patch

        self.base_num_patches = base_num_pixels // num_pixels_per_patch
        self.max_num_patches = max_num_pixels // num_pixels_per_patch
        self.shift_per_patch = (max_shift - base_shift) / (self.max_num_patches - self.base_num_patches)

    def _shift_timesteps(self, timesteps: torch.Tensor, num_pixels: int) -> torch.Tensor:
        """
        Applies resolution-dependent timestep shifting according to https://arxiv.org/abs/2403.03206 and
        https://huggingface.co/docs/diffusers/en/api/schedulers/flow_match_euler_discrete.
        """
        num_patches = num_pixels // self.num_pixels_per_patch
        mu = (num_patches - self.base_num_patches) * self.shift_per_patch + self.base_shift
        shifted_timesteps = np.exp(mu) / (np.exp(mu) + (1 / timesteps - 1))

        return shifted_timesteps

    def get_training_timesteps(self, size: torch.Size, num_pixels: int) -> torch.Tensor:
        """
        Sample from logit-normal distribution as defined in https://arxiv.org/abs/2403.03206.
        This samples more frequently from the middle of the trajectory (i.e., t=0.5).
        """
        return self._shift_timesteps(
            timesteps=torch.sigmoid(torch.randn(size)),
            num_pixels=num_pixels,
        )

    def get_inference_timesteps(self, num_steps: int, num_pixels: int) -> Tuple[torch.Tensor, torch.Tensor]:
        timesteps = self._shift_timesteps(
            timesteps=torch.linspace(1, 0, num_steps + 1),
            num_pixels=num_pixels,
        )

        dt = timesteps[:-1] - timesteps[1:]

        return timesteps[:-1], dt

    def add_noise(self, noise: torch.Tensor, clean: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Forward process where we add noise.
        """
        # Convert [bs] to [bs, 1, 1, 1]
        # Convert [bs, T] to [bs, T, 1, 1, 1]
        t = t[..., None, None, None]
        return (1 - t) * clean + noise * t

    def denoise_step(self, noisy: torch.Tensor, velocity: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """
        Backward process step where we remove noise.
        """
        return noisy + velocity * dt

    def get_loss(self, noise: torch.Tensor, clean: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(velocity, clean - noise, reduction="mean")
