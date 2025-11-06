import argparse
import os
import time

import imageio
import numpy as np
import torch
from torchvision import transforms


class EmoVAE(torch.nn.Module):
    def __init__(
        self,
        model_path: str,
    ):
        super(EmoVAE, self).__init__()
        self.model_path = model_path

        try:
            if "CogVideoX" in model_path:
                from diffusers import AutoencoderKLCogVideoX

                self.vae = AutoencoderKLCogVideoX.from_pretrained(model_path)
            else:
                from diffusers import AutoencoderKL

                self.vae = AutoencoderKL.from_pretrained(model_path)
        except Exception as e:
            print(f"Error loading VAE model: {e}")
            raise e

    def batch_encode(self, x):
        # TODO fix this
        return self.vae.batch_encode(x)

    def encode(self, x):
        return self.vae.encode(x)

    def decode(self, x):
        return self.vae.decode(x)

    def forward(self, x):
        return self.encode(x)
