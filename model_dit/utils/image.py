import os

import numpy as np
import torch
from PIL import Image


def tensor2image(
    tensor: torch.Tensor,  # C, H, W
):
    tensor = (tensor * 255).byte()
    if tensor.ndim == 4:
        print(f"{tensor.shape=}")
        tensor = tensor.squeeze(1)
    array = tensor.permute(1, 2, 0).numpy()
    return array
