# Modified from ``https://github.com/openai/CLIP'' and ``https://github.com/mlfoundations/open_clip''
# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import logging
import math

import transformers, sys
print(transformers.__file__)
print(sys.path)
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from transformers import SiglipImageProcessor, SiglipVisionModel

def _siglip(
          return_transforms=False,
          return_tokenizer=False,
          tokenizer_padding='eos',
          dtype=torch.float32,
          device='cpu',
          **kwargs):
    # init a model on device

    with torch.device(device):
        feature_extractor = SiglipImageProcessor.from_pretrained("lllyasviel/flux_redux_bfl", subfolder='feature_extractor')
        image_encoder = SiglipVisionModel.from_pretrained("lllyasviel/flux_redux_bfl", subfolder='image_encoder', torch_dtype=torch.float16).cpu()

        model = image_encoder

    # set device
    model = model.to(dtype=dtype, device=device)
    output = (model,)

    # init transforms
    if return_transforms:
        # mean and std
        #if 'siglip' in pretrained_name.lower():
        mean, std = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]
        # import pdb; pdb.set_trace()

        # transforms
        transforms = T.Compose([
            T.Resize((384, 384),
                     interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std)
        ])
        output += (transforms,)
    return output[0] if len(output) == 1 else output


# model, transforms = _siglip(return_transforms=True)
# print(model)
# print(transforms)

class SiglipModel:

    def __init__(self, dtype, device):
        self.dtype = dtype
        self.device = device
        # self.checkpoint_path = checkpoint_path
        # init model
        self.model, self.transforms = _siglip(
            pretrained=False,
            return_transforms=True,
            return_tokenizer=False,
            dtype=dtype,
            device=device)
        self.model = self.model.eval().requires_grad_(False)
        self.image_size = 384

    def visual(self, videos):
        # preprocess
        size = (self.image_size,) * 2
        videos = torch.cat([
            F.interpolate(
                u.transpose(0, 1),
                size=size,
                mode='bicubic',
                align_corners=False) for u in videos
        ])
        videos = self.transforms.transforms[-1](videos.mul_(0.5).add_(0.5))

        # forward
        with torch.cuda.amp.autocast(dtype=self.dtype):
            out = self.model(videos.to(self.model.device))
            return out.last_hidden_state #torch.Size([1, 729, 1152])



# siglip_model = SiglipModel(dtype=torch.bfloat16, device='cuda')
# from PIL import Image
# import numpy as np
# from torchvision import transforms
# path = "/shared/home/hpcadmin/yt_workspace/Project/wanx_training/pixel_values_image_anime/pixel_values_image_0.png"
# image = Image.open(path).convert("RGB")
# image = transforms.ToTensor()(image)
# image = image.unsqueeze(0).transpose(0,1)
# import pdb; pdb.set_trace()
# out = siglip_model.visual([image])
# print(out.shape)