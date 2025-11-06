import torch
from PIL import Image
import torchvision.transforms.functional as TF
from enum import Enum
from dataclasses import dataclass
from typing import Tuple, Optional
import os
from PIL import Image, ImageDraw
import torch
from torchvision.utils import save_image
import torchvision.transforms as transforms
from typing import Tuple, List
from torch.utils.data import Dataset
from torchvision import transforms
import pandas as pd



class AspectRatio(Enum):
    RATIO_9_16 = (9, 16)  # 0.5625
    RATIO_3_4 = (3, 4)    # 0.75
    RATIO_1_1 = (1, 1)    # 1.0
    RATIO_4_3 = (4, 3)    # 1.333...
    RATIO_16_9 = (16, 9)  # 1.777...
    RATIO_1_2 = (1, 2)    # 0.5
    RATIO_2_1 = (2, 1)    # 2.0

@dataclass
class ResizeConfig:
    ratio: AspectRatio
    width: int
    height: int

# Define resolution configurations for both 540p and 720p
RESIZE_CONFIGS_540P = {
    AspectRatio.RATIO_2_1: ResizeConfig(AspectRatio.RATIO_2_1, 960, 480),
    AspectRatio.RATIO_9_16: ResizeConfig(AspectRatio.RATIO_9_16, 544, 960),
    AspectRatio.RATIO_3_4: ResizeConfig(AspectRatio.RATIO_3_4, 624, 832),
    AspectRatio.RATIO_1_1: ResizeConfig(AspectRatio.RATIO_1_1, 720, 720),
    AspectRatio.RATIO_4_3: ResizeConfig(AspectRatio.RATIO_4_3, 832, 624),
    AspectRatio.RATIO_16_9: ResizeConfig(AspectRatio.RATIO_16_9, 960, 544),
    AspectRatio.RATIO_1_2: ResizeConfig(AspectRatio.RATIO_1_2, 480, 960),
}

RESIZE_CONFIGS_720P = {
    AspectRatio.RATIO_2_1: ResizeConfig(AspectRatio.RATIO_2_1, 1280, 640),
    AspectRatio.RATIO_9_16: ResizeConfig(AspectRatio.RATIO_9_16, 720, 1280),
    AspectRatio.RATIO_3_4: ResizeConfig(AspectRatio.RATIO_3_4, 832, 1104),
    AspectRatio.RATIO_1_1: ResizeConfig(AspectRatio.RATIO_1_1, 960, 960),
    AspectRatio.RATIO_4_3: ResizeConfig(AspectRatio.RATIO_4_3, 1104, 832),
    AspectRatio.RATIO_16_9: ResizeConfig(AspectRatio.RATIO_16_9, 1280, 720),
    AspectRatio.RATIO_1_2: ResizeConfig(AspectRatio.RATIO_1_2, 640, 1280),
}

class EmoTestImageDataset(Dataset):
    def __init__(
        self,
        image_paths_and_scales: List[tuple],
        high_resolution: bool = False,
        resize: bool = True,
        height: int = 720,
        width: int = 1280,
        crop: bool = False,
    ):
        self.image_paths_and_scales = [_z for _z in image_paths_and_scales if os.path.exists(_z[0])]
        self.resize = resize
        self.resize_configs = RESIZE_CONFIGS_720P if high_resolution else RESIZE_CONFIGS_540P
        print(f"Using {'720p' if high_resolution else '540p'} configuration")
        
    def calculate_aspect_ratio(self, width: int, height: int) -> float:
        """Calculate aspect ratio (width/height)"""
        return width / height

    def __len__(self):
        return len(self.image_paths_and_scales)

    def find_closest_aspect_ratio(self, img_ratio: float) -> Optional[AspectRatio]:
        """Find the closest standard aspect ratio based on absolute difference"""
        standard_ratios = [(ratio, ratio.value[0]/ratio.value[1]) for ratio in AspectRatio]
        standard_ratios.sort(key=lambda x: x[1])
        closest_ratio = min(standard_ratios, key=lambda x: abs(x[1] - img_ratio))
        return closest_ratio[0]

    def process_image(self, image: Image.Image) -> Optional[Tuple[torch.Tensor, AspectRatio]]:
        """
        Process a single image using center cropping to match target aspect ratio
        """
        if not self.resize:
            return TF.to_tensor(image), None

        # Get original dimensions and ratio
        width, height = image.size
        img_ratio = self.calculate_aspect_ratio(width, height)
        # print(f"Original image ratio: {img_ratio:.4f} | width: {width} | height: {height}")
        
        # Find closest standard aspect ratio
        target_ratio = self.find_closest_aspect_ratio(img_ratio)
        config = self.resize_configs[target_ratio]
        target_w, target_h = config.width, config.height
        target_aspect = target_w / target_h
        
        # Calculate intermediate size that preserves the larger dimension
        if img_ratio > target_aspect:  # image is wider than target
            new_height = target_h
            new_width = int(new_height * img_ratio)
        else:  # image is taller than target
            new_width = target_w
            new_height = int(new_width / img_ratio)

        transform = transforms.Compose([
            transforms.Resize((new_height, new_width)),  # Resize preserving aspect ratio
            transforms.CenterCrop((target_h, target_w)),  # Crop to target size
            transforms.ToTensor(),
        ])

        processed_tensor = transform(image)
        return processed_tensor


    def __getitem__(self, idx):
        # Parse input parameters
        if len(self.image_paths_and_scales[idx]) == 4:
            img_path, video_length, video_idx, long_prompt = self.image_paths_and_scales[idx]
            short_prompt = ""
        elif len(self.image_paths_and_scales[idx]) == 5:
            img_path, video_length, video_idx, long_prompt, short_prompt = self.image_paths_and_scales[idx]


        image = Image.open(img_path).convert("RGB")
        result = self.process_image(image)


        if result is None:
            raise ValueError(f"Image {img_path} has unsupported aspect ratio")
            
        processed_image = result

        return {
            "image": processed_image,
            "img_name": os.path.basename(img_path)[:-4],
            "video_length": video_length,
            "video_idx": video_idx,
            "audio_path": "",
            "ref_image_path": img_path,
            "long_prompt": long_prompt,
            "short_prompt": short_prompt,
        }

# Custom Dataset class
class EmoVBenchDataset(Dataset):
    def __init__(
        self,
        image_paths_and_scales: list,
        prompt_list: list,
        height: int,
        width: int,
        resize: bool = True,
        crop: bool = True
    ):
        """
        Args:
            image_paths_and_scales (list): A list of tuples where each tuple contains
            the image path and the scaling factor.
        """
        self.image_paths_and_scales = image_paths_and_scales
        self.prompt_list = prompt_list
        # Define the transformation (resize and convert to tensor)
        if resize:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((height, width)),  # Resizing the images to 768x768
                    transforms.ToTensor(),  # Convert PIL image to tensor
                ]
            )
        else:
            self.transform = (transforms.ToTensor(),)  # Convert PIL image to tensor

        self.crop = crop
        assert len(self.image_paths_and_scales) == len(self.prompt_list), \
            "The number of image paths and scales must match the number of prompts"

    def __len__(self):
        return len(self.image_paths_and_scales)

    def __getitem__(self, idx):
        # Get image path and scale factor
        if len(self.image_paths_and_scales[idx]) == 2:
            img_path, video_length = self.image_paths_and_scales[idx]
            mask_scale, audio_path = 1.0, ""
        elif len(self.image_paths_and_scales[idx]) == 4:
            img_path, video_length, mask_scale, audio_path = \
                self.image_paths_and_scales[idx]
        else:
            raise ValueError("Don't support this format")

        prompt = self.prompt_list[idx]
        image = Image.open(img_path).convert("RGB")  # Convert to RGB
        width, height = image.size
        if self.crop:
            min_dim = min(width, height)
            left = (width - min_dim) / 2
            top = (height - min_dim) / 2
            right = (width + min_dim) / 2
            bottom = (height + min_dim) / 2
            cropped_image = image.crop((left, top, right, bottom))
            # Apply transformations
        else:
            cropped_image = image
        image = self.transform(cropped_image)

        sample = {
            "image": image,
            "img_name": os.path.basename(img_path)[:-4],
            "video_length": video_length,
            "mask_scale": mask_scale,
            "audio_path": audio_path,
            "ref_image_path": img_path,
            "prompt": prompt,
        }


        return sample  # Return both image and its path for reference

# Custom Dataset class
class EmoVBenchDataset(Dataset):
    def __init__(
        self,
        image_paths_and_scales: list,
        prompt_list: list,
        height: int,
        width: int,
        resize: bool = True,
        crop: bool = True
    ):
        """
        Args:
            image_paths_and_scales (list): A list of tuples where each tuple contains
            the image path and the scaling factor.
        """
        self.image_paths_and_scales = image_paths_and_scales
        self.prompt_list = prompt_list
        # Define the transformation (resize and convert to tensor)
        if resize:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((height, width)),  # Resizing the images to 768x768
                    transforms.ToTensor(),  # Convert PIL image to tensor
                ]
            )
        else:
            self.transform = (transforms.ToTensor(),)  # Convert PIL image to tensor

        self.crop = crop
        assert len(self.image_paths_and_scales) == len(self.prompt_list), \
            "The number of image paths and scales must match the number of prompts"

    def __len__(self):
        return len(self.image_paths_and_scales)

    def __getitem__(self, idx):
        # Get image path and scale factor
        if len(self.image_paths_and_scales[idx]) == 2:
            img_path, video_length = self.image_paths_and_scales[idx]
            mask_scale, audio_path = 1.0, ""
        elif len(self.image_paths_and_scales[idx]) == 4:
            img_path, video_length, mask_scale, audio_path = \
                self.image_paths_and_scales[idx]
        else:
            raise ValueError("Don't support this format")

        prompt = self.prompt_list[idx]
        sample = {
            "video_length": video_length,
            "mask_scale": mask_scale,
            "audio_path": audio_path,
            "prompt": prompt,
        }

        return sample  # Return both image and its path for reference

def convert_from_csv_to_vbench_dataset(csv_path: str, video_length: int,
                                       height, width, resize=True, crop=True):
    df = pd.read_csv(csv_path)
    image_paths = df['Image Path'].tolist()
    captions = df['Caption'].tolist()
    image_paths_and_scales = [(image_path, video_length) for image_path in image_paths]
    prompt_list = [caption for caption in captions]
    return EmoVBenchDataset(image_paths_and_scales, prompt_list,
                            height, width, resize, crop)

def convert_from_json_to_vbench_dataset(json_path: str, video_length: int,
                                       height, width, resize=True, crop=True):
    df = pd.read_json(json_path)
    captions = df['prompt_en'].tolist()
    image_paths_and_scales = [("", video_length) for _ in range(len(captions))]
    prompt_list = [caption for caption in captions]
    return EmoVBenchDataset(image_paths_and_scales, prompt_list,
                            height, width, resize, crop)