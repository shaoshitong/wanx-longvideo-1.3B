import os
import numpy as np
import torch
from torch.utils import data
from torch.utils.data import Dataset
from omegaconf import ListConfig
from decord import VideoReader
import random
from torch.utils.data._utils.collate import default_collate
import cv2

class FuGuang_ShardNPZDatasetXC_DMD_all(Dataset):
    def __init__(self, cfg, split="train"):
        super().__init__()
        self.cfg = cfg
        self.n_sample_frames = int(getattr(cfg.data, "n_sample_frames", 129))

        self.cache_dir = getattr(cfg.data, "dataset_file_path", None)
        self.file_paths = []

        if self.cache_dir is None:
            raise NotImplementedError

        for cache_dir in self.cache_dir:
            if os.path.exists(cache_dir):
                # Recursively walk through all subdirectories
                for root, dirs, files in os.walk(cache_dir):
                    for file_name in files:
                        if file_name.endswith('.pt'):
                            file_path = os.path.join(root, file_name)
                            self.file_paths.append(file_path)

        shuffle = bool(cfg.data.get("shuffle", False))
        if shuffle:
            random.shuffle(self.file_paths)
            print("Shuffle the data")
        print(f"🎯 数据加载完成：总样本数 = {len(self.file_paths)}")
    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        """
        Load data from pt file at given index.
        Returns: dict with keys 'noise', 'latents', 'caption'
        """
        file_path = self.file_paths[idx]

        try:
            # Load data from pt file
            data = torch.load(file_path, map_location='cpu')

            if 'x0' in data:
                result = {
                    'video_latent': data.get('x0'), 
                    'long_embedding': data.get('long_embedding'),
                    'short_embedding': data.get('long_embedding'),
                    'image_latent': data.get('image_latent'),
                }
            else:    
                result = {
                    'video_latent': data.get('video_latent'),
                    'image_latent': data.get('image_latent'),
                    'short_embedding': data.get('short_embedding').squeeze(),
                    'long_embedding': data.get('long_embedding').squeeze(),
                }

            current_video_shape = list(result['video_latent'].shape)
            current_long_shape = list(result['long_embedding'].shape)

            expected_video_shape = [68, 120]
            expected_long_embedding_shape = [512, 4096]
            if current_long_shape != expected_long_embedding_shape or current_video_shape[1] < 30:
                raise ValueError(f"Shape mismatch: video {current_video_shape} vs {expected_video_shape}, "
                            f"long_embedding {current_long_shape} vs {expected_long_embedding_shape}")

            if self.n_sample_frames != -1:
                total_frames = result['video_latent'].shape[1]  # 获取总帧数
                if total_frames > self.n_sample_frames:
                    start_idx = torch.randint(0, total_frames - self.n_sample_frames + 1, (1,)).item()
                    result['video_latent'] = result['video_latent'][:, start_idx:start_idx + self.n_sample_frames]

            # Validate that all required fields are present
            for key, value in result.items():
                if value is None:
                    print(f"⚠️ 警告: 文件 {file_path} 中缺少字段 '{key}'")

            assert result['short_embedding'].ndim == 2, f"error: short_embedding shape: {result['short_embedding'].shape}"
            assert result['long_embedding'].ndim == 2, f"error: long_embedding shape: {result['long_embedding'].shape}"
            assert result['video_latent'].ndim == 4, f"error: video_latent shape: {result['video_latent'].shape}"
            
            return result

        except Exception as e:
            new_index = torch.randint(0, len(self.file_paths), (1,))
            return self.__getitem__(new_index)



class FuGuang_ShardNPZDatasetXC_V2V(Dataset):
    def __init__(self, cfg, split="train"):
        super().__init__()
        self.cfg = cfg
        self.n_sample_frames = int(getattr(cfg.data, "n_sample_frames", 129))

        self.cache_dir = getattr(cfg.data, "dataset_file_path", None)
        self.file_paths = []

        if self.cache_dir is None:
            raise NotImplementedError

        for cache_dir in self.cache_dir:
            if os.path.exists(cache_dir):
                # Recursively walk through all subdirectories
                for root, dirs, files in os.walk(cache_dir):
                    for file_name in files:
                        if file_name.endswith('.pt'):
                            file_path = os.path.join(root, file_name)
                            self.file_paths.append(file_path)

        shuffle = bool(cfg.data.get("shuffle", False))
        if shuffle:
            random.shuffle(self.file_paths)
            print("Shuffle the data")
        print(f"🎯 数据加载完成：总样本数 = {len(self.file_paths)}")
    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        """
        Load data from pt file at given index.
        Returns: dict with keys 'noise', 'latents', 'caption'
        """
        file_path = self.file_paths[idx]

        try:
            # Load data from pt file
            data = torch.load(file_path, map_location='cpu')
            result = {
                'source_video_latent': data.get('source_video_latent'),
                'target_video_latent': data.get('target_video_latent'),
                'long_embedding': data.get('long_embedding').squeeze(),
                'short_embedding': data.get('short_embedding').squeeze(),
                'inverse_long_embedding': data.get('inverse_long_embedding').squeeze(),
                'inverse_short_embedding': data.get('inverse_short_embedding').squeeze(),
            }
            if random.random() < 0.5:
                result['source_video_latent'], result['target_video_latent'] = result['target_video_latent'], result['source_video_latent']
                result['long_embedding'], result['inverse_long_embedding'] = result['inverse_long_embedding'], result['long_embedding']
                result['short_embedding'], result['inverse_short_embedding'] = result['inverse_short_embedding'], result['short_embedding']

            if self.n_sample_frames != -1:
                total_frames = result['source_video_latent'].shape[1]  # 获取总帧数
                if total_frames > self.n_sample_frames:
                    start_idx = 0
                    result['source_video_latent'] = result['source_video_latent'][:, start_idx:start_idx + self.n_sample_frames]
                    result['target_video_latent'] = result['target_video_latent'][:, start_idx:start_idx + self.n_sample_frames]
            
            return result

        except Exception as e:
            print("error in __getitem__", e)
            new_index = torch.randint(0, len(self.file_paths), (1,))
            return self.__getitem__(new_index)


class CacheODEDataset(Dataset):
    """
    Dataset for reading cached ODE data from cache_ode directory.
    Each pt file contains: noise, latents, and caption.
    """
    def __init__(self, cache_dir="/data/hongwei/st_workspace/Wan2.2/cache_ode"):
        self.cache_dir = cache_dir
        self.file_paths = []
        
        # Get all pt files from cache_ode directory
        if os.path.exists(cache_dir):
            for file_name in os.listdir(cache_dir):
                if file_name.endswith('.pt'):
                    file_path = os.path.join(cache_dir, file_name)
                    self.file_paths.append(file_path)
        
        # Sort file paths for consistent ordering
        self.file_paths.sort()
        print(f"✅ 找到 {len(self.file_paths)} 个pt文件在 {cache_dir} 目录中")
    
    def __len__(self):
        return len(self.file_paths)
    
    def __getitem__(self, idx):
        """
        Load data from pt file at given index.
        Returns: dict with keys 'noise', 'latents', 'caption'
        """
        file_path = self.file_paths[idx]
        
        try:
            # Load data from pt file
            data = torch.load(file_path, map_location='cpu')
            
            # Extract required fields
            result = {
                'noise': data.get('noise'),
                'latents': data.get('latents'), 
                'caption': data.get('caption')
            }
            
            # Validate that all required fields are present
            for key, value in result.items():
                if value is None:
                    print(f"⚠️ 警告: 文件 {file_path} 中缺少字段 '{key}'")
            
            return result
            
        except Exception as e:
            new_index = torch.randint(0, len(self.file_paths), (1,))
            return self.__getitem__(new_index)


class CacheODEDataset_2(Dataset):
    """
    Dataset for reading cached ODE data from cache_ode directory.
    Each pt file contains: noise, latents, and caption.
    """
    def __init__(self, cache_dir="/data/shitong/video-dit-v2-0616-SP/cache_ode"):
        self.cache_dir = cache_dir
        self.file_paths = []
        
        # Get all pt files from cache_ode directory
        if os.path.exists(cache_dir):
            for file_name in os.listdir(cache_dir):
                if file_name.endswith('.pt'):
                    file_path = os.path.join(cache_dir, file_name)
                    self.file_paths.append(file_path)
        
        # Sort file paths for consistent ordering
        self.file_paths.sort()
        print(f"✅ 找到 {len(self.file_paths)} 个pt文件在 {cache_dir} 目录中")
    
    def __len__(self):
        return len(self.file_paths)
    
    def __getitem__(self, idx):
        """
        Load data from pt file at given index.
        Returns: dict with keys 'noise', 'latents', 'caption'
        """
        file_path = self.file_paths[idx]
        
        try:
            # Load data from pt file
            data = torch.load(file_path, map_location='cpu')
            # {"ori_noise": ori_noise, "x0": x0, "first_image_latent": first_image_latent, "short_caption": short_caption, "long_caption": caption}
            # Extract required fields
            result = {
                'noise': data.get('ori_noise'),
                'latents': data.get('x0'), 
                'long_caption': data.get('long_caption'),
                'short_caption': data.get('short_caption'),
                'first_image_latent': data.get('first_image_latent'),
            }
            
            # Validate that all required fields are present
            for key, value in result.items():
                if value is None:
                    print(f"⚠️ 警告: 文件 {file_path} 中缺少字段 '{key}'")
            
            return result
            
        except Exception as e:
            new_index = torch.randint(0, len(self.file_paths), (1,))
            return self.__getitem__(new_index)

def collate_fn(batch):
    """
    处理键值为 None 的情况，当键值为 None 时，collate_fn 将它们整理为 None，当键值不为 None 时，使用默认的 collate_fn
    """
    if not batch:
        return {}
    
    # 获取第一个样本的键
    first_sample = batch[0]
    collated = {}
    
    for key in first_sample.keys():
        values = [sample[key] for sample in batch]
        
        # 如果所有值都是 None，则直接返回 None
        if all(v is None for v in values):
            collated[key] = None
        else:
            # 过滤掉 None 值，只对非 None 值进行 collate
            non_none_values = [v for v in values if v is not None]
            if non_none_values:
                try:
                    collated[key] = default_collate(non_none_values)
                except Exception as e:
                    # 如果 default_collate 失败，返回原始列表
                    collated[key] = values
            else:
                collated[key] = None
    
    return collated