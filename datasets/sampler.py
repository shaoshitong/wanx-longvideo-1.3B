"""
aspect_ratio_length_bucket_sampler.py

This module implements a specialized sampler that groups samples by aspect ratio
and frame length for efficient training of video or image models in distributed
environments.
"""
from typing import (Generic, Iterable, Iterator, List, Optional, Sequence,
                    Sized, TypeVar, Union)
import random
import os
import numpy as np
import traceback
import torch
import math
from pathlib import Path
import torch
from torch.utils.data.dataset import Dataset
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import BatchSampler, Sampler, RandomSampler
def get_world_size() -> int:
    """Get the number of processes in the distributed training."""
    if not torch.distributed.is_available():
        return 1
    if not torch.distributed.is_initialized():
        return 1
    return torch.distributed.get_world_size()


def get_rank() -> int:
    """Get the rank of the current process in distributed training."""
    if not torch.distributed.is_available():
        return 0
    if not torch.distributed.is_initialized():
        return 0
    return torch.distributed.get_rank()


class SPAwareDistributedSampler(DistributedSampler):
    """
    A Sequence Parallel aware distributed sampler that extends DistributedSampler.

    This sampler ensures:
    1. Each sequence parallel group receives unique data samples (different SP groups process different data)
    2. All GPUs within the same sequence parallel group receive identical data indices
       (same SP group processes different parts of the same data)
    3. Maintains aspect ratio and length bucketing for training efficiency

    This sampler coordinates with sequence parallel data transformers to ensure no data redundancy
    while supporting efficient sequence parallel training.

    The key concept is to treat each sequence parallel group as a single unit for data sampling purposes,
    and then let the sequence parallel mechanism handle splitting the sequences across GPUs within the group.
    """

    def __init__(
        self,
        sp_size,
        dataset: Dataset,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
        verbose: bool = True,
    ):
        """
        Initialize the Sequence Parallel aware distributed sampler.

        Args:
        sp_size (int): Number of GPUs in each sequence parallel group.
        dataset (Dataset): The dataset to sample from.
        num_replicas (Optional[int]): Number of total processes participating in distributed training (world size).
        rank (Optional[int]): Rank of the current process.
        shuffle (bool): If true, shuffle the indices.
        seed (int): Random seed for shuffling.
        drop_last (bool): If true, drop the tail of the data to make it evenly divisible.
        verbose (bool): If true, print initialization information.
        """
        self.sp_size = sp_size

        # Get world size and rank if not provided
        if num_replicas is None:
            num_replicas = get_world_size()
        if rank is None:
            rank = get_rank()

        # Calculate data parallel group size and rank
        # Total world size = data parallel size * sequence parallel size
        if num_replicas % sp_size != 0:
            raise ValueError(f"Sequence parallel size ({sp_size}) must evenly divide world size ({num_replicas})")

        # Compute the data parallel and sequence parallel dimensions
        self.data_parallel_size = num_replicas // sp_size
        self.data_parallel_rank = rank // sp_size
        self.sp_rank = rank % sp_size

        # Store original values for reference
        self.global_world_size = num_replicas
        self.global_rank = rank

        # Log initial setup information
        if verbose and self.sp_rank == 0:
            print(f"Initializing Sequence Parallel Aware Sampler:")
            print(f"  Total world size: {num_replicas}")
            print(f"  Sequence parallel size: {sp_size}")
            print(f"  Data parallel size: {self.data_parallel_size}")

        # Initialize parent class using data parallel size/rank instead of global size/rank
        # This ensures each SP group gets unique data
        super().__init__(
            dataset=dataset,
            num_replicas=self.data_parallel_size,  # Use data parallel size
            rank=self.data_parallel_rank,          # Use data parallel rank
            drop_last=drop_last,
            seed=seed,
            shuffle=shuffle,
        )

        self._log_sp_info()

    def _log_sp_info(self):
        """Log sequence parallel information for debugging purposes."""
        world_size = get_world_size()
        rank = get_rank()

        print(f"Process {rank}/{world_size} Sequence Parallel Info:")
        print(f"  Global rank: {rank}")
        print(f"  SP size: {self.sp_size}")
        print(f"  SP rank: {self.sp_rank}")
        print(f"  DP size: {self.data_parallel_size}")
        print(f"  DP rank: {self.data_parallel_rank}")

    def __iter__(self):
        # Call parent class __iter__ which will use the configured data parallel rank
        return super().__iter__()


class RandomSampler(Sampler[int]):
    r"""Samples elements randomly. If without replacement, then sample from a shuffled dataset.

    If with replacement, then user can specify :attr:`num_samples` to draw.

    Args:
        data_source (Dataset): dataset to sample from
        replacement (bool): samples are drawn on-demand with replacement if ``True``, default=``False``
        num_samples (int): number of samples to draw, default=`len(dataset)`.
        generator (Generator): Generator used in sampling.
    """

    data_source: Sized
    replacement: bool

    def __init__(self, data_source: Sized, replacement: bool = False,
                 num_samples: Optional[int] = None, generator=None) -> None:
        self.data_source = data_source
        self.replacement = replacement
        self._num_samples = num_samples
        self.generator = generator
        self._pos_start = 0

        if not isinstance(self.replacement, bool):
            raise TypeError(f"replacement should be a boolean value, but got replacement={self.replacement}")

        if not isinstance(self.num_samples, int) or self.num_samples <= 0:
            raise ValueError(f"num_samples should be a positive integer value, but got num_samples={self.num_samples}")

    @property
    def num_samples(self) -> int:
        # dataset size might change at runtime
        if self._num_samples is None:
            return len(self.data_source)
        return self._num_samples

    def __iter__(self) -> Iterator[int]:
        n = len(self.data_source)
        if self.generator is None:
            seed = int(torch.empty((), dtype=torch.int64).random_().item())
            generator = torch.Generator()
            generator.manual_seed(seed)
        else:
            generator = self.generator

        if self.replacement:
            for _ in range(self.num_samples // 32):
                yield from torch.randint(high=n, size=(32,), dtype=torch.int64, generator=generator).tolist()
            yield from torch.randint(high=n, size=(self.num_samples % 32,), dtype=torch.int64, generator=generator).tolist()
        else:
            for _ in range(self.num_samples // n):
                xx = torch.randperm(n, generator=generator).tolist()
                if self._pos_start >= n:
                    self._pos_start = 0
                # print("xx top 10", xx[:10], self._pos_start)
                for idx in range(self._pos_start, n):
                    yield xx[idx]
                    self._pos_start = (self._pos_start + 1) % n
                self._pos_start = 0
            yield from torch.randperm(n, generator=generator).tolist()[:self.num_samples % n]

    def __len__(self) -> int:
        return self.num_samples

ASPECT_RATIO_DICT = {"0.5667": True, "1.7647": True}

class AspectRatioBatchImageVideoSampler(BatchSampler):
    """A sampler wrapper for grouping images with similar aspect ratio into a same batch.

    Args:
        sampler (Sampler): Base sampler.
        dataset (Dataset): Dataset providing data information.
        batch_size (int): Size of mini-batch.
        drop_last (bool): If ``True``, the sampler will drop the last batch if
            its size would be less than ``batch_size``.
        aspect_ratios (dict): The predefined aspect ratios.
    """

    def __init__(self,
                 sampler: Sampler,
                 dataset: Dataset,
                 batch_size: int,
                 train_folder: str = None,
                 aspect_ratios: dict = ASPECT_RATIO_DICT,
                 drop_last: bool = False,
                 resume_step: int = 0,
                 sampling_anime_ratio: float = 0,
                 anime_idxs_len: int = 0,
                ) -> None:
        if not isinstance(sampler, Sampler):
            raise TypeError('sampler should be an instance of ``Sampler``, '
                            f'but got {sampler}')
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError('batch_size should be a positive integer value, '
                             f'but got batch_size={batch_size}')
        self.sampler = sampler
        self.dataset = dataset
        self.train_folder = train_folder
        self.batch_size = batch_size
        self.aspect_ratios = aspect_ratios
        self.drop_last = drop_last
        self.resume_step = resume_step
        self.sampling_anime_ratio = sampling_anime_ratio
        self.anime_idxs_len = anime_idxs_len

        # buckets for each aspect ratio
        self.current_available_bucket_keys = list(aspect_ratios.keys())
        self.bucket = {
            'image':{ratio: [] for ratio in aspect_ratios}, 
            'video':{ratio: [] for ratio in aspect_ratios}
        }
    
    def __iter__(self):
        for idx_sampler in self.sampler:
            idx = (idx_sampler + self.resume_step) % len(self.dataset)
            if random.random() <= self.sampling_anime_ratio:
                idx = idx % self.anime_idxs_len if self.anime_idxs_len != 0 else idx
            item = self.dataset[idx]
            try:
                content_type = item["content_type"] if "content_type" in item else "video"
                old_root_path1 = "/mnt/weka/training_data_organized/Others"
                new_root_path1 = "/data/hongwei/datasets/weka_for_transfer/Others"
                old_root_path2 = "/mnt/weka/videos_download"
                new_root_path2 = "/data/hongwei/datasets/weka_for_transfer/videos_download"
                is_oracle_cluster = os.getenv("IS_ORACLE_CLUSTER", "0")
                is_oracle_cluster = (is_oracle_cluster == "1")
                if not is_oracle_cluster:
                    npz_path = item["video_clip_path"].replace(old_root_path1, new_root_path1).replace(old_root_path2, new_root_path2)
                else:
                    npz_path = item["video_clip_path"]
                assert os.path.exists(npz_path), f"{npz_path} is not exist"
                ratio = item["ratio"]
                if "text_description_path" in item:
                    if not is_oracle_cluster:
                        item["text_description_path"] = item["text_description_path"].replace(old_root_path1, new_root_path1).replace(old_root_path2, new_root_path2)
                        item["text_description_path"] = item["text_description_path"].replace("/mnt/weka/videos_download", "/shared/home/hpcadmin/dataset/hedradatatransfer/hedradatatransfer/weka_for_transfer_shitong/videos_download")
                    
                    if os.path.exists(item["text_description_path"]):
                        text_description_path = item["text_description_path"]
                    else:
                        text_description_path = npz_path.replace('_clean_caption/', '_clean_caption_text_description/').replace('.npz', '.txt')
                assert os.path.exists(text_description_path), f"{text_description_path} is not exist"
                
            except Exception as e:
                # import traceback;traceback.print_exc()
                print(str(e))
                continue
            closest_ratio = ratio
            if content_type == 'image':
                if closest_ratio not in self.current_available_bucket_keys:
                    continue
                bucket = self.bucket['image'][closest_ratio]
                bucket.append(idx)
                # yield a batch of indices in the same aspect ratio group
                if len(bucket) == self.batch_size:
                    yield bucket[:]
                    del bucket[:]
            else:
                if closest_ratio not in self.current_available_bucket_keys:
                    continue
                bucket = self.bucket['video'][closest_ratio]
                bucket.append(idx)
                # yield a batch of indices in the same aspect ratio group
                if len(bucket) == self.batch_size:
                    yield bucket[:]
                    del bucket[:]
