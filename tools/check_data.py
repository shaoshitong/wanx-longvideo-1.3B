"""
Main script for training.

Sample use is:

python train.py loss=ppo model=llama30b datasets=[shp,hh,oasst] exp_name=archangel_sft+ppo_llama30b mode=train \
     ++cache_dir=/data/models/archangel ++model.load_from=archangel_sft_llama30b/LATEST/policy.pt

where
- loss should have a file under config/loss that specifies the trainer in trainers.py and dataloader in dataloader.py
- model should have a file under config/model
- datasets is a list of datasets, each of which has a get_{name} function in dataloader.py
- exp_name is the experiment name (on WANDB); model will be saved to the cache_dir/exp_name
- model.load_from should be used for aligning a model that has already been finetuned

Remember to allocate enough RAM before running this (you need aroundd 800 GB for Llama-13B).
"""
import os
import numpy as np
import time
from tqdm import tqdm
import fire
from tqdm import tqdm
import torch
from lightning import Trainer, seed_everything
from lightning.pytorch.strategies import FSDPStrategy
from lightning.pytorch.utilities import rank_zero_info
from omegaconf import DictConfig, OmegaConf

from datasets.emo_image import EmoDataset
from datasets.emo_video_fast import IterVideoDatasetXC, IterStreamVideoDatasetXC
from model_dit.utils.util import instantiate


def main():
    """Main entry point for training. Validates config, creates/initializes model(s), and kicks off worker process(es)."""

    # check missing key
    # seed everything
    seed_everything(28938)

    
    train_dataset = IterVideoDatasetXC(
        n_sample_frames=129,
        video_dir="/mnt/weka/training_data_1/datasets/preprocess_hunyuan/v1205",
        key_fliter_npz=["preprocessed_data"],
        global_rank=0,
        world_size=1,
    )

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=1,
        num_workers=16,
        pin_memory=False,
        persistent_workers=True,
        prefetch_factor=8,
    )

    for batch in tqdm(train_dataloader):
        time.sleep(20)
        # pass
        for k, v in batch.items():
            print(k, v.shape, v.max(), v.min())

# def process_npz(data_path, save_stream_npz):
    

def to_stream_npz():
    save_stream_npz = "/mnt/weka/hw_workspace/sr_workspace/dataset/stream_npz"
    video_dir = "/mnt/weka/training_data_1/datasets/preprocess_dq/"
    key_fliter_npz=["preprocessed_data", "npz", "1"]
    total_data_list = []
    for item in os.listdir(video_dir):
        select_flag = True
        for key_fliter in key_fliter_npz:
            if key_fliter not in item:
                select_flag = False
                break
        if select_flag:
            total_data_list.append(os.path.join(video_dir, item))
    
    for data_path in total_data_list:
        npz_name = os.path.basename(data_path)
        data = np.load(data_path)
        ref_image_latents, motion_latents, vid_latents = \
                    data["ref_image_latents"], data["motion_latents"], data["vid_latents"]
        npz_dict = {}
        num = ref_image_latents.shape[0]
        for i, (ref_image_latent, motion_latent, vid_latent) in tqdm(enumerate(zip(ref_image_latents, motion_latents, vid_latents))):
            npz_dict[f"ref_image_latent_{i}"] = ref_image_latent
            npz_dict[f"motion_latent_{i}"] = motion_latent
            npz_dict[f"vid_latent_{i}"] = vid_latent
        np.savez_compressed(
            os.path.join(save_stream_npz, npz_name),
            num_video = np.array(num),
            **npz_dict
        )    

if __name__ == "__main__":
    main()
    # to_stream_npz()
