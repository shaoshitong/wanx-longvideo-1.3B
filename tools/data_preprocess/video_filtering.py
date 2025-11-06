import os
import sys
import fire
import numpy as np
import torch
from einops import rearrange
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
from typing import Any, Dict, Tuple, Optional, List
from preprocess.utils import find_available_file_path, get_videos, get_videos_clip, filter_videos
import glob
import random
from pathlib import Path
from filelock import FileLock
import subprocess


@torch.no_grad()
def preprocess_video(
    config: DictConfig,
    batch_size=8,
    frames=165,
    past_frames=4,
    resize_size=(512, 512),
    face_mask_scale=1.0,
    start_from=0,
    processing_stage="video_sample",
):
    """
    Main function to process videos, perform VAE encoding, and save results.

    Args:
        config (DictConfig): Configuration object.
        output_dir (str): Directory to save the output files.
        batch_size (int): Batch size for data loading.
        samples_per_file (int): Number of samples per saved file.
    """
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    train_dataloader = np.load(config.data.dataset_file_path, allow_pickle=True)
    train_dataloader = train_dataloader["arr_0"]
    
    train_dataloader = train_dataloader.tolist()
    random.shuffle(train_dataloader)
    
    # create a list each one has batch size of video paths
    video_paths = []
    for i in range(0, len(train_dataloader), batch_size):
        video_paths.append(train_dataloader[i : i + batch_size])
    
    final_save_path = []

    for batch_i in tqdm(range(0, len(video_paths))):
        batch = video_paths[batch_i]
        if start_from > 0:
            start_from -= 1
            continue
        new_batch = []
        save_batch = []

        for i in range(len(batch)):
            if '/app/scraped_data/hdvg_filter_1213_1080p/data_stat/' in config.data.dataset_file_path:
                video_path = os.path.join(batch[i][0], "videos", batch[i][1] + ".mp4")
                video_path = video_path.replace('/app/scraped_data/hdvg_processed_videos', '/mnt/weka/training_data_4_hdvg_130m/human_data')
                
            else:
                # video_path = os.path.join(batch[i][0], "videos", batch[i][1] + ".mp4")
                video_path = os.path.join(batch[i][0], "videos_resampled", batch[i][1] + "+resampled.mp4")
            
            if not os.path.exists(video_path):
                video_path = os.path.join(batch[i][0], "videos_resampled", batch[i][1] + ".mp4")
                # print(video_path)
            try:
                assert os.path.exists(video_path) == True

            except:
                print(video_path, 'no exsits')
                # import pdb; pdb.set_trace()
                continue

            new_batch.append(video_path)
        
        batch_data = filter_videos(new_batch, fixed_num_frames=frames, past_n_frames=past_frames, resize_size=resize_size, face_mask_scale=face_mask_scale)
        if len(batch_data) == 0: continue

        final_save_path += batch_data

        # if batch_i > 10: break 
             
    print('Pass Ratio:', len(final_save_path) / len(train_dataloader))
    if len(final_save_path) > 0:
        output_file = config.data.dataset_file_path.replace('.npz', '_clean_caption.npz')
        np.savez(output_file, **{"arr_0": final_save_path})
        print(f'Savd to {output_file}')


    

            
def run(
    config="./configs/config.yaml",
    # dir
    output_dir="./",
    dataset_file_path=None,
    # hardware
    num_nodes=1,
    # data
    frames=165,
    past_frames=4,
    resize_size=(512, 512),
    batch_size=8,
    face_mask_scale=1.0,
    start_from=0,
    processing_stage="video_sample",
):
    """
    Entry point for running the main function.

    Args:
        config (str): Path to configuration file.
        output_dir (str): Directory to save the output files.
        num_nodes (int): Number of nodes for distributed training.
    """

    assert processing_stage in ['video_sample', 'vae', 'text_emb'], f"Invalid processing_stage: {processing_stage}. Valid options are 'video_sample', 'vae', 'text_emb'."

    config = OmegaConf.load(config)
    config.trainer.num_nodes = num_nodes
    if dataset_file_path is not None:
        config.data.dataset_file_path = dataset_file_path
        print(f"Using dataset file: {dataset_file_path}")
    
    print(f'processing setting: ')
    print(f'stage: {processing_stage}')
    print(f'video clip: {frames} frames')
    print(f'past_frames: {past_frames} frames')
    print(f'video resolution: {resize_size}')
    
    # output_dir = os.path.dirname(config.data.dataset_file_path) + f"/{os.path.basename(config.data.dataset_file_path).replace('.npz', '')}/video_clip_{frames}"

    preprocess_video(
        config,
        frames=frames,
        past_frames=past_frames,
        resize_size=resize_size,
        batch_size=batch_size,
        face_mask_scale=face_mask_scale,
        start_from=start_from,
        processing_stage=processing_stage,
    )


if __name__ == "__main__":
    fire.Fire(run)
