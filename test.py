"""
Main script for inference.

Usage:

python test.py --config_path ./configs/config.yaml --resume_ckpt ./path/to/checkpoint.ckpt

"""

import argparse
import os
import signal
import fire
import datetime

import torch
import torch.distributed as dist

from lightning import seed_everything
from lightning.pytorch.utilities import rank_zero_info
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
import ffmpeg
import glob
import sys
from lightning.pytorch.utilities.deepspeed import convert_zero_checkpoint_to_fp32_state_dict
# from tools.zero_to_fp32 import convert_zero_checkpoint_to_fp32_state_dict
from model_dit.utils.util import instantiate, cache_video
import yaml
from torchvision.io import write_video


def sst_load_state_dict(pretrained_model_path):
    def modify_state_dict(state_dict):  # TODO (DMD2): debug
        new_state_dict = {}
        crucial_key = ["vae", "module"]
        crucial_dict = [dict(), dict()]
        if any("wanx_unimodel.guidance_model.feedforward_model." in key for key in state_dict.keys()):
            tag = 1
        else:
            tag = 0
        for key, value in state_dict.items():
            if tag == 1:
                if "wanx_unimodel.guidance_model.feedforward_model." in key:
                    new_key = key.replace("wanx_unimodel.guidance_model.feedforward_model.", "")
                    crucial_dict[1][new_key] = value
                elif "vae." in key:
                    new_key = key.replace("vae.", "")
                    crucial_dict[0][new_key] = value
                else:
                    new_state_dict[key] = value
            else:
                if "model." in key:
                    new_key = key[6:]
                    if not new_key in crucial_dict[1]:
                        crucial_dict[1][new_key] = value
                elif "model_ema." in key:
                    new_key = key[10:]
                    crucial_dict[1][new_key] = value
                elif "vae." in key:
                    new_key = key.replace("vae.", "")
                    crucial_dict[0][new_key] = value
                else:
                    new_state_dict[key] = value
        new_state_dict[crucial_key[0]] = crucial_dict[0]
        new_state_dict[crucial_key[1]] = crucial_dict[1]
        return new_state_dict

    load_keys = ["state_dict", "module", "generator"]
    model_path = pretrained_model_path
    state_dict = torch.load(model_path, map_location="cpu")

    for load_key in load_keys:
        if load_key in state_dict:
            state_dict = state_dict[load_key]
            break
        else:
            print(f"### HunYuan 3D Transformer: missing key: {load_key} in the checkpoint: {model_path}.")
    _state_dict = modify_state_dict(state_dict)["module"]  # TODO DEBUG
    if not len(_state_dict.keys()) == 0:
        state_dict = _state_dict
    return state_dict


import subprocess
def setup_DDP(backend="nccl", port=None, verbose=False):
    """Initialize slurm distributed training environment.
    """
    local_rank = int(os.environ["LOCAL_RANK"])
    global_rank = int(os.environ["RANK"])  # 修复：使用RANK而不是WORLD_SIZE
    world_size = int(os.environ["WORLD_SIZE"])
    device = torch.device("cuda:{}".format(local_rank))
    dist.init_process_group(backend=backend, world_size=world_size, rank=global_rank)
    torch.cuda.set_device(device)
    print(f"local_rank: {local_rank}, global_rank: {global_rank}, world_size: {world_size}, device: {device}")

    return local_rank, global_rank, world_size, device

def main(config: DictConfig):

    print('start init ddp...')
    local_rank,global_rank, world_size, device = setup_DDP()
    print('end init ddp...')
    # device = torch.device(f"cuda:{os.environ['LOCAL_RANK']}")
    # global_rank = int(os.environ["RANK"])

    is_main_process = True
    is_main_process = 'LOCAL_RANK' not in os.environ or int(os.environ['LOCAL_RANK']) == 0

    # Check missing keys
    missing_keys = OmegaConf.missing_keys(config)
    if missing_keys:
        raise ValueError(f"Got missing keys in config:\n{missing_keys}")

    # Model loading
    module = instantiate(config.model, instantiate_module=False)
    model = module(config=config, device=device)
    model.configure_model()

    print(f"pass 113", config.resume_ckpt)

    if config.resume_ckpt is not None and os.path.exists(config.resume_ckpt):
        state_dict = sst_load_state_dict(config.resume_ckpt)
        m, u = model.model.load_state_dict(state_dict, strict=False)
        print(f"missing key is {m}, unexpected key is {u[:10]}")
    else:
        print(f'no resume_ckpt, load model.load_model_path--------------')

    # Data loading
    from datasets.test_image import EmoTestImageDataset
    from torch.utils.data.distributed import DistributedSampler

    # TODO 加载from yaml
    with open(config.test_data_from_yaml, 'r', encoding='utf-8') as file:
        config.test_data = yaml.safe_load(file)

    if "video_length" in config.test_data:
        config.test_data.pop("video_length")

    high_resolution = config.high_resolution
    is_en = config.is_en
    ti2v_mode = config.ti2v_mode
    if not high_resolution:
        frame_num = 121
        fps = 24
    else:
        frame_num = 81
        fps = 16
    frame_num = 240  #TODO (因为目前在local_size_attn有一个bug，始终为-1，所以导致无法进入缓存更新。因此这里先设置为4，使得不进入缓存更新)
    print(f'是否为720P: {high_resolution},  是否为英语：{is_en}， 是否是ti2v：{ti2v_mode}------')

    test_dataset = EmoTestImageDataset(**config.test_data, high_resolution=high_resolution)
    # test_dataset = EmoTestImageDataset(**config.test_data)
    test_sampler = DistributedSampler(
        test_dataset,
        num_replicas=dist.get_world_size(),
        rank=dist.get_rank(),
        shuffle=False
        )

    test_dataloader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4,
        sampler=test_sampler  # 添加 sampler
    )

    from model_dit.utils.image import tensor2image
    
    # Generate timestamp for output directory
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base_output_dir = config.inference.output_dir
    # output_dir = os.path.join(base_output_dir, config.resume_ckpt.split("/")[-4], config.resume_ckpt.split("/")[-2])
    output_dir = base_output_dir

    print(f"base_output_dir: {base_output_dir}")
    print(f"output_dir with timestamp: {output_dir}")
    if is_main_process:
        os.makedirs(output_dir, exist_ok=True)
        # with open(os.path.join(output_dir, f"infer_config_ema.yaml"), "w") as f:
        #     OmegaConf.save(config, f)

    print(f"Saving outputs to {output_dir}")
    for idx, batch in enumerate(test_dataloader):
        img_name = batch["img_name"][0]
        video_length = batch["video_length"][0]
        audio_path = batch["audio_path"][0]
        if "video_idx" in batch:
            video_idx = batch["video_idx"][0]
        else:
            video_idx = idx
        if video_length > 1:
            config.inference.repeat_times = 1

        for i in (range(config.inference.repeat_times)):
            # Seed everything 
            seed_everything(config.seed + i)
            # resolution = (config.test_data.width, config.test_data.height)

            video = model.predict_step(batch=batch, guidance_scale=config.inference.guidance_scale,
                                       ema_infer=False,
                                       offload_model=config.inference.offload_model,
                                       use_cfg_zero_star=config.inference.use_cfg_zero_star,
                                       ti2v_mode=ti2v_mode, frame_num=frame_num, is_en=is_en)

            print(f'test line 206 {video.shape}---')

            filename = os.path.basename(config.test_data_from_yaml)  # 获取 "Charming.yaml"
            name_without_extension = os.path.splitext(filename)[0]  # 获取 "Charming"
            print(f'class: {name_without_extension}')

            if high_resolution:
                name_without_extension = f"{name_without_extension}_720P_is_en_{is_en}"
            else:
                name_without_extension = f"{name_without_extension}_540P_is_en_{is_en}"

            output_name = f"idx-{video_idx}.mp4"
            save_dir = os.path.join(output_dir, name_without_extension)
            os.makedirs(save_dir, exist_ok=True)
                
            save_path = os.path.join(save_dir, output_name)

            print(f"save video to {save_path}")
            
            # cache_video(
            #         tensor=video[None],
            #         save_file=save_path,
            #         # fps=config.data.sample_fps,
            #         fps=fps,
            #         nrow=1,
            #         normalize=True,
            #         value_range=(-1, 1))
            
            write_video(save_path, video[0], fps=fps)
            
    print("finish validation!!!")

def run(config, resume_ckpt, devices=8, num_nodes=1, lang='en', res='720P', mode='ti2v'):
    cfg = OmegaConf.load(config)
    cfg.resume_ckpt = resume_ckpt
    if cfg.resume_ckpt == "None":
        cfg.resume_ckpt = None

    print(f"resume_ckpt: {cfg.resume_ckpt}")
    rank_zero_info(f"=========load config from {config}==========")
    cfg.inference.output_dir = os.path.join(cfg.inference.output_dir, os.path.basename(config)[:-5])
    torch.set_grad_enabled(False)

    if lang == 'en':
        cfg.is_en = True
    else:
        cfg.is_en = False
    if res == '720P':
        cfg.high_resolution = True
    else:
        cfg.high_resolution = False
    if mode == 'ti2v':
        cfg.ti2v_mode = True
    else:
        cfg.ti2v_mode = False

    main(cfg)

if __name__ == "__main__":
    fire.Fire(run)