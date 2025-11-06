"""
Main script for inference.

Usage:

python test.py --config_path ./configs/config.yaml --resume_ckpt ./path/to/checkpoint.ckpt

"""

import argparse
import os
import signal

import torch
# import torch.distributed as dist

from lightning import seed_everything
# from lightning.pytorch.utilities import rank_zero_info
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
import ffmpeg
import glob
import sys
# from lightning.pytorch.utilities.deepspeed import convert_zero_checkpoint_to_fp32_state_dict
from tools.zero_to_fp32 import convert_zero_checkpoint_to_fp32_state_dict
from model_dit.utils.util import instantiate, save_videos_grid


def main(config: DictConfig):
    """Main entry point for inference."""
    # dist.init_process_group("nccl")
    device = torch.device(f"cuda:{os.environ['LOCAL_RANK']}")
    # Check missing keys
    missing_keys = OmegaConf.missing_keys(config)
    if missing_keys:
        raise ValueError(f"Got missing keys in config:\n{missing_keys}")

    # Model loading
    module = instantiate(config.model, instantiate_module=False)
    model = module(config=config, device=device)
    dtype = torch.float32
    if "16" == config.trainer.precision or "16-mixed" == config.trainer.precision or "16-true" == config.trainer.precision:
        dtype = torch.float16
    elif "bf16" == config.trainer.precision or "bf16-mixed" == config.trainer.precision or "bf16-true" == config.trainer.precision:
        dtype = torch.bfloat16
    
    # dist.init_process_group("nccl")
    model.configure_model()
    is_main_process = 'LOCAL_RANK' not in os.environ or int(os.environ['LOCAL_RANK']) == 0

    # DEBUG model params
    # for name, module in model.model.named_modules():
    #     print(f"{name=}")
        # for search_name in video_module_name_list:
        #     if search_name in name:
        #         for params in module.parameters():
        #             params.requires_grad = True
    weight = model.model.img_in.proj.weight.to(dtype=torch.float32)
    # weight = model.model.patch_embed.proj.weight.to(dtype=torch.float32)
    # rank_zero_info(f"before load checkpoint")
    # rank_zero_info(f"{weight.shape=}")
    # rank_zero_info(f"{weight[:, :16].unique()=} {weight[:, 16:].unique()=}")

    if config.resume_ckpt is not None and os.path.exists(config.resume_ckpt):
        if os.path.isfile(config.resume_ckpt):
            print(f"Loading model from checkpoint: {config.resume_ckpt}")
            ckpt = torch.load(config.resume_ckpt, mmap=True, map_location="cpu")
        elif os.path.isdir(config.resume_ckpt):
            zero_ckpt_dir = config.resume_ckpt
            ckpt_path = zero_ckpt_dir[:-4] + 'pth'
            if not os.path.exists(ckpt_path) and is_main_process:
                convert_zero_checkpoint_to_fp32_state_dict(zero_ckpt_dir, ckpt_path)
            # dist.barrier()
            ckpt = torch.load(ckpt_path, mmap=True, map_location="cpu")
            
        print(f"{ckpt.keys()=}")
        if "state_dict" in ckpt:
            m, u = model.load_state_dict(ckpt["state_dict"], strict=False)
        elif "model" in ckpt:
            m, u = model.load_state_dict(ckpt["model"], strict=False)
        else:
            m, u = model.load_state_dict(ckpt, strict=False)
            
        print(f"missing key len is {len(m)}, unexpected key len is {len(u)}")
        print(f"unexpected key is {u}")
    model.to(device=device)
    model.eval()
    
    # DEBUG model params
    weight = model.model.img_in.proj.weight.to(dtype=torch.float32)
    # weight = model.model.patch_embed.proj.weight.to(dtype=torch.float32)
    print(f"{weight[:, :16].unique()=} {weight[:, 16:].unique()=}")

    # Data loading
    from datasets.test_image import EmoTestImageDataset

    test_dataset = EmoTestImageDataset(**config.test_data, resize=True, crop=False)
    test_dataloader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4,
    )

    from model_dit.utils.image import tensor2image

    output_dir = config.inference.output_dir
    output_dir = os.path.join(output_dir, os.path.basename(config.resume_ckpt)) if config.resume_ckpt is not None \
        else os.path.join(output_dir, "DEBUG")
    if is_main_process:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "infer_config.yaml"), "w") as f:
            OmegaConf.save(config, f)
    
    print(f"Saving outputs to {output_dir}")
    ema_infer = config.inference.get("ema_infer", True)
    print(f"Inference using EMA: {ema_infer}")
    for idx, batch in enumerate(test_dataloader):
        img_name = batch["img_name"][0]
        video_length = batch["video_length"][0]
        audio_path = batch["audio_path"][0]
        if video_length > 1:
            config.inference.repeat_times = 1

        for i in tqdm(range(config.inference.repeat_times)):
            # Seed everything
            seed_everything(config.seed + i)
            # Generate images
            
            outputs = model.predict_step(batch=batch, guidance_scale=config.inference.guidance_scale, ema_infer=ema_infer)
            if is_main_process:
                output_name = f"{img_name}_repeat-{i}_generated_noaudio.mp4"
                # save_dir = os.path.join(output_dir, img_name) # For Image save only, Image name as dir and Image item
                save_dir = output_dir
                os.makedirs(save_dir, exist_ok=True)
                    
                new_save_path = ""
                save_path = os.path.join(save_dir, output_name)
                
                save_videos_grid(
                    outputs.cpu().detach().to(dtype=torch.float32),
                    save_path,
                    n_rows=3,
                    fps=config.data.train_fps,
                )
                if os.path.exists(audio_path):
                    stream = ffmpeg.input(save_path)
                    audio = ffmpeg.input(audio_path)
                    new_save_path = save_path.replace("_generated_noaudio.mp4", ".mp4")
                    ffmpeg.output(
                        stream.video,
                        audio.audio,
                        new_save_path,
                        vcodec="copy",
                        acodec="aac",
                        shortest=None,
                        loglevel="error",
                    ).run()
                    os.remove(save_path)

    print("finish validation!!!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", type=str)
    parser.add_argument("-r", "--resume_ckpt", type=str, default=None)
    parser.add_argument("--devices", type=int)
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    # cfg.inference.output_dir = os.path.join("./outputs/inference", os.path.basename(args.config)[:-5])
    cfg.inference.output_dir = os.path.join(cfg.inference.output_dir, os.path.basename(args.config)[:-5])
    if args.resume_ckpt is not None:
        print(f"Loading model from checkpoint: {args.resume_ckpt}")
        cfg.resume_ckpt = args.resume_ckpt
    torch.set_grad_enabled(False)

    main(cfg)
    os.kill(os.getpid(), signal.SIGTERM)




