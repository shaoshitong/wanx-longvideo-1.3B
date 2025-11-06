import os
import random
import shutil
import copy
from pathlib import Path

import imageio
import numpy as np
from decord import VideoReader
from PIL import Image


def video_rename():
    # 设置图像文件夹路径和输出视频文件名
    # flux000_896x512 avatar02_896x512 anime02_896x512 youtuber06_896x512
    # 4qN8osgzSf4-loopy1
    # EeZp9T0XKUo-historical02
    # Sj4Sf2tXNVc-avatar02
    # U3CLbv-vMUw-anime02
    key_name = "global_step=2000"
    video_folds = [
        "/mnt/weka/hw_workspace/sr_workspace/exp_YXC/emo_stage2_PGSWNoFF_TMP_HW830V_RF_512_WithMask/S2_valid/EeZp9T0XKUo-EeZp9T0XKUo",
        "/mnt/weka/hw_workspace/sr_workspace/exp_YXC/emo_stage2_PGSWNoFF_TMP_HW830V_RF_512_WithMask/S2_valid/oltACH8fdjI-oltACH8fdjI",
        "/mnt/weka/hw_workspace/sr_workspace/exp_YXC/emo_stage2_PGSWNoFF_TMP_HW830V_RF_512_WithMask/S2_valid/mEcqdIejKBE-oltACH8fdjI",
        # "/mnt/weka/hw_workspace/sr_workspace/exp_YXC/emo_stage2_DTMP_HW830V_768_NoMask_RF/S2_valid/Sj4Sf2tXNVc-avatar02",
        # "/mnt/weka/hw_workspace/sr_workspace/exp_YXC/emo_stage2_DTMP_HW830V_768_NoMask_RF/S2_valid/U3CLbv-vMUw-anime02",
    ]
    for image_folder in video_folds:
        # 获取图像文件名，并按顺序排序
        vid_paths = [os.path.join(image_folder, img) for img in os.listdir(image_folder) if img.find(key_name) != -1]
        vid_path = vid_paths[0]
        video_filename = image_folder.split("/")
        video_filename = f"./{video_filename[-2]}-{video_filename[-1]}-{os.path.basename(vid_path)}"

        shutil.copy(vid_path, video_filename)

        print(f"Video saved as {video_filename}")


def img2video():
    # 设置图像文件夹路径和输出视频文件名
    # flux000_896x512 avatar02_896x512 anime02_896x512 youtuber06_896x512
    # EeZp9T0XKUo
    # U3CLbv-vMUw
    # 4qN8osgzSf4
    # Sj4Sf2tXNVc
    # mEcqdIejKBE
    # oltACH8fdjI

    img_folds = [
        # "/mnt/weka/hw_workspace/sr_workspace/exp_YXC/emo_stage1_HW99KV_RF_768_WithMask/S1_valid/EeZp9T0XKUo/032000",
        # "/mnt/weka/hw_workspace/sr_workspace/exp_YXC/emo_stage1_HW99KV_RF_768_WithMask/S1_valid/4qN8osgzSf4/032000",
        # "/mnt/weka/hw_workspace/sr_workspace/exp_YXC/emo_stage1_HW99KV_RF_768_WithMask/S1_valid/mEcqdIejKBE/032000",
        # "/mnt/weka/hw_workspace/sr_workspace/exp_YXC/emo_stage1_HW99KV_RF_768_WithMask/S1_valid/oltACH8fdjI/032000",
        "/mnt/weka/hw_workspace/sr_workspace/video-dit-YXC/outputs/inference/001_768x768",
        "/mnt/weka/hw_workspace/sr_workspace/video-dit-YXC/outputs/inference/002_768x768",
        "/mnt/weka/hw_workspace/sr_workspace/video-dit-YXC/outputs/inference/003_768x768",
        "/mnt/weka/hw_workspace/sr_workspace/video-dit-YXC/outputs/inference/004_768x768",
        "/mnt/weka/hw_workspace/sr_workspace/video-dit-YXC/outputs/inference/005_768x768",
    ]
    for image_folder in img_folds:
        video_filename = image_folder.split("/")
        video_filename = f"{video_filename[-1]}.mp4"

        # 获取图像文件名，并按顺序排序
        images = [os.path.join(image_folder, img) for img in os.listdir(image_folder) if img.endswith(".png")]
        images.sort()  # 根据需要进行排序

        im_to_write_clip = []
        for img_path in images:
            im_to_write_clip.append(np.array(Image.open(img_path)))
        imageio.mimwrite(f"./{video_filename}.mp4", im_to_write_clip, fps=8)

        print(f"Video saved as {video_filename}")


def video_first_frame_save():
    # OutPut audio from video
    # ffmpeg -i input.mp4 -vn -acodec pcm_s16le -ar 44100 -ac 2 output.wav
    video_path = "/mnt/weka/hw_workspace/sr_workspace/emo-dit-YXC/WQ_MINI_Data_10/Lz8qWI1ixGs-Scene-007+resampled.mp4"
    save_name = "WQ10V_Lz8qWI1ixGs"
    reader = imageio.get_reader(video_path)

    # 获取第一帧
    first_frame = reader.get_data(0)

    # 将 NumPy 数组转换为 PIL 图像
    image = Image.fromarray(first_frame)

    # 保存为 PNG 格式
    image.save(os.path.basename(save_name + ".jpg"))


def clip_20video():
    npz_all = np.load("/mnt/weka/hw_workspace/sr_workspace/dataset/WQ_MINI_Data.npz", allow_pickle=True)["arr_0"]
    res = []
    # for i, item in enumerate(npz_all):
    #     if "EeZp9T0XKUo" in item[1]:
    #         res.append(item)
    #         print(i)
    #         break
    select_list = random.sample(range(0, len(npz_all)), 20)
    for i in select_list:
        res.append(npz_all[i])
    np.savez("./WQ_MINI_Data20.npz", arr_0=np.array(res))
    # for


def print_video_list():
    index = np.load("/mnt/weka/hw_workspace/sr_workspace/dataset/WQ_MINI_Data_10.npz", allow_pickle=True)["arr_0"]
    copy_dist_path = "./WQ_MINI_Data_10"
    if copy_dist_path != "":
        os.makedirs(copy_dist_path, exist_ok=True)
    data_root_paths = sorted(list(set([str(Path(entry[0]) / "videos_resampled") for entry in index])))
    vid_meta = [
        (data_root_paths.index(str(Path(entry[0]) / "videos_resampled")), str(Path(entry[0]) / "metadata" / entry[1]))
        for entry in index
    ]
    print(f"{len(vid_meta)=}")
    import time

    for video_dset_idx, video_meta_dir in vid_meta:
        try:
            video_metadata = dict(np.load((Path(video_meta_dir) / "metadata.npz"), allow_pickle=True))["arr_0"].item()
            video_meta_path = Path(video_meta_dir) / "metadata.npz"
            modification_time = video_meta_path.stat().st_mtime

            # 转换为可读格式
            readable_time = time.ctime(modification_time)

            print(f"readable_time: {readable_time}")
            video_path = str(Path(data_root_paths[video_dset_idx]) / video_metadata["path_to_video"])
            print(video_path)
            video_reader = VideoReader(video_path)
            ref_img = video_reader[0].asnumpy()
            if copy_dist_path != "":
                shutil.copy(video_path, copy_dist_path)
            print(f"{ref_img.shape=}")
        except Exception as e:
            import traceback

            traceback.print_exc()


def split_audio_temporal_param():
    import torch

    params = torch.load(
        "/mnt/weka/hw_workspace/sr_workspace/exp_YXC/emo_stage2_HW830V_RF_768_WithMask_OnlyAudioTMP/denoising_dit-10000.pth",
        map_location="cpu",
    )
    res = {}
    for name, param in params.items():
        if name.find("temporal") != -1:
            res[name] = param
    torch.save(res, "./emo_stage2_HW830V_RF_768_WithMask_Only_Motion.pth")


def rename_ckpt():
    ckpt_path = "/mnt/weka/hw_workspace/sr_workspace/video-dit-YXC/outputs/ckpt/stage2_allegro1_5B_CC_DQVAE_RF_Fast/epoch=0-step=19750.ckpt"
    vae_path = "/data/hongwei/pretrained_weights/DQ_vae_ckpt/vae.pth"
    import torch

    params = torch.load(
        ckpt_path,
        map_location="cpu",
    )
    vae_params = torch.load(
        vae_path,
        map_location="cpu",
    )
    print(params.keys())
    res = copy.deepcopy(params["state_dict"])
    
    for name, param in vae_params.items():
        res[f"vae.{name}"] = param
    params["state_dict"] = res
    torch.save(params, "/mnt/weka/hw_workspace/sr_workspace/video-dit-YXC/outputs/ckpt/stage2_allegro1_5B_CC_DQVAE_RF_Fast/with_vae_epoch=0-step=19750.ckpt")

def deel_ckpt():
    import torch
    ckpt_path = "/mnt/weka/hw_workspace/hw_workspace/submit_workspace/video-dit/outputs/ckpt/stage2_hunyuan_norm_init_540x960x33_DeepSpeed3/epoch=0-step=15100.pth"
    ckpt = torch.load(ckpt_path, mmap=True, map_location="cpu")
    res = copy.deepcopy(ckpt)
    res["state_dict"] = {}
    for k, v in ckpt['state_dict'].items():
        if "audio" in k:
            continue
        if "model." in k:
            name = k.split("model.")[-1]
            name = "model_ema." + name
            print(f"{k=}")
            print(f"{name=}")
            res['state_dict'][name] = v
        res["state_dict"][k] = v
    # print(ckpt.keys())
    # del ckpt["hparams_name"]
    # del ckpt["hyper_parameters"]
    # del ckpt["hparams_type"]
    torch.save(res, "/mnt/weka/hw_workspace/hw_workspace/submit_workspace/video-dit/outputs/ckpt/stage2_hunyuan_norm_init_540x960x33_DeepSpeed3/with_EMA_epoch=0-step=15100.pth")

def check_imgio():
    videos_save = []
    for i in range(20):
        img_item = np.zeros((512, 512, 3))
        img_item = (img_item * 255).astype("uint8")
        videos_save.append(img_item)
    import imageio
    imageio.mimwrite(f"./debug", videos_save, fps=25)

if __name__ == "__main__":
    # video_first_frame_save()
    # video_rename()
    # img2video()
    # clip_20video()
    # print_video_list()
    # split_audio_temporal_param()
    # rename_ckpt()
    deel_ckpt()
    # check_imgio()
