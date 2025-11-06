# from ..model_dit.models.hyvideo.vae.autoencoder_kl_causal_3d import AutoencoderKLCausal3D
import sys
sys.path.append("/mnt/weka/hw_workspace/video-dit-main-0107/")
from model_dit.models.hyvideo.vae.autoencoder_kl_causal_3d import AutoencoderKLCausal3D
import torch
import numpy as np
import imageio
import os
from einops import rearrange
from decord import VideoReader
device = torch.device("cuda")
# vae_model_path = ""
vae_model_path="/data/hongwei/pretrained_weights/hunyuan-video-t2v-720p/vae"
  
vae = AutoencoderKLCausal3D.from_pretrained(vae_model_path)
            # freeze vae
vae.requires_grad_(False)
vae.to(device=device,dtype=torch.bfloat16)

def get_video_clip(video_path, start_index, end_index):
    video_reader = VideoReader(str(video_path[0, 0]))
    video_clip = video_reader.get_batch(range(start_index, end_index)).asnumpy()
    return video_clip, video_reader.get_avg_fps()

def decode_latents(latents: torch.Tensor) -> torch.Tensor:
    # import pdb; pdb.set_trace()
    latents = 1 / vae.config.scaling_factor * latents
    # b c f h w
    image = vae.decode(latents.to(dtype=vae.dtype)).sample # first frame is the single image.
    return (image / 2.0 + 0.5).clamp(0, 1)

def save_latents(latents, ref_image_latents, save_path, feature_name="",npz_path=""):
    latents = torch.from_numpy(latents)
    ref_image_latents = torch.from_numpy(ref_image_latents)
    npz_name = os.path.basename(npz_path)

    save_video_path = os.path.join(save_path, f"./{npz_name}_{feature_name}.mp4")
    if os.path.exists(save_video_path):
        return

    decode_latent = decode_latents(latents.cuda())[0].cpu()
    decode_ref = decode_latents(ref_image_latents.cuda()).cpu()
    # print(f"{decode_ref.shape=} {decode_latent.shape}")
    decode_ref = decode_ref[0, :, 0].permute(1, 2, 0).cpu().detach().to(dtype=torch.float32).clamp(0, 1).numpy()
    decode_ref = (decode_ref * 255).astype("uint8")
    # c f h w [-1, 1]
    videos_save = []
    for i in range(decode_latent.size(1)):
        img_item = rearrange(decode_latent[:, i, :, :], "c h w -> h w c").cpu().detach()
        img_item = img_item.to(dtype=torch.float32).clamp(0, 1).numpy()
        img_item = (img_item * 255).astype("uint8")
        videos_save.append(np.concatenate([decode_ref, img_item], axis=1))
    import imageio
    #save_dir = f"{self.config.ckpt_dir}/{self.config.exp_name}"
    # save_dir = os.path.join(save_path, f"sample_{self.trainer.global_step}")
    os.makedirs(save_path, exist_ok=True)
    save_video_path = os.path.join(save_path, f"./{npz_name}_{feature_name}.mp4")
    imageio.mimwrite(save_video_path, videos_save, fps=24)




npz_path_root = "/mnt/weka/hw_workspace/video-dit-main-0107/tmp_train_states_new"


for file_name in os.listdir(npz_path_root):
    if "mp4" in file_name:
        continue
    npz_path = os.path.join(npz_path_root, file_name)
    npz = np.load(npz_path)

    import pdb; pdb.set_trace()

    video_path = npz["video_path"]
    audio_start_indices = npz["audio_start_indices"]
    audio_end_indices = npz["audio_end_indices"]
    video_clip, original_fps = get_video_clip(video_path, audio_start_indices[0], audio_end_indices[0])

    save_path = "/mnt/weka/hw_workspace/video-dit-main-0107/tmp_train_states_new"
    save_video_path = os.path.join(save_path, f"{os.path.basename(npz_path)}_ori_video_24fps.mp4")
    
    if not os.path.exists(save_video_path):
        import imageio
        imageio.mimwrite(save_video_path, video_clip, fps=24)
    
    save_video_path = os.path.join(save_path, f"{os.path.basename(npz_path)}_ori_video_clip.mp4")
    if not os.path.exists(save_video_path):
        start_time = audio_start_indices[0] / original_fps
        duration = float(audio_end_indices[0] - audio_start_indices[0]) / original_fps
        ffmpeg_cmd = f"ffmpeg -y -ss {start_time} -t {duration} -i {video_path[0,0]} -c copy {save_video_path}"
        os.system(ffmpeg_cmd)
    
    # import pdb; pdb.set_trace()
    
    # save_path = "/mnt/weka/hw_workspace/video-dit-main-0107/tmp_train_states_new"
    # model_pred_denoise = npz["model_pred_denoise"]
    # latents = npz["latents"]
    # ref_image_latents = npz["ref_image_latents"]

    # save_latents(model_pred_denoise, ref_image_latents, save_path, feature_name="model_pred_denoise",npz_path=npz_path)
    # save_latents(latents, ref_image_latents, save_path, feature_name="latents",npz_path=npz_path)