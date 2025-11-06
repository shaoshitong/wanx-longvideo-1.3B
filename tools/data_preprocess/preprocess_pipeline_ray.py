import os
import sys
import fire
import numpy as np
import torch
from einops import rearrange
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
from typing import Any, Dict, Tuple, Optional, List
from preprocess.utils import find_available_file_path, get_videos, get_videos_clip, save_videos_clip
import glob
import random
from pathlib import Path
from PIL import Image
from filelock import FileLock
import subprocess
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool, cpu_count
from functools import partial
import ray
import json
# base_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '/mnt/weka/xl_workspace/video-dit/model_dit'))
# sys.path.insert(0, base_root)

# os.environ['PYTHONPATH'] = '/mnt/weka/xl_workspace/video-dit/model_dit'

@ray.remote
def save_text_emb_from_mllm(
    prompt,
    save_file,
    text_encoder,
    text_encoder_2,
    device,
):
    with torch.no_grad():
        prompt = [prompt.strip()]
        prompt_embeds, prompt_mask = ray.get(encode_prompt.remote(
            prompt=prompt,
            device=device,
            num_videos_per_prompt=1,
            do_classifier_free_guidance=False,
            negative_prompt=None,
            prompt_embeds=None,
            attention_mask=None,
            negative_prompt_embeds=None,
            negative_attention_mask=None,
            lora_scale=None,
            clip_skip=None,
            text_encoder=text_encoder,
            data_type="video",
        ))
        
        prompt_embeds_2, prompt_mask_2 = ray.get(encode_prompt.remote(
            prompt=prompt,
            device=device,
            num_videos_per_prompt=1,
            do_classifier_free_guidance=False,
            negative_prompt=None,
            prompt_embeds=None,
            attention_mask=None,
            negative_prompt_embeds=None,
            negative_attention_mask=None,
            lora_scale=None,
            clip_skip=None,
            text_encoder=text_encoder_2,
            data_type="video",
        ))
        
    all_text_embeds_clip = prompt_embeds_2.cpu().numpy()
    all_text_embeds_llm = prompt_embeds.cpu().numpy()
    all_text_mask_llm = prompt_mask.cpu().numpy()

    sample = dict(
        text_embeds_clip=all_text_embeds_clip,
        text_embeds_llm=all_text_embeds_llm,
        text_mask_llm=all_text_mask_llm,
    )

    # import pdb; pdb.set_trace()
    # print(save_file)

    os.makedirs(os.path.dirname(save_file), exist_ok=True)
    lock = FileLock(f"{save_file}.lock")
    with lock:
        np.savez_compressed(save_file, **sample)
        
    return True

@ray.remote
def save_img_emb_from_mllm(
    video_path,
    save_file,
    text_encoder,
    prompt
):
    video_info = np.load(video_path, allow_pickle=True)
    raw_image = video_info['vid_image_pixel'][0]
    if raw_image.max() <= 1:
        raw_image = raw_image * 255.0

    raw_image = np.transpose(raw_image, (1,2,0)).astype('uint8')
    raw_image = Image.fromarray(raw_image, 'RGB')
    
    with torch.no_grad():
        batch_encoding = text_encoder.processor(text=prompt, images=raw_image, return_tensors='pt').to(0, torch.float16)
        output = text_encoder.encode(
                batch_encoding,
                use_attention_mask=None,
                output_hidden_states=False,
                do_sample=False,
                hidden_state_skip_layer=0,
                return_texts=False,
            )
    # output = text_encoder.encode(batch_encoding, hidden_state_skip_layer=0)
    # print(output.hidden_state.size()) # B, N, 4096
    # for k, v in batch_encoding.items():print(k, v.shape)
    clip_emb = output.hidden_state.cpu().numpy()
    sample = dict(clip_emb=clip_emb)
    
    # import pdb; pdb.set_trace()
    os.makedirs(os.path.dirname(save_file), exist_ok=True)
    lock = FileLock(f"{save_file}.lock")
    with lock:
        np.savez_compressed(save_file, **sample)
    
    return True
    
    
# adapt from hyvideo.diffusion.pipelines.HunyuanVideoPipeline
# @ray.remote
def encode_prompt(
    prompt,
    device,
    num_videos_per_prompt,
    do_classifier_free_guidance,
    text_encoder,
    negative_prompt=None,
    prompt_embeds: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    negative_prompt_embeds: Optional[torch.Tensor] = None,
    negative_attention_mask: Optional[torch.Tensor] = None,
    lora_scale: Optional[float] = None,
    clip_skip: Optional[int] = None,
    data_type: Optional[str] = "image",
):
    r"""
    Encodes the prompt into text encoder hidden states.

    Args:
        prompt (`str` or `List[str]`, *optional*):
            prompt to be encoded
        device: (`torch.device`):
            torch device
        num_videos_per_prompt (`int`):
            number of videos that should be generated per prompt
        do_classifier_free_guidance (`bool`):
            whether to use classifier free guidance or not
        negative_prompt (`str` or `List[str]`, *optional*):
            The prompt or prompts not to guide the video generation. If not defined, one has to pass
            `negative_prompt_embeds` instead. Ignored when not using guidance (i.e., ignored if `guidance_scale` is
            less than `1`).
        prompt_embeds (`torch.Tensor`, *optional*):
            Pre-generated text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt weighting. If not
            provided, text embeddings will be generated from `prompt` input argument.
        attention_mask (`torch.Tensor`, *optional*):
        negative_prompt_embeds (`torch.Tensor`, *optional*):
            Pre-generated negative text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt
            weighting. If not provided, negative_prompt_embeds will be generated from `negative_prompt` input
            argument.
        negative_attention_mask (`torch.Tensor`, *optional*):
        lora_scale (`float`, *optional*):
            A LoRA scale that will be applied to all LoRA layers of the text encoder if LoRA layers are loaded.
        clip_skip (`int`, *optional*):
            Number of layers to be skipped from CLIP while computing the prompt embeddings. A value of 1 means that
            the output of the pre-final layer will be used for computing the prompt embeddings.
        text_encoder (TextEncoder, *optional*):
        data_type (`str`, *optional*):
    """
    assert text_encoder is not None

    if prompt is not None and isinstance(prompt, str):
        batch_size = 1
    elif prompt is not None and isinstance(prompt, list):
        batch_size = len(prompt)
    else:
        batch_size = prompt_embeds.shape[0]
    
    if prompt_embeds is None:
        text_inputs = text_encoder.text2tokens(prompt, data_type=data_type)

        if clip_skip is None:
            prompt_outputs = text_encoder.encode(text_inputs, data_type=data_type, device=device)
            prompt_embeds = prompt_outputs.hidden_state
        else:
            prompt_outputs = text_encoder.encode(
                text_inputs,
                output_hidden_states=True,
                data_type=data_type,
                device=device,
            )
            # Access the `hidden_states` first, that contains a tuple of
            # all the hidden states from the encoder layers. Then index into
            # the tuple to access the hidden states from the desired layer.
            prompt_embeds = prompt_outputs.hidden_states_list[-(clip_skip + 1)]
            # We also need to apply the final LayerNorm here to not mess with the
            # representations. The `last_hidden_states` that we typically use for
            # obtaining the final prompt representations passes through the LayerNorm
            # layer.
            prompt_embeds = text_encoder.model.text_model.final_layer_norm(
                prompt_embeds
            )

        attention_mask = prompt_outputs.attention_mask
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
            bs_embed, seq_len = attention_mask.shape
            attention_mask = attention_mask.repeat(1, num_videos_per_prompt)
            attention_mask = attention_mask.view(
                bs_embed * num_videos_per_prompt, seq_len
            )
        
    prompt_embeds_dtype = text_encoder.dtype
    prompt_embeds = prompt_embeds.to(dtype=prompt_embeds_dtype, device=device)

    if prompt_embeds.ndim == 2:
        bs_embed, _ = prompt_embeds.shape
        # duplicate text embeddings for each generation per prompt, using mps friendly method
        prompt_embeds = prompt_embeds.repeat(1, num_videos_per_prompt)
        prompt_embeds = prompt_embeds.view(bs_embed * num_videos_per_prompt, -1)
    else:
        bs_embed, seq_len, _ = prompt_embeds.shape
        # duplicate text embeddings for each generation per prompt, using mps friendly method
        prompt_embeds = prompt_embeds.repeat(1, num_videos_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(
            bs_embed * num_videos_per_prompt, seq_len, -1
        )
    
    return prompt_embeds, attention_mask


def save_text_emb_from_mllm_batch(new_batch, save_batch, text_encoder, text_encoder_2, device):

    with torch.no_grad():
        prompt = [txt.strip() for txt in new_batch]
        prompt_embeds, prompt_mask = encode_prompt(
            prompt=prompt,
            device=device,
            num_videos_per_prompt=1,
            do_classifier_free_guidance=False,
            negative_prompt=None,
            prompt_embeds=None,
            attention_mask=None,
            negative_prompt_embeds=None,
            negative_attention_mask=None,
            lora_scale=None,
            clip_skip=None,
            text_encoder=text_encoder,
            data_type="video",
        )
        
        prompt_embeds_2, prompt_mask_2 = encode_prompt(
            prompt=prompt,
            device=device,
            num_videos_per_prompt=1,
            do_classifier_free_guidance=False,
            negative_prompt=None,
            prompt_embeds=None,
            attention_mask=None,
            negative_prompt_embeds=None,
            negative_attention_mask=None,
            lora_scale=None,
            clip_skip=None,
            text_encoder=text_encoder_2,
            data_type="video",
        )
    
    all_text_embeds_clip = prompt_embeds_2.cpu().numpy()
    all_text_embeds_llm = prompt_embeds.cpu().numpy()
    all_text_mask_llm = prompt_mask.cpu().numpy()

    for save_i, save_file in enumerate(save_batch):
        sample = dict(
            text_embeds_clip=all_text_embeds_clip[save_i:save_i+1],
            text_embeds_llm=all_text_embeds_llm[save_i:save_i+1],
            text_mask_llm=all_text_mask_llm[save_i:save_i+1],
        )
        # for k, v in sample.items(): print(k, v.shape)
        # import pdb; pdb.set_trace()
        os.makedirs(os.path.dirname(save_file), exist_ok=True)
        lock = FileLock(f"{save_file}.lock")
        with lock:
            np.savez_compressed(save_file, **sample)


@ray.remote
def load_image_from_npz(video_path, mode='img'):
    if mode=='vae':
        video_info = np.load(video_path, allow_pickle=True)
        vid_image_pixel = video_info['vid_image_pixel']
        past_image_pixel = video_info['past_image_pixel']
        if vid_image_pixel.max() <= 1:
            vid_image_pixel = vid_image_pixel * 2 - 1
            past_image_pixel = past_image_pixel * 2 - 1
        else:
            vid_image_pixel = vid_image_pixel / 255.0 * 2 - 1
            past_image_pixel = past_image_pixel / 255.0 * 2 - 1

        raw_image = [vid_image_pixel, past_image_pixel]
    else:
        try:
            video_info = np.load(video_path, allow_pickle=True)
            raw_image = video_info['vid_image_pixel'][0]
            if raw_image.max() <= 1:
                raw_image = raw_image * 255.0
            raw_image = np.transpose(raw_image, (1,2,0)).astype('uint8')
            raw_image = Image.fromarray(raw_image, 'RGB')
        except:
            raw_image = None

    return raw_image

@ray.remote
def save_npz(sample, save_file):
    os.makedirs(os.path.dirname(save_file), exist_ok=True)
    lock = FileLock(f"{save_file}.lock")
    with lock:
        np.savez_compressed(save_file, **sample)
    return True

def save_img_emb_from_mllm_batch(
    video_paths,
    save_files,
    text_encoder,
    prompt
):  
    raw_image_batch = [load_image_from_npz.remote(video_path) for video_path in video_paths]
    raw_image_batch = ray.get(raw_image_batch)
    prompt_batch = [prompt for _ in range(len(raw_image_batch))]
    
    all_sample = []
    all_file = []
    for i in range(len(raw_image_batch)):
        save_file = save_files[i]
        if os.path.exists(save_file): continue

        raw_image = raw_image_batch[i]
        if raw_image is None: continue

        prompt = prompt_batch[i]
        
        with torch.no_grad():
            batch_encoding = text_encoder.processor(text=prompt, images=raw_image, return_tensors='pt').to(0, torch.float16)
            output = text_encoder.encode(
                    batch_encoding,
                    use_attention_mask=None,
                    output_hidden_states=False,
                    do_sample=False,
                    hidden_state_skip_layer=0,
                    return_texts=False,
                )
        # output = text_encoder.encode(batch_encoding, hidden_state_skip_layer=0)
        # print(output.hidden_state.size()) # B, N, 4096
        # for k, v in batch_encoding.items():print(k, v.shape)

        clip_emb = output.hidden_state.cpu().numpy()
        sample = dict(clip_emb=clip_emb)
        all_sample.append(sample)
        all_file.append(save_file)
        
    # import pdb; pdb.set_trace()
    [save_npz.remote(all_sample[i], all_file[i]) for i in range(len(all_sample))]
   
def save_vae_batch(
    video_paths,
    save_files,
    vae,
    device
):  
    raw_image_batch = [load_image_from_npz.remote(video_path, mode='vae') for video_path in video_paths]
    raw_image_batch = ray.get(raw_image_batch)
    
    pixel_values_motion = []
    pixel_values_vid = []

    for batch in raw_image_batch:
        pixel_values_motion.append(batch[1])
        pixel_values_vid.append(batch[0])
    
    pixel_values_motion = np.array(pixel_values_motion)
    pixel_values_vid = np.array(pixel_values_vid)

    pixel_values_motion = torch.from_numpy(pixel_values_motion).to(torch.float16)
    pixel_values_vid = torch.from_numpy(pixel_values_vid).to(torch.float16)
    
    # Rearrange dimensions & Move data to device
    pixel_values_motion = rearrange(pixel_values_motion, "B T C H W -> B C T H W").to(device)
    pixel_values_vid = rearrange(pixel_values_vid, "B T C H W -> B C T H W").to(device)
    
    with torch.no_grad():
        motion_latents = vae.encode(pixel_values_motion).latent_dist.sample()
        motion_latents = motion_latents * vae.config.scaling_factor

        vid_latents = vae.encode(pixel_values_vid).latent_dist.sample()
        vid_latents = vid_latents * vae.config.scaling_factor

    motion_latents = motion_latents.cpu().numpy()
    vid_latents = vid_latents.cpu().numpy()
    
    all_sample = []
    all_file = []
    for save_i, save_file in enumerate(save_files):
        sample = dict(
            past_latents=motion_latents[save_i:save_i+1],
            vid_latents=vid_latents[save_i:save_i+1],
        )
        
        if os.path.exists(save_file): continue
        all_sample.append(sample)
        all_file.append(save_file)
    
    # import pdb; pdb.set_trace()

    [save_npz.remote(all_sample[i], all_file[i]) for i in range(len(all_sample))]

@torch.no_grad()
def preprocess_video(
    config: DictConfig,
    output_dir="./",
    batch_size=8,
    frames=165,
    past_frames=4,
    resize_size=(512, 512),
    face_mask_scale=1.0,
    start_from=0,
    processing_stage="video_sample",
    num_workers=6,
):
    """Modified main processing function with multiprocessing support"""
    
    # ... existing initialization code ...
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    global text_encoder
    global text_encoder_2
    
    # Initialize models based on processing stage
    text_encoder = None
    text_encoder_2 = None
    vae = None
    
    if processing_stage == 'text_emb' and 1:
        from model_dit.models.hyvideo.text_encoder import TextEncoder
        from model_dit.models.hyvideo.constants import PROMPT_TEMPLATE, NEGATIVE_PROMPT, PRECISION_TO_TYPE

        # device = 'cpu'

        # Text encoder
        prompt_template_video='dit-llm-encode-video'
        prompt_template='dit-llm-encode'
        text_len = 256
        text_len_2 = 77
        
        crop_start = PROMPT_TEMPLATE[prompt_template_video].get("crop_start", 0)
        max_length = text_len + crop_start

        # prompt_template
        prompt_template = PROMPT_TEMPLATE[prompt_template]

        # prompt_template_video
        prompt_template_video = PROMPT_TEMPLATE[prompt_template_video]

        # import pdb; pdb.set_trace()

        # Initialize text encoders
        text_encoder = TextEncoder(
            text_encoder_type='llm',
            max_length=max_length,
            text_encoder_precision='fp16',
            text_encoder_path='/data/hongwei/pretrained_weights/hunyuan_text_encoder',
            tokenizer_type='llm',
            tokenizer_path='/data/hongwei/pretrained_weights/hunyuan_text_encoder',
            prompt_template=prompt_template,
            prompt_template_video=prompt_template_video,
            hidden_state_skip_layer=2,
            apply_final_norm=False,
            reproduce=False,
        ).to(device)
        
        text_encoder_2 = TextEncoder(
            text_encoder_type='clipL',
            max_length=text_len_2,
            text_encoder_precision='fp16',
            text_encoder_path='/data/hongwei/pretrained_weights/clip-vit-large-patch14-336',
            tokenizer_type='clipL',
            tokenizer_path='/data/hongwei/pretrained_weights/clip-vit-large-patch14-336',
            reproduce=False,
        ).to(device)
        text_encoder.eval()
        text_encoder_2.eval()
        
    elif processing_stage == 'vae':
        # Initialize VAE
        from model_dit.models.hyvideo.vae import load_vae
        vae, _, _, _ = load_vae(
            vae_path="/data/hongwei/pretrained_weights/hunyuan-video-t2v-720p/vae",
            vae_precision="fp16",
            device=device,
        )
        vae.eval()
        vae.enable_tiling()
    
    elif processing_stage == 'img_clip':
        from text_encoder_vlm import TextEncoder, PROMPT_TEMPLATE

        LLAVA_LLAMA_3_8B_PROMPT_TEMPLATE_LI_DIT_ENCODE_VIDEO = (
            "<|start_header_id|>system<|end_header_id|>\n\nDescribe the video by detailing the following aspects: "
            "1. The main content and theme of the video."
            "2. The color, shape, size, texture, quantity, text, and spatial relationships of the objects."
            "3. Actions, events, behaviors temporal relationships, physical movement changes of the objects."
            "4. Behavior, facial expressions, emotion, speaking style, eye gaze, head orientation, body orientation, body gesture, hand gesture changes of the main character." \
            "5. background environment, light, style and atmosphere."
            "6. camera angles, movements, and transitions used in the video:<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|>")
        prompt = LLAVA_LLAMA_3_8B_PROMPT_TEMPLATE_LI_DIT_ENCODE_VIDEO
        prompt = prompt.format('<image>') # need <image> as placeholder

        text_encoder = TextEncoder(
            text_encoder_type="vlm",
            max_length=512,
            text_encoder_path="xtuner/llava-llama-3-8b-v1_1-transformers",
            prompt_template=PROMPT_TEMPLATE["dit-llm-encode"]
        )
        text_encoder.to(device).eval()
        
    # Load dataset
    train_dataloader = np.load(config.data.dataset_file_path, allow_pickle=True)
    train_dataloader = train_dataloader["arr_0"]

    json_file = '/mnt/weka/jt_workspace/data/4M_prompt_rewrite_12.29_25615.json'
    with open(json_file, 'r') as file: text_desc_dict = json.load(file)

    json_file = '/mnt/weka/jt_workspace/data/4M_prompt_rewrite_12.30_36733.json'
    with open(json_file, 'r') as file: text_desc_dict2 = json.load(file)
    text_desc_dict.update(text_desc_dict2)
    
    json_file = '/mnt/weka/jt_workspace/data/4M_prompt_rewrite_12.31_34611.json'
    with open(json_file, 'r') as file: text_desc_dict2 = json.load(file)
    text_desc_dict.update(text_desc_dict2)
    
    json_file = '/mnt/weka/jt_workspace/data/4M_prompt_rewrite_01.01_33351.json'
    with open(json_file, 'r') as file: text_desc_dict2 = json.load(file)
    text_desc_dict.update(text_desc_dict2)
    
    


    # Create batches
    train_dataloader = train_dataloader.tolist()
    random.shuffle(train_dataloader)
    
    video_paths = []
    for i in range(0, len(train_dataloader), batch_size):
        video_paths.append(train_dataloader[i : i + batch_size])
    
    # Skip batches if start_from > 0
    video_paths = video_paths[start_from:]
    
    if processing_stage=='video_sample':
        ray.init(ignore_reinit_error=True, num_cpus=16) # this is the best for video sample
    else:
        ray.init(ignore_reinit_error=True) 
    # print(ray.cluster_resources())
    
    success = 0
    for batch_i in tqdm(range(0, len(video_paths))):
        new_batch = []
        save_batch = []
        batch = video_paths[batch_i]
        for i in range(len(batch)):
            if processing_stage=='video_sample':
                
                if config.data.dataset_file_path == '/app/scraped_data/hdvg_filter_1213_1080p/data_stat/filtered_data.npz':
                    video_path = os.path.join(batch[i][0], "videos", batch[i][1] + ".mp4")
                else:
                    # video_path = os.path.join(batch[i][0], "videos", batch[i][1] + ".mp4")
                    video_path = os.path.join(batch[i][0], "videos_resampled", batch[i][1] + "+resampled.mp4")

                    if not os.path.exists(video_path): # 4M dataset
                        video_path = os.path.join(batch[i][0], "videos_resampled", batch[i][1])
                
                # print(video_path)
                assert os.path.exists(video_path) == True

                filename = video_path.replace('/', '-').replace('mp4', 'npz')[1:]
                res_file = f'{output_dir}/{filename}'
                
                # import pdb;pdb.set_trace()

                if os.path.exists(res_file): 
                    print(f'{res_file} exists!!!')
                    continue

                new_batch.append({'path':video_path, 'start_idx':int(batch[i][2])})
                save_batch.append(res_file)
            
            if processing_stage=='img_clip':
                res_file = batch[i][0].replace('_clean_caption/', '_clean_caption_img_emb/')
                if os.path.exists(res_file): continue

                video_path = batch[i][1]
                # if video_path not in text_desc_dict: continue

                new_batch.append(batch[i][0])
                save_batch.append(res_file)
            
            if processing_stage=='text_emb':
                res_file = batch[i][0].replace('_clean_caption/', '_clean_caption_text_emb/')
                if os.path.exists(res_file): 
                    success += 1
                    continue
                
                video_path = batch[i][1]
                if video_path not in text_desc_dict: continue
                text_path = text_desc_dict[video_path]
              
                text_prompt = Path(text_path).read_text(encoding='utf-8')
                new_batch.append(text_prompt)
                save_batch.append(res_file)
            
            if processing_stage=='vae':
                res_file = batch[i][0].replace('_clean_caption/', '_clean_caption_vae/')
                if os.path.exists(res_file): continue

                video_path = batch[i][1]
                # if video_path not in text_desc_dict: continue

                new_batch.append(batch[i][0])
                save_batch.append(res_file)
                

        if len(new_batch) == 0: 
            print(f'{batch_i} is empty')
            continue
        
        if processing_stage=='video_sample':
            future_results = [save_videos_clip.remote(video_path, output_dir, frames, past_frames, resize_size, face_mask_scale) for video_path in new_batch]
            success += np.sum(ray.get(future_results))

        if processing_stage=='img_clip':
            # future_results = [save_img_emb_from_mllm.remote(new_batch[i], save_batch[i], text_encoder, prompt) for i in range(len(new_batch))]
            # save_img_emb_from_mllm(new_batch[0], save_batch[0], text_encoder, prompt)
            save_img_emb_from_mllm_batch(new_batch, save_batch, text_encoder, prompt)

        if processing_stage=='text_emb':
            # import pdb;pdb.set_trace()
            # future_results = [save_text_emb_from_mllm.remote(new_batch[0], save_batch[0], text_encoder, text_encoder_2, device) for i in range(len(new_batch))]
            save_text_emb_from_mllm_batch(new_batch, save_batch, text_encoder, text_encoder_2, device)
            success += len(new_batch)

        if processing_stage=='vae':
            save_vae_batch(new_batch, save_batch, vae, device)

        # Wait for all futures to complete
        # futures = [process_task.remote(i) for i in range(len(new_batch))]
        # print(ray.get(future_results))
        # success += np.sum(ray.get(future_results))

    print(f'Sucess: {success}')
    ray.shutdown()

    # Clean up
    if text_encoder is not None:
        del text_encoder
    if text_encoder_2 is not None:
        del text_encoder_2
    if vae is not None:
        del vae
    torch.cuda.empty_cache()

def run(
    config="./configs/config.yaml",
    # output_dir="./",
    dataset_file_path=None,
    num_nodes=1,
    frames=165,
    past_frames=4,
    resize_size=(512, 512),
    batch_size=8,
    face_mask_scale=1.0,
    start_from=0,
    processing_stage="video_sample",
    num_workers=12,
):
    """
    Entry point for running the main function.

    Args:
        config (str): Path to configuration file.
        output_dir (str): Directory to save the output files.
        num_nodes (int): Number of nodes for distributed training.
    """

    assert processing_stage in ['video_sample', 'vae', 'text_emb', 'img_clip'], f"Invalid processing_stage: {processing_stage}. Valid options are 'video_sample', 'vae', 'text_emb'."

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
    
    if 'split' in config.data.dataset_file_path:
        # import pdb; pdb.set_trace()
        output_dir = os.path.dirname(config.data.dataset_file_path).replace('_tmp', f'/video_clip_{frames}')
    else:
        output_dir = os.path.dirname(config.data.dataset_file_path) + f"/{os.path.basename(config.data.dataset_file_path).replace('.npz', '')}/video_clip_{frames}"
    os.makedirs(output_dir, exist_ok=True) 
    print(f'Saved to {output_dir}')

    preprocess_video(
        config,
        output_dir=output_dir,
        frames=frames,
        past_frames=past_frames,
        resize_size=resize_size,
        batch_size=batch_size,
        face_mask_scale=face_mask_scale,
        start_from=start_from,
        processing_stage=processing_stage,
        num_workers=num_workers,
    )


if __name__ == "__main__":
    fire.Fire(run)
