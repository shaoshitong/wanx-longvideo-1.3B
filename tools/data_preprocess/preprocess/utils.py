import os
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from pathlib import Path
import ray
import cv2
import numpy as np
import torch
import decord
from decord import VideoReader
from PIL import Image
import sys
import random
from filelock import FileLock

base_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../'))
sys.path.insert(0, base_root)
from datasets.emo_image import get_mask, get_move_area
from .wav2vec_wrapper import feature2chunks

def resize_frame(frame, target_size):
    """Resize frame to target size."""
    resized_frame = cv2.resize(frame, target_size, interpolation=cv2.INTER_CUBIC)
    return resized_frame

def find_continuous_video_segments(available_flags, frame_num):
    diff_flags = np.diff(available_flags.astype(int))

    start_indices = np.where(diff_flags == 1)[0] + 1  
    end_indices = np.where(diff_flags == -1)[0] 

    if available_flags[0]:  
        start_indices = np.insert(start_indices, 0, 0)
    if available_flags[-1]: 
        end_indices = np.append(end_indices, len(available_flags) - 1)

    # pick segment length >= frame_num
    segments = []
    for start, end in zip(start_indices, end_indices):
        if end - start + 1 >= frame_num:
            segments.append(list(range(start, end+1)))

    return segments

def get_tgt_bounding_box(bounding_box, target_frame_index):
    batch_bbox = bounding_box[target_frame_index]
    
    if (np.array(batch_bbox)).min() < 0: 
        return None
    
    return batch_bbox


def filter_single_video(
    video_path: str,
    fixed_num_frames: int,
    past_n_frames: int,
    resize_size: tuple,
    face_mask_scale: float = 1.0,
    add_wav2vec: bool = True,
):
    """
    Process a single video to extract and resize frames.

    Args:
        video_path (str): Path to the video file.
        fixed_num_frames (int): Number of future frames to sample.
        past_n_frames (int): Number of past frames to sample.
        resize_size (tuple): Desired frame size as (width, height).

    Returns:
        dict or None: Dictionary containing tensors of frames or None if skipped.
    """
    # Load meta infos first
    base_dir, filename = video_path.rsplit("/", 1)
    
    if "videos_resampled" in base_dir:
        if "+" in filename:
            scene_identifier = filename.split("+")[0]
        else:
            scene_identifier = filename.split(".")[0]
        metadata_dir = base_dir.replace("/videos_resampled", "/metadata")
    else:
        scene_identifier = filename.split(".")[0]
        metadata_dir = base_dir.replace("/videos", "/metadata")

    metadata_path = f"{metadata_dir}/{scene_identifier}"
    metadata_file = Path(metadata_path) / "metadata.npz"
    if not os.path.exists(metadata_file): 
        print('metadata file is not found')
        return None
    
    try:
        video_metadata = dict(np.load(metadata_file, allow_pickle=True))["arr_0"].item()
    except:
        print('fail to read metadata file')
        return None
    
    # '''
    if "text_bounding_boxes" in video_metadata:
        if len(video_metadata["text_bounding_boxes"]) > 0:
            # print(len(video_metadata["text_bounding_boxes"]))
            # print('this video has caption')
            return None
    else:
        # drop the video without text_bounding_boxes for high-quality dataset
        # print('this video has no text_bounding_boxes')
        # return None
        pass
    # '''

    bounding_box_dict = video_metadata["frame_data"]["bounding_box"]
    bounding_box = bounding_box_dict[0]
    if isinstance(bounding_box, list):
        bounding_box = np.array(bounding_box)

    avaliable_flag = (bounding_box > 0).all(-1)
    if len(avaliable_flag) < fixed_num_frames + past_n_frames: 
        # print('this video has insufficient avaliable frames') 
        return None
    else:
        segments_list = find_continuous_video_segments(avaliable_flag, fixed_num_frames + past_n_frames)
        if len(segments_list) == 0: 
            # print('this video has insufficient avaliable frames')
            return None
        else:
            avaliable_idx = segments_list[np.random.randint(0, len(segments_list))]
    
    # '''
    # # Randomly select starting index
    # start_idx = random.randint(avaliable_idx[0], avaliable_idx[-1] - fixed_num_frames - past_n_frames + 1)
    start_idx = avaliable_idx[0]
    indices_past = list(range(start_idx, start_idx + past_n_frames))
    indices_future = list(range(start_idx + past_n_frames, start_idx + past_n_frames + fixed_num_frames))

    # Randomly select a reference frame from anywhere in the video
    ref_idx_list = [idx for idx in avaliable_idx if idx not in indices_past + indices_future]
    if len(ref_idx_list) == 0:
        ref_idx = random.choice(avaliable_idx)
    else:
        ref_idx = random.choice(ref_idx_list)

    # get the bounding box: if fail, not perform other operations
    bounding_box = get_tgt_bounding_box(bounding_box, indices_future+[ref_idx])
    if bounding_box is None: 
        print('get invalid bounding boxes')
        return None
    # '''
    # import pdb; pdb.set_trace()
    if "videos_resampled" in base_dir:
        base_dir = video_path.split('/videos_resampled/')[0]
        base_name = video_path.split('/videos_resampled/')[-1].split('+')[0]
    else:
        base_dir = video_path.split('/videos/')[0]
        base_name = video_path.split('/videos/')[-1].split('.')[0]
    # print(len(segments_list))
    return [base_dir, base_name, segments_list[0][0], segments_list[0][-1]]
    
# @ray.remote(resources={"num_cpus": 1})
@ray.remote
def process_single_video(
    video_info: str,
    fixed_num_frames: int,
    past_n_frames: int,
    resize_size: tuple,
    face_mask_scale: float = 1.0,
    add_wav2vec: bool = True,
):
    """
    Process a single video to extract and resize frames.

    Args:
        video_path (str): Path to the video file.
        fixed_num_frames (int): Number of future frames to sample.
        past_n_frames (int): Number of past frames to sample.
        resize_size (tuple): Desired frame size as (width, height).

    Returns:
        dict or None: Dictionary containing tensors of frames or None if skipped.
    """
    video_path = video_info['path']
    start_idx = video_info['start_idx']
    
    # Load meta infos first
    base_dir, filename = video_path.rsplit("/", 1)
    
    if "videos_resampled" in base_dir:
        if "+" in filename:
            scene_identifier = filename.split("+")[0]
        else:
            scene_identifier = filename.split(".")[0]
        metadata_dir = base_dir.replace("/videos_resampled", "/metadata")
    else:
        scene_identifier = filename.split(".")[0]
        metadata_dir = base_dir.replace("/videos", "/metadata")

    metadata_path = f"{metadata_dir}/{scene_identifier}"
    metadata_file = Path(metadata_path) / "metadata.npz"
    if not os.path.exists(metadata_file): 
        print('metadata file is not found')
        return None

    video_metadata = dict(np.load(metadata_file, allow_pickle=True))["arr_0"].item()
    
    if "text_bounding_boxes" in video_metadata:
        if len(video_metadata["text_bounding_boxes"]) > 0:
            print('this video has caption')
            return None
    else:
        # drop the video without text_bounding_boxes for high-quality dataset
        print('this video has no text_bounding_boxes')
        # return None
        pass

    bounding_box_dict = video_metadata["frame_data"]["bounding_box"]
    bounding_box = bounding_box_dict[0]
    if isinstance(bounding_box, list):
        bounding_box = np.array(bounding_box)
    
    '''
    avaliable_flag = (bounding_box > 0).all(-1)
    if len(avaliable_flag) < fixed_num_frames + past_n_frames: 
        print('this video has insufficient avaliable frames') 
        return None
    else:
        segments_list = find_continuous_video_segments(avaliable_flag, fixed_num_frames + past_n_frames)
        if len(segments_list) == 0: 
            print('this video has insufficient avaliable frames')
            return None
        else:
            avaliable_idx = segments_list[np.random.randint(0, len(segments_list))]
    '''

    # # Randomly select starting index
    # start_idx = random.randint(avaliable_idx[0], avaliable_idx[-1] - fixed_num_frames - past_n_frames + 1)
    # start_idx = avaliable_idx[0]
    indices_past = list(range(start_idx, start_idx + past_n_frames))
    indices_future = list(range(start_idx + past_n_frames, start_idx + past_n_frames + fixed_num_frames))

    # Randomly select a reference frame from anywhere in the video
    # ref_idx_list = [idx for idx in avaliable_idx if idx not in indices_past + indices_future]
    # if len(ref_idx_list) == 0:
    #     ref_idx = random.choice(avaliable_idx)
    # else:
    #     ref_idx = random.choice(ref_idx_list)

    ref_idx = random.choice(indices_past + indices_future)

    # get the bounding box: if fail, not perform other operations
    bounding_box = get_tgt_bounding_box(bounding_box, indices_future+[ref_idx])
    if bounding_box is None: 
        print('get invalid bounding boxes')
        return None

    # vr = VideoReader(video_path, ctx=decord.gpu(0))
    vr = VideoReader(video_path)

    total_frames = len(vr)
    # get the fps
    fps = vr.get_avg_fps()
    # print(f'fps: {fps}')
    if total_frames <= fixed_num_frames + past_n_frames:
        # print('Skip videos with insufficient frames')
        return None  # Skip videos with insufficient frames

    # check the ratio of the video should be the same as the resize_size
    frame = vr.get_batch([1]).asnumpy()  # Read the first frame
    height, width = frame.shape[1:3]
    if abs(float(height) / float(width) - float(resize_size[1]) / float(resize_size[0])) > 0.01:
        # print("diff: ", abs(float(height) / float(width) - float(resize_size[1]) / float(resize_size[0])))
        return None


    # Retrieve frames
    frames_past = vr.get_batch(indices_past).asnumpy()
    frames_future = vr.get_batch(indices_future).asnumpy()
    single_frame = frames_future[0:1]
    # ref_frame = vr[ref_idx].asnumpy()[np.newaxis, ...]  # Add batch dimension

    assert frames_future.shape[0] == fixed_num_frames


    # Apply resize
    frames_past_resized = np.array([resize_frame(frame, resize_size) for frame in frames_past])
    frames_future_resized = np.array([resize_frame(frame, resize_size) for frame in frames_future])
    # ref_frame_resized = resize_frame(ref_frame[0], resize_size)[np.newaxis, ...]

    # Convert to tensors and permute dimensions
    # frames_past_resized = torch.tensor(frames_past_resized).permute(0, 3, 1, 2)
    # frames_future_resized = torch.tensor(frames_future_resized).permute(0, 3, 1, 2)
    # ref_frame_resized = torch.tensor(ref_frame_resized).permute(0, 3, 1, 2)

    frames_past_resized = np.transpose(frames_past_resized, (0,3,1,2))
    frames_future_resized = np.transpose(frames_future_resized, (0,3,1,2))
    # print(frames_past_resized.shape, frames_future_resized.shape)

    # get the wav2vec feature
    if add_wav2vec:
        if "videos_resampled" in base_dir:
            if "+" in filename:
                wav_fea_path = video_path.replace("resampled.mp4", "audio_feature.npz")
            else:
                wav_fea_path = video_path.replace(".mp4", "+audio_feature.npz")
        else:
            wav_fea_path = video_path.replace(".mp4", "+audio_feature.npz")

        wav_fea_nonchunked = torch.from_numpy(np.load(wav_fea_path, allow_pickle=True)["arr_0"])
        wav_fea = feature2chunks(wav_fea_nonchunked, fps, audio_feat_length=[2, 2])
        if abs(wav_fea.shape[0] - total_frames) / total_frames > 0.05:
            print("WARNING: wav2vec feature is not the same as the video frames")
            wav_feature = wav_fea[indices_future[-1]-fixed_num_frames:indices_future[-1]].numpy()
            sign = 1
            return None
        else:
            wav_feature = wav_fea[indices_future[-1]-fixed_num_frames:indices_future[-1]].numpy()
            sign = 0
    else:
        wav_feature = None
        sign = 0

    # get face mask image from bounding  box
    ref_img_bbox = bounding_box[-1]
    bounding_box = bounding_box[:-1]
    union_bbox_cond = get_move_area(bounding_box, width, height)
    union_mask_img = get_mask(union_bbox_cond, height, width, scale=face_mask_scale)
    union_mask_img = union_mask_img.resize((resize_size[0], resize_size[1]), Image.BICUBIC)
    union_mask_img = np.array(union_mask_img) / 255

    ref_mask_img = get_mask(ref_img_bbox.tolist(), height, width, scale=face_mask_scale)
    ref_face_mask_img = ref_mask_img.resize((resize_size[0], resize_size[1]), Image.BICUBIC)
    ref_face_mask_img = np.array(ref_face_mask_img) / 255
    
    # text_prompt = video_metadata["text"]
    text_prompt = 'NULL'
    ref_frame_resized=None

    assert frames_future_resized.shape[0] == fixed_num_frames
    # import pdb; pdb.set_trace()
    return {
        "pixel_values_vid": frames_future_resized,  # Future frames
        "pixel_values_motion": frames_past_resized,  # Past frames
        "pixel_values_ref_img": ref_frame_resized,  # Reference frame
        "union_face_mask_img": union_mask_img,  
        "ref_face_mask_img": ref_face_mask_img,
        "ref_image_index": ref_idx,
        "start_index": start_idx,
        "video_path": video_path,
        "target_wav_fea": wav_feature,
        "bounding_box": bounding_box,
        "union_bounding_box": union_bbox_cond,
        "ref_bounding_box": ref_img_bbox,
        "is_dirty": sign,
        "text_prompt": text_prompt
    }


def get_videos(
    video_paths: list,
    fixed_num_frames=165,
    past_n_frames=4,
    resize_size=(512, 512),
    face_mask_scale=1.0,
):
    """
    Process multiple videos in parallel to extract frames.

    Args:
        video_paths (list): List of video file paths.
        fixed_num_frames (int): Number of future frames to sample.
        past_n_frames (int): Number of past frames to sample.
        resize_size (tuple): Desired frame size as (width, height).

    Returns:
        dict or None: Dictionary containing batches of tensors or None if empty.
    """
    batch_pixel_values_vid = []
    batch_pixel_values_ref_img = []
    batch_pixel_values_motion = []
    batch_union_face_mask = []
    batch_ref_face_mask = []
    batch_ref_image_indices = []
    batch_start_indices = []
    batch_video_paths = []
    batch_wav_feature = []
    batch_is_dirty = []
    batch_text_prompt = []
    batch_union_bbox = []
    batch_ref_bbox = []
    
    fail = 0
    # Use ThreadPoolExecutor to process videos in parallel
    with ThreadPoolExecutor(max_workers=64) as executor:
        futures = {
            executor.submit(process_single_video, vp, fixed_num_frames, past_n_frames, resize_size, face_mask_scale): vp
            for vp in video_paths
        }

        for future in as_completed(futures):
            result = future.result()
            if result is not None:
                batch_pixel_values_vid.append(result["pixel_values_vid"])
                batch_pixel_values_motion.append(result["pixel_values_motion"])
                batch_pixel_values_ref_img.append(result["pixel_values_ref_img"])
                batch_union_face_mask.append(result["union_face_mask_img"])
                batch_ref_face_mask.append(result["ref_face_mask_img"])
                batch_ref_image_indices.append(result["ref_image_index"])
                batch_start_indices.append(result["start_index"])
                batch_video_paths.append(result["video_path"])
                batch_wav_feature.append(result["target_wav_fea"])
                batch_is_dirty.append(result["is_dirty"])
                batch_text_prompt.append(result["text_prompt"])
                batch_union_bbox.append(result["union_bounding_box"])
                batch_ref_bbox.append(result["ref_bounding_box"])
            else:
                fail += 1
                pass  # Handle skipped videos
    
    print('Failure ratio:', fail / len(video_paths))

    if batch_pixel_values_vid:
        batch_pixel_values_vid = torch.stack(batch_pixel_values_vid, dim=0)
        batch_pixel_values_motion = torch.stack(batch_pixel_values_motion, dim=0)
        batch_pixel_values_ref_img = torch.stack(batch_pixel_values_ref_img, dim=0)
        
        batch_union_face_mask = np.array(batch_union_face_mask)
        batch_ref_face_mask = np.array(batch_ref_face_mask)

        batch_ref_image_indices = np.array(batch_ref_image_indices)
        batch_start_indices = np.array(batch_start_indices)
        batch_video_paths = np.array(batch_video_paths)
        batch_wav_feature = np.array(batch_wav_feature)
        batch_is_dirty = np.array(batch_is_dirty)
        batch_union_bbox = np.array(batch_union_bbox)
        batch_ref_bbox = np.array(batch_ref_bbox)
    else:
        return None

    return {
        "pixel_values_vid": batch_pixel_values_vid,
        "pixel_values_ref_img": batch_pixel_values_ref_img,
        "pixel_values_past": batch_pixel_values_motion,
        "union_face_mask": batch_union_face_mask,
        "ref_face_mask": batch_ref_face_mask,
        "ref_image_indices": batch_ref_image_indices,
        "start_indices": batch_start_indices,
        "video_paths": batch_video_paths,
        "target_wav_fea": batch_wav_feature,
        "is_dirty": batch_is_dirty,
        "text_prompt": batch_text_prompt,
        "union_bbox": batch_union_bbox,
        "ref_bbox": batch_ref_bbox
    }


def get_videos_clip(
    output_dir: str,
    video_paths: list,
    fixed_num_frames=165,
    past_n_frames=4,
    resize_size=(512, 512),
    face_mask_scale=1.0,
):
    """
    Process multiple videos in parallel to extract frames.

    Args:
        video_paths (list): List of video file paths.
        fixed_num_frames (int): Number of future frames to sample.
        past_n_frames (int): Number of past frames to sample.
        resize_size (tuple): Desired frame size as (width, height).

    Returns:
        dict or None: Dictionary containing batches of tensors or None if empty.
    """

    # Use ThreadPoolExecutor to process videos in parallel
    with ThreadPoolExecutor(max_workers=32) as executor:
        futures = {
            executor.submit(process_single_video, vp, fixed_num_frames, past_n_frames, resize_size, face_mask_scale): vp
            for vp in video_paths
        }
        for future in as_completed(futures):
            result = future.result()
            if result is not None:
                video_path = result['video_path']    
                filename = video_path.replace('/', '-').replace('mp4', 'npz')[1:]
                save_file = f'{output_dir}/{filename}'
                if os.path.exists(save_file): continue

                pixel_values_ref_img = result["pixel_values_ref_img"].to(torch.float16) / 255.0
                pixel_values_motion = result["pixel_values_motion"].to(torch.float16) / 255.0
                pixel_values_vid = result["pixel_values_vid"].to(torch.float16) / 255.0

                pixel_values_ref_img = pixel_values_ref_img.cpu().numpy()
                pixel_values_motion = pixel_values_motion.cpu().numpy()
                pixel_values_vid = pixel_values_vid.cpu().numpy()

                sample = dict(
                    past_image_pixel=pixel_values_motion,
                    vid_image_pixel=pixel_values_vid,
                    # ref_image_pixel=pixel_values_ref_img,
                    union_face_mask=result["union_face_mask_img"],
                    ref_face_mask=result["ref_face_mask_img"],
                    ref_indices=result["ref_image_index"],
                    start_indices=result["start_index"],
                    video_path=result["video_path"],
                    target_wav_fea=result["target_wav_fea"],
                    union_bbox=result["union_bounding_box"],
                    ref_bbox=result["ref_bounding_box"],
                )

                # only for debug
                # for k, v in sample.items():
                #     if k not in ['ref_indices', 'start_indices', 'video_path', 'union_bbox', 'ref_bbox']:
                #         print(k, v.shape, v.min(), v.max())
                #     else:
                #         print(k, v)
                # import pdb; pdb.set_trace()

                lock = FileLock(f"{save_file}.lock")
                with lock:
                    np.savez_compressed(save_file, **sample)
                # print(f'Save to {save_file}')
            else:
                pass  # Handle skipped videos

# @ray.remote(resources={"num_cpus": 1})
@ray.remote
def save_videos_clip(
    video_paths,
    output_dir: str,
    fixed_num_frames=165,
    past_n_frames=4,
    resize_size=(512, 512),
    face_mask_scale=1.0,
):
    """
    Process multiple videos in parallel to extract frames.

    Args:
        video_paths (list): List of video file paths.
        fixed_num_frames (int): Number of future frames to sample.
        past_n_frames (int): Number of past frames to sample.
        resize_size (tuple): Desired frame size as (width, height).

    Returns:
        dict or None: Dictionary containing batches of tensors or None if empty.
    """

    result = ray.get(process_single_video.remote(video_paths, fixed_num_frames, past_n_frames, resize_size, face_mask_scale))
    # result = process_single_video(video_paths, fixed_num_frames, past_n_frames, resize_size, face_mask_scale)
    if result is not None:
        video_path = result['video_path']   

        video_path_subfolder = video_path[:video_path.find('videos_resampled/')].replace('/mnt/weka/', '').replace('/', '-')
        # filename = video_path[video_path.find('videos_resampled/'):].replace('/', '-').replace('mp4', 'npz')[1:] ## old version for /mnt/weka/data_zip_4121273_batch_2/4M_2827769.npz
        filename = video_path[video_path.find('videos_resampled/'):].replace('/', '-').replace('mp4', 'npz')

        save_file = f'{output_dir}/{video_path_subfolder}/{filename}'
        print('save to', save_file)
        os.makedirs(os.path.dirname(save_file), exist_ok=True)
        if os.path.exists(save_file): 
            return False
        
        # pixel_values_ref_img = result["pixel_values_ref_img"] / 255.0
        # pixel_values_motion = result["pixel_values_motion"] / 255.0
        # pixel_values_vid = result["pixel_values_vid"] / 255.0

        # pixel_values_ref_img = result["pixel_values_ref_img"].to(torch.float16) / 255.0
        # pixel_values_motion = result["pixel_values_motion"].to(torch.float16) / 255.0
        # pixel_values_vid = result["pixel_values_vid"].to(torch.float16) / 255.0

        # pixel_values_ref_img = pixel_values_ref_img.cpu().numpy()
        # pixel_values_motion = pixel_values_motion.cpu().numpy()
        # pixel_values_vid = pixel_values_vid.cpu().numpy()

        pixel_values_motion = result["pixel_values_motion"].astype('uint8')
        pixel_values_vid = result["pixel_values_vid"].astype('uint8')

        union_face_mask_img = (result["union_face_mask_img"]).astype('uint8')
        ref_face_mask_img = (result["ref_face_mask_img"]).astype('uint8')

        sample = dict(
            past_image_pixel=pixel_values_motion,
            vid_image_pixel=pixel_values_vid,
            # ref_image_pixel=pixel_values_ref_img,
            union_face_mask=union_face_mask_img,
            ref_face_mask=ref_face_mask_img,
            ref_indices=result["ref_image_index"],
            start_indices=result["start_index"],
            video_path=result["video_path"],
            target_wav_fea=result["target_wav_fea"],
            union_bbox=result["union_bounding_box"],
            ref_bbox=result["ref_bounding_box"],
        )

        # only for debug
        # for k, v in sample.items():
        #     if k not in ['ref_indices', 'start_indices', 'video_path', 'union_bbox', 'ref_bbox']:
        #         print(k, v.shape, v.min(), v.max())
        #     else:
        #         print(k, v)
        # import pdb; pdb.set_trace()

        lock = FileLock(f"{save_file}.lock")
        with lock:
            np.savez_compressed(save_file, **sample)
        # print(f'Save to {save_file}')

        # np.savez_compressed(save_file, **sample)
        return True

    else: 
        return False

def filter_videos(
    video_paths: list,
    fixed_num_frames=165,
    past_n_frames=4,
    resize_size=(512, 512),
    face_mask_scale=1.0,
):
    """
    Process multiple videos in parallel to extract frames.

    Args:
        video_paths (list): List of video file paths.
        fixed_num_frames (int): Number of future frames to sample.
        past_n_frames (int): Number of past frames to sample.
        resize_size (tuple): Desired frame size as (width, height).

    Returns:
        dict or None: Dictionary containing batches of tensors or None if empty.
    """
    
    batch_path = []

    fail = 0
    # Use ThreadPoolExecutor to process videos in parallel
    with ThreadPoolExecutor(max_workers=64) as executor:
        futures = {
            executor.submit(filter_single_video, vp, fixed_num_frames, past_n_frames, resize_size, face_mask_scale): vp
            for vp in video_paths
        }

        for future in as_completed(futures):
            result = future.result()
            if result is not None:
                batch_path.append(result)
            else:
                pass  # Handle skipped videos
    
    if len(batch_path) > 0:
        return batch_path
    else:
        return []

    

def find_available_file_path(output_dir, base_filename):
    """
    Finds an available file path by incrementing the index if a file already exists.

    Args:
        output_dir (str): Directory to save the file.
        base_filename (str): Base filename without extension.

    Returns:
        str: Available file path with incremented index if necessary.
    """
    index = 0
    while True:
        file_path = os.path.join(output_dir, f"{base_filename}_{index}.npz")
        if not os.path.exists(file_path):
            return file_path
        index += 1


def resize_image_to_height(image, target_height):
    """Resize image to target height with cubic interpolation."""
    h, w, _ = image.shape
    aspect_ratio = w / h
    target_width = int(target_height * aspect_ratio)
    return cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_CUBIC)
