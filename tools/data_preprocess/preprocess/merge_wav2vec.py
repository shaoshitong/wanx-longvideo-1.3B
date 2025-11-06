import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

base_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../'))
sys.path.insert(0, base_root)
from model_dit.models.hyvideo.vae import load_vae

from .wav2vec_wrapper import feature2chunks


def process_key(key, data):
    """
    Function to process a single key from the .npz file.

    Args:
        key (str): The key in the .npz file.
        data (np.lib.npyio.NpzFile): The loaded .npz file object.

    Returns:
        tuple: The key and the corresponding PyTorch tensor.
    """
    return key, torch.tensor(data[key])


def load_npz_as_tensor_dict_multithreaded(npz_file, max_workers=4):
    """
    Load a large .npz file and convert it to a dictionary of PyTorch tensors using multithreading.

    Args:
        npz_file (str): Path to the .npz file.
        max_workers (int): Number of threads to use for parallel processing.

    Returns:
        dict: A dictionary where keys are the same as in the .npz file, and values are PyTorch tensors.
    """
    tensor_dict = {}
    with np.load(npz_file) as data:  # Load .npz file in a context manager
        keys = list(data.keys())

        # Use ThreadPoolExecutor to process keys in parallel
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = executor.map(lambda key: process_key(key, data), keys)

        # Collect results into a dictionary
        for key, tensor in results:
            tensor_dict[key] = tensor

    return tensor_dict


class NpzStreamLoader:
    """A class for loading .npz files in a streaming manner."""

    def __init__(self, path):
        """
        Initialize the loader with a path to an .npz file.

        Args:
            path (str): Path to the .npz file.
        """
        self.path = path

    def load_arrays(self):
        """
        Load arrays from the .npz file one at a time.

        Yields:
            tuple: A tuple of (key, value) where key is the array name
                  and value is the corresponding NumPy array.
        """
        try:
            with np.load(self.path) as npz_file:
                for key in npz_file.files:
                    yield key, npz_file[key]
        except Exception as e:
            print(f"Error loading .npz file: {e}")


def process_single_npz(npz_file, video_dir_merged, n_sample_frames, is_first=False):
    """Process a single npz file and save the merged result"""
    if is_first:
        start_time = time.time()
        last_report_time = start_time

    loader = NpzStreamLoader(npz_file)
    output_file = os.path.join(video_dir_merged, os.path.basename(npz_file))

    # Convert generator to dictionary
    data_dict = {}
    for key, value in loader.load_arrays():
        data_dict[key] = value

    nums = data_dict["ref_image_latents"].shape[0]
    wav_features = []

    # Lists to store valid samples
    valid_ref_image_latents = []
    valid_motion_latents = []
    valid_vid_latents = []
    valid_ref_image_pixels = []
    valid_ref_image_indices = []
    valid_start_indices = []
    valid_video_paths = []

    for j in range(nums):
        video_path = data_dict["video_paths"][j]
        start_index = data_dict["start_indices"][j]

        # Use CUDA backend for video capture
        cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()

        wav_fea_path = video_path.replace("resampled.mp4", "audio_feature.npz")
        wav_fea_nonchunked = torch.from_numpy(np.load(wav_fea_path)["arr_0"])
        wav_fea = feature2chunks(wav_fea_nonchunked, fps, audio_feat_length=[2, 2])
        wav_feature = wav_fea[start_index : start_index + n_sample_frames]

        # Skip if wav_feature is empty
        if start_index + n_sample_frames > wav_fea.shape[0]:
            print(f"WARNING: Skipping batch {j} due to empty wav_feature")
            continue

        # check the shape of wav_feature
        if wav_feature.shape[0] > n_sample_frames:
            wav_feature = wav_feature[:n_sample_frames]
        else:
            # repeat the last frame
            last_frame = wav_feature[-1].unsqueeze(0)  # Add a dimension to match wav_feature
            repeat_frames = last_frame.repeat(n_sample_frames - wav_feature.shape[0], 1, 1)
            wav_feature = torch.cat([wav_feature, repeat_frames], dim=0)

        # Store valid sample data
        wav_features.append(wav_feature)
        valid_ref_image_latents.append(data_dict["ref_image_latents"][j])
        valid_motion_latents.append(data_dict["motion_latents"][j])
        valid_vid_latents.append(data_dict["vid_latents"][j])
        valid_ref_image_pixels.append(data_dict["ref_image_pixels"][j])
        valid_ref_image_indices.append(data_dict["ref_image_indices"][j])
        valid_start_indices.append(data_dict["start_indices"][j])
        valid_video_paths.append(data_dict["video_paths"][j])

        if is_first and j > 0 and j % 5 == 0:
            current_time = time.time()
            elapsed = current_time - last_report_time
            total_elapsed = current_time - start_time
            print(f"Time for last 5 videos (after video {j}): {elapsed:.2f} seconds")
            print(f"Total time so far: {total_elapsed:.2f} seconds")
            last_report_time = current_time

    # Create new data dictionary with only valid samples
    valid_data_dict = {
        "ref_image_latents": np.stack(valid_ref_image_latents),
        "motion_latents": np.stack(valid_motion_latents),
        "vid_latents": np.stack(valid_vid_latents),
        "ref_image_pixels": np.stack(valid_ref_image_pixels),
        "ref_image_indices": np.stack(valid_ref_image_indices),
        "start_indices": np.stack(valid_start_indices),
        "video_paths": np.array(valid_video_paths),
        "target_wav_fea": wav_features,
    }

    # save the dict with valid samples
    np.savez(output_file, **valid_data_dict)

    if is_first:
        end_time = time.time()
        print(f"\nFinal time usage report for first process:")
        print(f"Total time: {end_time - start_time:.2f} seconds")
        print(f"Average time per video: {(end_time - start_time) / nums:.2f} seconds")


@torch.no_grad()
def vae_encode(npz_file, video_dir_merged, n_sample_frames, is_first=False):
    """
    Encodes data in an npz file using a VAE and saves the encoded output to a new npz file.

    Args:
        npz_file (str): Path to the input npz file.
        video_dir_merged (str): Directory to save the encoded output.
        n_sample_frames (int): Number of frames to sample.
        is_first (bool): Whether this is the first file to process.
    """
    output_file = os.path.join(video_dir_merged, os.path.basename(npz_file))
    # check if the output file exists
    if os.path.exists(output_file):
        print(f"Skipping {npz_file} because {output_file} already exists")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load VAE model
    vae, _, _, _ = load_vae(
        vae_path="/mnt/weka/hw_workspace/qy_workspace/video-dit/pretrained_weights/hunyuan-video-t2v-720p/vae",
        vae_precision="fp16",
        device=device,
    )
    vae.eval()
    vae.enable_tiling()

    # Create Dataset and DataLoader
    dataset = np.load(npz_file)

    # Initialize storage for outputs
    all_ref_image_latents = []
    all_motion_latents = []
    all_vid_latents = []
    batch_size = 4
    batch = {
        "ref_image_latents": [],
        "motion_latents": [],
        "vid_latents": [],
    }

    # make the dataset to be a dict
    try:
        dataset = {key: dataset[key] for key in dataset.keys()}
    except Exception as e:
        print(f"Error loading {npz_file}: {e}")
        return

    for idx in tqdm(range(dataset["ref_image_latents"].shape[0]), desc="Encoding batches"):
        # accumulate the batch
        if (idx + 1) % batch_size == 0:
            # Convert batch dictionary to numpy arrays and process each key
            ref_image_latent = torch.tensor(batch["ref_image_latents"], device=device, dtype=torch.float16)
            ref_image_latent = vae.encode(ref_image_latent).latent_dist.sample().cpu().numpy()
            all_ref_image_latents.append(ref_image_latent)

            vid_latent = torch.tensor(batch["vid_latents"], device=device, dtype=torch.float16)
            vid_latent = vae.encode(vid_latent).latent_dist.sample().cpu().numpy()
            all_vid_latents.append(vid_latent)

            motion_latent = torch.tensor(batch["motion_latents"], device=device, dtype=torch.float16)
            motion_latent = vae.encode(motion_latent).latent_dist.sample().cpu().numpy()
            all_motion_latents.append(motion_latent)

            batch = {}
        else:
            batch["ref_image_latents"].append(dataset["ref_image_latents"][idx])
            batch["vid_latents"].append(dataset["vid_latents"][idx])
            batch["motion_latents"].append(dataset["motion_latents"][idx])

    dataset["ref_image_latents"] = np.concatenate(all_ref_image_latents, axis=0)
    dataset["motion_latents"] = np.concatenate(all_motion_latents, axis=0)
    dataset["vid_latents"] = np.concatenate(all_vid_latents, axis=0)
    # Save the encoded data
    np.savez_compressed(output_file, **dataset)
    print(f"Encoded data saved to {output_file}")


@torch.no_grad()
def test():
    # Define paths and parameters
    video_dir = "/mnt/weka/training_data_1/datasets/1211_960"
    video_dir_merged = "/mnt/weka/training_data_1/datasets/1211_960_merged"
    n_sample_frames = 129

    # Create output directory
    os.makedirs(video_dir_merged, exist_ok=True)

    # Get all npz files
    npz_files = [os.path.join(video_dir, f) for f in os.listdir(video_dir) if f.endswith(".npz")]

    for npz_file in npz_files:
        vae_encode(npz_file, video_dir_merged, n_sample_frames, is_first=True)

    # Process remaining files in parallel with specified number of processes


@torch.no_grad()
def decode_ref_image(video_dir, output_dir, decode=False):
    """
    Decode reference image latents from all npz files using VAE and save the results.

    Args:
        video_dir (str): Directory containing npz files
        output_dir (str): Directory to save the decoded images
    """
    os.makedirs(output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if decode:
        vae, _, _, _ = load_vae(
            vae_path="/mnt/weka/hw_workspace/qy_workspace/video-dit/pretrained_weights/hunyuan-video-t2v-720p/vae",
            vae_precision="fp16",
            device=device,
        )
        vae.eval()
        vae.enable_tiling()
    # Process all npz files
    for npz_file in os.listdir(video_dir):
        if not npz_file.endswith(".npz"):
            continue

        file_path = os.path.join(video_dir, npz_file)
        try:
            data_dict = np.load(file_path)
        except Exception as e:
            print(f"Error loading {npz_file}: {e}")
            continue

        if decode:
            ref_image_latent = data_dict["ref_image_latents"][0]

            ref_image_latent = torch.from_numpy(ref_image_latent).to(device).to(torch.float16)
            ref_image_latent = ref_image_latent.unsqueeze(0)

            # Scale latents
            ref_image_latent = 1 / vae.config.scaling_factor * ref_image_latent

            if ref_image_latent.shape[1] != 16:
                print(f"WARNING: Skipping {npz_file} due to shape mismatch")
                continue

            # Decode
            image = vae.decode(ref_image_latent).sample
            image = image.squeeze(0)

            # Convert to numpy and save
            image = (image / 2 + 0.5).clamp(0, 1)
            image = image.cpu().permute(1, 2, 3, 0).float().numpy().squeeze(0)
            image = (image * 255).round().astype("uint8")
        else:
            try:
                image = data_dict["ref_image_latents"][0]
            except Exception as e:
                print(f"Error loading {npz_file}: {e}")
                continue

            # Ensure image is in the range [0, 1]
            image = image / 2 + 0.5
            image = np.clip(image, 0, 1)  # Use NumPy equivalent of .clamp()

            # Rearrange dimensions: (3, 1, 540, 960) -> (540, 960, 3)
            print(image.shape)
            image = image.transpose(2, 3, 0, 1).squeeze(-1)  # Remove the singleton dimension
            image = (image * 255).round().astype("uint8")
            print(image.shape)  # Should now be (540, 960, 3)

        # Save with same name as npz but with .png extension
        output_path = os.path.join(output_dir, npz_file.replace(".npz", ".png"))
        cv2.imwrite(output_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        print(f"Saved decoded reference image to {output_path}")
