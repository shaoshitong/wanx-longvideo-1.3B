import os
import sys
import cv2
import numpy as np
import argparse
from tqdm import tqdm
import random

parser = argparse.ArgumentParser(description='Sample video data')
parser.add_argument('--input_npz', type=str, required=True, help='path to the input npz file')
parser.add_argument('--output_dir', type=str, required=True, help='path to the output directory')
parser.add_argument('--num_samples', type=int, default=500, help='number of samples to extract')

random.seed(22)


args = parser.parse_args()

os.makedirs(args.output_dir, exist_ok=True)
metadata = list(np.load(args.input_npz, allow_pickle=True)['arr_0'])
random.shuffle(metadata)
metadata = metadata[:args.num_samples]
for i, m in enumerate(tqdm(metadata)):
    video_npz_path = m['video_clip_path']
    video_data = np.load(video_npz_path, allow_pickle=True)
    pixels = video_data['vid_image_pixel'] # [F, C, H, W] float32 array, values in [0, 1]
    # write the video data to a video file
    video_out_path = os.path.join(args.output_dir, f'video_{i:04d}.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_out_path, fourcc, 25, (pixels.shape[3], pixels.shape[2]))
    print(pixels.min(), pixels.max())
    for frame in pixels:
        if frame.dtype == np.uint8:
            frame = ((frame[::-1])).astype(np.uint8).transpose(1, 2, 0)
        else:
            frame = ((frame[::-1])*255).astype(np.uint8).transpose(1, 2, 0)
        out.write(frame)
    out.release()
    # break