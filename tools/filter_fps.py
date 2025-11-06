import numpy as np
import argparse
import os
from decord import VideoReader

def update_fps(sample):
    if 'original_fps' in sample:
        return sample
    original_fps = VideoReader(str(sample["original_vid_path"])).get_avg_fps()
    sample['original_fps'] = original_fps
    return sample
parser = argparse.ArgumentParser(description='Filter fps')
parser.add_argument('--input', '-i', type=str, help='Input npz file')

if __name__ == "__main__":
    args = parser.parse_args()
    input_npz_path = args.input
    data_list = np.load(input_npz_path, allow_pickle=True)['arr_0']
    data_list = [update_fps(sample) for sample in data_list]
    x_list_1 = [x for x in data_list if x['original_fps']>23 and x['original_fps'] <26] 
    x_list_2 = [x for x in data_list if x['original_fps']>29 and x['original_fps'] <31]
    x_list_3 = [x for x in data_list if x['original_fps']>23 and x['original_fps'] <31]
    print(len(x_list_1), len(x_list_2), len(x_list_3))
    np.savez(input_npz_path.replace('.npz', '_24.npz'), arr_0=x_list_1)
    np.savez(input_npz_path.replace('.npz', '_30.npz'), arr_0=x_list_2)
    np.savez(input_npz_path.replace('.npz', '_24_30.npz'), arr_0=x_list_3)