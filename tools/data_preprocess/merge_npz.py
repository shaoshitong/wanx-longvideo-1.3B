import numpy as np
import os
from pathlib import Path
import fire

# file='/mnt/weka/training_data_1/datasets/clean_data_1114_441k_npz/scenecut_filter/filter_1213/filtered_data.npz'
# file='/mnt/weka/videos_download/usage/1700k_filter+300k_filter_anime_96k.npz'
# file='/app/scraped_data/hdvg_filter_1213_1080p/data_stat/filtered_data.npz'


def run(
    file=None,
):
    dirname = os.path.dirname(file)
    basename = os.path.basename(file).replace('.npz', '')

    split_folder = f'{dirname}/{basename}_tmp'
    split_files = list(Path(split_folder).rglob('*_clean_caption.npz'))
    # import pdb; pdb.set_trace()
    all_data = []
    frame_65_cnt = 0
    frame_129_cnt = 0
    for subfile in split_files:
        data = np.load(str(subfile), allow_pickle=True)['arr_0']
        # import pdb; pdb.set_trace()
        for tmp in data: 
            frames = int(tmp[3]) - int(tmp[2]) + 1
            if frames >= 65: frame_65_cnt += 1
            if frames >= 129: frame_129_cnt += 1
            # import pdb; pdb.set_trace()
            all_data.append(tmp)
            
    output_file = file.replace('.npz', '_clean_caption.npz')
    np.savez(output_file, **{"arr_0": all_data})
    print(f'Sample number: {len(all_data)}, Savd to {output_file}')
    print(f'video >= 65 frames: {frame_65_cnt}')
    print(f'video >= 129 frames: {frame_129_cnt}')
        
if __name__ == "__main__":
    fire.Fire(run)