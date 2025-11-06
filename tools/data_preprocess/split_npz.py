import numpy as np
import os
import fire

# file='/mnt/weka/training_data_1/datasets/clean_data_1114_441k_npz/scenecut_filter/filter_1213/filtered_data.npz'
# file='/mnt/weka/videos_download/usage/1700k_filter+300k_filter_anime_96k.npz'
# file='/app/scraped_data/hdvg_filter_1213_1080p/data_stat/filtered_data.npz'

# file='/mnt/weka/videos_download/usage/1700k_filter+300k_filter_anime_96k_clean_caption.npz'
# file='/app/scraped_data/hdvg_filter_1213_1080p/data_stat/filtered_data_more_than_65frames.npz'

# file='/mnt/weka/clean_data/4M_filtered_data_more_than_65frames_clean_caption.npz'
# file='/mnt/weka/data_zip/data_pairs.npz'

def run(
    file=None,
    split_num=1,

):
    data = np.load(file)
    arrays = {key: data[key] for key in data}

    splits = split_num # the same as your gpu numbers
    
    root_path = os.path.dirname(file)
    basename = os.path.basename(file).replace('.npz', '')
    # import pdb; pdb.set_trace()
    if 'arr_0' in arrays:
        array = arrays['arr_0']
    else:
        array = arrays
    # for key, array in arrays.items():
    split_size = len(array) // splits
    for i in range(splits):
        start_idx = i * split_size
        end_idx = (i + 1) * split_size if i < splits - 1 else len(array)
        split_array = array[start_idx:end_idx]
        print(i, start_idx, end_idx)
        
        output_file = f'{root_path}/{basename}_tmp/filtered_data_split_{i}.npz'
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        np.savez(output_file, **{'arr_0': split_array})
        print(f'Savd to {output_file}')
    
        
if __name__ == "__main__":
    fire.Fire(run)