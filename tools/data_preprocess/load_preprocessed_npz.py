import numpy as np
import os
from pathlib import Path
from tqdm import tqdm
import fire

def get_video_resample_path(video_path, output_dir):
    video_path_subfolder = video_path[:video_path.find('videos_resampled/')].replace('/mnt/weka/', '').replace('/', '-')
    if '/mnt/weka/data_zip_4121273_batch_2/4M_2827769' in output_dir:
        filename = video_path[video_path.find('videos_resampled/'):].replace('/', '-').replace('mp4', 'npz')[1:] # 
    else:
        filename = video_path[video_path.find('videos_resampled/'):].replace('/', '-').replace('mp4', 'npz')

    save_file = f'{output_dir}/{video_path_subfolder}/{filename}'
    
    return save_file


def run(
    output_dir=None,
    frames=65,
):
    
    clean_caption_tmp = output_dir.replace(f'/video_clip_{frames}', '_tmp')
    npz_files = list(Path(clean_caption_tmp).rglob('*.npz'))
    all_list ={}
    
    all_video_clip = []
    for npz_file in tqdm(npz_files):
        npz_data = np.load(npz_file, allow_pickle=True)['arr_0']
        
        sum = 0
        for one_element in npz_data:
            video_path = os.path.join(one_element[0], 'videos_resampled', one_element[1])
            video_clip_path = get_video_resample_path(video_path, output_dir)
            if os.path.exists(video_clip_path):
                try:
                    video_info = np.load(video_clip_path, allow_pickle=True)
                    video_path = str(video_info['video_path'])
                except:
                    continue

                # import pdb; pdb.set_trace()
                sum += 1
                
                # import pdb; pdb.set_trace()
                all_video_clip.append([video_clip_path, video_path])
                # print(get_video_resample_path(video_path, output_dir))
        print('finish process: ', float(sum) / len(npz_data))

        all_list[npz_file] = float(sum) / len(npz_data)

    print(all_list)
    

    output_file = clean_caption_tmp.replace('_tmp', f'_T{frames}.npz')
    np.savez(output_file, **{"arr_0": all_video_clip})
    print(f'{len(all_video_clip)} samples')
    # import pdb; pdb.set_trace()

if __name__ == "__main__":
    fire.Fire(run)