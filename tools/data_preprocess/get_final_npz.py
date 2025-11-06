import numpy as np
import os
from pathlib import Path
import fire
from tqdm import tqdm


# file='/mnt/weka/training_data_1/datasets/clean_data_1114_441k_npz/scenecut_filter/filter_1213/filtered_data.npz'
# file='/mnt/weka/videos_download/usage/1700k_filter+300k_filter_anime_96k.npz'
# file='/app/scraped_data/hdvg_filter_1213_1080p/data_stat/filtered_data.npz'

def run(
    file=None,
):
    train_dataloader = np.load(file, allow_pickle=True)["arr_0"]
    
    all_data = []
    for batch in tqdm(train_dataloader):
        video_path = batch[1]
        assert os.path.exists(video_path) == True
        
        # sample file
        clip_file = batch[0]
        text_emb_file = clip_file.replace('_clean_caption/', '_clean_caption_text_emb/')
        img_emb_file = clip_file.replace('_clean_caption/', '_clean_caption_img_emb/')
        vae_file = clip_file.replace('_clean_caption/', '_clean_caption_vae/')
        
        if not os.path.exists(clip_file): continue
        if not os.path.exists(text_emb_file): continue
        if not os.path.exists(img_emb_file): continue
        # if not os.path.exists(vae_file): continue

        sample = {}
        sample['original_vid_path'] = video_path
        sample['video_clip_path'] = clip_file
        sample['text_emb_path'] = text_emb_file
        sample['img_emb_path'] = img_emb_file
        # sample['vae_path'] = vae_file
        all_data.append(sample)
    
    if len(all_data) > 0:
        output_file = file.replace('.npz', '_full.npz')
        np.savez(output_file, **{"arr_0": all_data})
        print(f'Sample number: {len(all_data)}, Savd to {output_file}')
        
    # import pdb; pdb.set_trace()

    # file='/mnt/weka/data_zip_4121273_batch_2/4M_2827769_clean_caption.npz'
    # train_dataloader = np.load(file, allow_pickle=True)["arr_0"]

    # file='/mnt/weka/data_zip_4121273_batch_2/4M_2827769_clean_caption_T65.npz'
    # train_dataloader = np.load(file, allow_pickle=True)["arr_0"]

    # file='/mnt/weka/data_zip_4121273_batch_2/4M_2827769_clean_caption_T65_full.npz'
    # train_dataloader = np.load(file, allow_pickle=True)["arr_0"]
    # for k, v in train_dataloader[0].items():print(k, v)
    
    # file='/mnt/weka/data_zip_4121273_batch_3/data_pairs_1221273_clean_caption/video_clip_65/data_zip_4121273_batch_3-split_032-processed_data_split_032_0013-/videos_resampled-01192431-Scene-047.npz'
    # # file='/mnt/weka/data_zip_4121273_batch_2/4M_2827769_clean_caption/video_clip_65/data_zip_4121273_batch_1-split_007-processed_data_split_007_0001-/ideos_resampled-00301358-Scene-041.npz'
    # train_dataloader = np.load(file, allow_pickle=True)
    # for k, v in train_dataloader.items():print(k)
    # print(train_dataloader['past_image_pixel'].shape, train_dataloader['past_image_pixel'].min(), train_dataloader['past_image_pixel'].max(), train_dataloader['past_image_pixel'].dtype)
    # print(train_dataloader['vid_image_pixel'].shape, train_dataloader['vid_image_pixel'].min(), train_dataloader['vid_image_pixel'].max(), train_dataloader['vid_image_pixel'].dtype)
    # print(train_dataloader['union_face_mask'].shape, train_dataloader['union_face_mask'].min(), train_dataloader['union_face_mask'].max(), train_dataloader['union_face_mask'].dtype)
    # print(train_dataloader['ref_face_mask'].shape, train_dataloader['ref_face_mask'].min(), train_dataloader['ref_face_mask'].max(), train_dataloader['ref_face_mask'].dtype)
    # print(train_dataloader['target_wav_fea'].shape)

if __name__ == "__main__":
    fire.Fire(run)