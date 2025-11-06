# Data Preprocessing

The data preprocessing pipeline consists of the following steps:
- filter video less then 65 frames and with caption
- extract face mask and audio feature from video clip
- extract text embedding with ClipL and Llava-llama 3.2 
- extract reference image embedding with Llava-llama 3.2 
- extract VAE feature of video clip with 3DVAE
- merge all information into a final npz file


## Step 1: Configuration

Modify `codebase`, `dataset_file_path` and  `frames` in [main.sh](data_preprocess/main.sh)

```bash
python_env=/mnt/weka/miniconda3/envs/video-dit
codebase=/mnt/weka/xl_workspace/summit/ait2v_v0.1_0101/video-dit/tools/data_preprocess

config=/mnt/weka/xl_workspace/stage2_hunyuan_norm_init_540x960x33_DeepSpeed3.yaml

NODE_NUM=$(scontrol show nodes | grep "NodeName=" | wc -l)
echo "${NODE_NUM} nodes is available"

frames=65
# dataset_file_path=/mnt/weka/data_zip/data_pairs.npz
dataset_file_path=/mnt/weka/data_zip_4121273_batch_2/4M_2827769.npz
```

## Step 2: Video filtering

```bash
# STEP 1: split npz file
$python_env/bin/python $codebase/split_npz.py \
    --file ${dataset_file_path} \
    --split_num $NUM_SPLITS

#STEP 2: get available index and filter caption
for ((i=0; i<NUM_SPLITS; i++)); do
    echo "Processing on progress ${i}"
    export DECORD_EOF_RETRY_MAX=30480
    $python_env/bin/python $codebase/video_filtering.py \
        --config $config \
        --dataset_file_path ${dirname}/${basename_no_ext}_tmp/filtered_data_split_${i}.npz \
        --frames $frames \
        --past_frames 4 \
        --face_mask_scale 1.0 \
        --resize_size 960,540 \
        --batch_size 16 &
    echo "Started processing on progress ${i}"
done

#STEP 3: merge npz file
$python_env/bin/python $codebase/merge_npz.py  --file ${dataset_file_path}
```
At this step, the [name]_clean_caption.npz will be generated under the same folder of your input [name].npz.
The output data structure contains video path, start index and end index:
```
[
 ['/mnt/weka/data_zip_4121273_batch_1/split_011/processed_data_split_011_0002', '00449648-Scene-024.mp4', '0', '69']
 ...
]
```

## Step 3: Extract face mask and audio feature from video clip

```bash
# split clean npz file
new_dataset_file_path=${dirname}/${basename_no_ext}_clean_caption.npz

let NUM_SPLITS=$NODE_NUM*$NPZ_PER_NODE
echo "Split ${new_dataset_file_path} into ${NUM_SPLITS} files"
$python_env/bin/python $codebase/split_npz.py \
    --file ${new_dataset_file_path} \
    --split_num $NUM_SPLITS

processing_stage=video_sample
folder=${dirname}/${basename_no_ext}_clean_caption_tmp
echo $folder
for ((j=0; j<$REAPT; j++)); do
    echo "Processing on progress ${j}"
    $python_env/bin/python run_command_accross_nodes.py \
        --cmd $codebase/run_process_video.sh \
        --codebase $codebase \
        --stage ${processing_stage} \
        --folder=$folder \
        --npz_per_node=$NPZ_PER_NODE
```
At this step, we can extract video clip, face mask and audio feature with all available nodes. 
The processed npz file for each video will be saved to the same folder of your input npz file. For example, the  input npz file is `path/4M_2827769.npz`, all generated npz files are saved to `path/4M_2827769_clean_caption`.

Each npz file contains these keys:
```
['past_image_pixel', 'vid_image_pixel', 'union_face_mask', 'start_indices', 'video_paths', 'target_wav_fea']
```

## Step 4: Generate split `.npz` files for efficient feature extraction.
```bash
folder=${dirname}/${basename_no_ext}_clean_caption/video_clip_${frames}
python load_preprocessed_npz.py --output_dir $folder --frames $frames

file=${dirname}/${basename_no_ext}_clean_caption_T${frames}.npz
$python_env/bin/python $codebase/split_npz.py --file ${file} --split_num 8
```
At this step, you will get some split `.npz` files on folder [name]_clean_caption_T[frames]_tmp. For example, if you input npz file is `path/4M_2827769_clean_caption_T65.npz`, all split files are saved to `path/4M_2827769_clean_caption_T65_tmp`.

## Step 5: Extract text embedding with ClipL and Llava-llama 3.2
```bash
processing_stage=text_emb
folder=${dirname}/${basename_no_ext}_clean_caption_T${frames}_tmp
echo $folder
for ((j=0; j<$REAPT; j++)); do
    echo "Processing on progress ${j}"
    $python_env/bin/python run_command_accross_nodes.py \
        --cmd $codebase/run_process_video.sh \
        --codebase $codebase \
        --stage ${processing_stage} \
        --folder=$folder \
        --npz_per_node=$NPZ_PER_NODE
```
At this step, we can extract text embedding from provided text description. 
The processed npz file for each video will be saved to the same folder of your input npz file. For example, the  input npz file is `path/4M_2827769_clean_caption_T65.npz`, all generated npz files are saved to `path/4M_2827769_clean_caption_text_emb`.

Each npz file contains these keys:
```
['text_embeds_clip', 'text_embeds_llm', 'text_mask_llm']
```

## Step 6: Extract reference image embedding with Llava-llama 3.2 
```bash
processing_stage=img_clip
folder=${dirname}/${basename_no_ext}_clean_caption_T${frames}_tmp
echo $folder
for ((j=0; j<$REAPT; j++)); do
    echo "Processing on progress ${j}"
    $python_env/bin/python run_command_accross_nodes.py \
        --cmd $codebase/run_process_video.sh \
        --codebase $codebase \
        --stage ${processing_stage} \
        --folder=$folder \
```
At this step, we will extract reference image (first frame of the video) embedding with Llava-llama 3.2. 
The processed npz file for each video will be saved to the same folder of your input npz file. For example, the  input npz file is `path/4M_2827769_clean_caption_T65.npz`, all generated npz files are saved to `path/4M_2827769_clean_caption_img_emb`.

Each npz file contains these keys:
```
['clip_emb']
```

## Step 7: Extract VAE feature of video clip with 3DVAE
```bash
processing_stage=vae
folder=${dirname}/${basename_no_ext}_clean_caption_T${frames}_tmp
echo $folder
for ((j=0; j<$REAPT; j++)); do
    echo "Processing on progress ${j}"
    $python_env/bin/python run_command_accross_nodes.py \
        --cmd $codebase/run_process_video.sh \
        --codebase $codebase \
        --stage ${processing_stage} \
        --folder=$folder \
```
At this step, we will extract VAE feature of video clip with 3DVAE. 
The processed npz file for each video will be saved to the same folder of your input npz file. For example, the  input npz file is `path/4M_2827769_clean_caption_T65.npz`, all generated npz files are saved to `path/4M_2827769_clean_caption_vae`.

Each npz file contains these keys:
```
['past_latents', 'vid_latents']
```

## Step 8: Merge all information
```bash
# generate final npz for dataloader
folder=${dirname}/${basename_no_ext}_clean_caption_T${frames}.npz
$python_env/bin/python $codebase/get_final_npz.py  --file ${folder}
```
At this step, we will merge all information into a final npz file for training. For example, the  input npz file is `path/4M_2827769_clean_caption_T65.npz`, the final npz file is saved to `path/4M_2827769_clean_caption_T65_full.npz`.

The output data structure contains these keys:
```
['original_vid_path', 'video_clip_path', 'text_emb_path', 'img_emb_path', 'vae_path']
```
You can load the information from these paths in the dataloader. 
