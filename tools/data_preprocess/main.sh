python_env=/mnt/weka/miniconda3/envs/video-dit
codebase=/mnt/weka/xl_workspace/summit/video-dit/tools/data_preprocess

config=/mnt/weka/xl_workspace/stage2_hunyuan_norm_init_540x960x33_DeepSpeed3.yaml

NODE_NUM=$(scontrol show nodes | grep "NodeName=" | wc -l)
echo "${NODE_NUM} nodes is available"

frames=65
# dataset_file_path=/mnt/weka/data_zip/data_pairs.npz
dataset_file_path=/mnt/weka/data_zip_4121273_batch_2/4M_2827769.npz
# dataset_file_path=/mnt/weka/data_zip_4121273_batch_3/data_pairs_1221273.npz # TODO: second batch

NPZ_PER_NODE=2
REAPT=1 # you can summit repeated job to all nodes for faster processing speed

dirname=${dataset_file_path%/*}
basename=${dataset_file_path##*/}
basename_no_ext="${basename%.npz}"
echo $dirname
echo $basename
echo $basename_no_ext

NUM_SPLITS=16


if false; then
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

    #STEP 3: merge npz file: [name].npz -> [name]_clean_caption.npz
    $python_env/bin/python $codebase/merge_npz.py  --file ${dataset_file_path}

fi

if false; then
# split clean npz file
# new_dataset_file_path=${dirname}/${basename_no_ext}_clean_caption.npz

# let NUM_SPLITS=$NODE_NUM*$NPZ_PER_NODE
# echo "Split ${new_dataset_file_path} into ${NUM_SPLITS} files"
# $python_env/bin/python $codebase/split_npz.py \
#     --file ${new_dataset_file_path} \
#     --split_num $NUM_SPLITS

#STEP 4:  processing_stage should be [video_sample, vae, text_emb]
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
done
fi

# folder=${dirname}/${basename_no_ext}_clean_caption/video_clip_${frames}
# $python_env/bin/python load_preprocessed_npz.py --output_dir $folder --frames $frames

# file=${dirname}/${basename_no_ext}_clean_caption_T${frames}.npz
# $python_env/bin/python $codebase/split_npz.py --file ${file} --split_num 8


if false; then # get text_emb from vlm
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
    done
fi


if false; then # get img_emb from vlm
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
            --npz_per_node=$NPZ_PER_NODE
    done
fi


if false; then # get vae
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
            --npz_per_node=$NPZ_PER_NODE
    done
fi


if false; then
    # generate final npz for dataloader
    folder=${dirname}/${basename_no_ext}_clean_caption_T${frames}.npz
    # $python_env/bin/python $codebase/get_final_npz.py  --file ${folder}
fi


### run on one node
if false; then
processing_stage=text_emb
processing_stage=img_clip
# processing_stage=vae

# folder=/mnt/weka/data_zip_4121273_batch_2/4M_2827769_clean_caption_T65_tmp
folder=${dirname}/${basename_no_ext}_clean_caption_T${frames}_tmp
bash run_process_video.sh 0 ${codebase} ${processing_stage} ${folder} ${NPZ_PER_NODE}

folder=${dirname}/${basename_no_ext}_clean_caption_tmp
processing_stage=video_sample
# bash run_process_video.sh 0 ${codebase} ${processing_stage} ${folder} ${NPZ_PER_NODE}
fi
