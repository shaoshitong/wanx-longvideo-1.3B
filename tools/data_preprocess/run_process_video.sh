# !/bin/bash
# conda activate emo_old_yxc
# cd /mnt/weka/hw_workspace/xl_workspace/summit/ai2v_1219_v0.1_xl/video-dit/tools/data_preprocess
# cd /mnt/weka/xl_workspace/video-dit/tools/data_preprocess

python_env=/mnt/weka/miniconda3/envs/video-dit
config=/mnt/weka/xl_workspace/stage2_hunyuan_norm_init_540x960x33_DeepSpeed3.yaml

node_id=$1
codebase=$2

# processing_stage should be [video_sample, vae, text_emb]
processing_stage=$3
# processing_stage=text_emb
# processing_stage=vae

folder=$4
NUM_SPLITS=$5

frames=65
GPU_IDS=(0 1 2 3 4 5 6 7)
# GPU_IDS=(0)

echo "Current machine IP: $(hostname -I | cut -d' ' -f1)"
echo $folder $NUM_SPLITS $node_id

if [ "$processing_stage" == "video_sample" ]; then
    REAPT=1
    let start_idx=node_id*NUM_SPLITS
    end_idx=$((start_idx + NUM_SPLITS))
    for ((i=$start_idx; i<end_idx; i++)); do
        export DECORD_EOF_RETRY_MAX=30480
        for ((j=0; j<$REAPT; j++)); do
            CUDA_VISIBLE_DEVICES=$GPU_ID $python_env/bin/python $codebase/preprocess_pipeline_ray.py \
                --config $config \
                --dataset_file_path ${folder}/filtered_data_split_${i}.npz \
                --frames $frames \
                --past_frames 4 \
                --face_mask_scale 1.0 \
                --resize_size 960,540 \
                --processing_stage $processing_stage \
                --batch_size 30 &
            echo "Started processing on progress ${i}"
        done
    done
else
    # for GPU_ID in "${GPU_IDS[@]}"; do
    start_idx=4
    end_idx=8
    for ((i=$start_idx; i<$end_idx; i++)); do
        export DECORD_EOF_RETRY_MAX=30480
        GPU_ID=$i
        idx=$i
        # let idx=i-4
        echo ${folder}/filtered_data_split_${idx}.npz
        CUDA_VISIBLE_DEVICES=$GPU_ID $python_env/bin/python preprocess_pipeline_ray.py \
            --config $config \
            --dataset_file_path ${folder}/filtered_data_split_${idx}.npz \
            --frames $frames \
            --past_frames 4 \
            --face_mask_scale 1.0 \
            --resize_size 960,540 \
            --processing_stage $processing_stage \
            --batch_size 12 &
        echo "Started processing on GPU ${GPU_ID}"
    done
fi
