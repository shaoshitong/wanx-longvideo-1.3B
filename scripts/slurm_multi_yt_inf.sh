#!/bin/bash
# 脚本接收两个位置参数：训练脚本和配置文件
PY=$1
CONFIG=$2
RESUME_CKPT=$3
GPU_PER_NODE=$4
NODES_NUM=$5
lang=$6
res=$7
mode=$8
port=$9


echo "GPU_PER_NODE: $GPU_PER_NODE"
echo "NODES_NUM: $NODES_NUM"
# —— 环境准备 —— 
export NCCL_DEBUG=INFO
export NCCL_TIMEOUT=3600
export NCCL_IB_TIMEOUT=3600
export NCCL_SOCKET_TIMEOUT=3600
export NCCL_IB_DISABLE=0
export NCCL_IB_CUDA_SUPPORT=1
export NCCL_NET_GDR_READ=1
export NCCL_TREE_THRESHOLD=0
export TORCH_DISTRIBUTED_DEBUG=INFO
module load cuda/12.8
module load gcc/11.5
source activate base
conda activate video_dit_xc_longvideo

echo $GPU_PER_NODE

srun --ntasks=$((GPU_PER_NODE * NODES_NUM)) \
     --ntasks-per-node=$GPU_PER_NODE \
     --cpus-per-task=1 \
     /data/user/sshao213/miniconda3/envs/video_dit_xc_longvideo/bin/torchrun \
    --nproc_per_node=$GPU_PER_NODE \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr="localhost" \
    --master_port=$port \
    $PY \
        --config $CONFIG \
        --resume_ckpt $RESUME_CKPT \
        --lang $lang \
        --res $res \
        --mode $mode
