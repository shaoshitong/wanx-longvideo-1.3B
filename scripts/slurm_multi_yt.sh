#!/bin/bash
# 脚本接收两个位置参数：训练脚本和配置文件
PY=$1
CONFIG=$2
GPU_PER_NODE=$3
NODES_NUM=$4

echo "GPU_PER_NODE: $GPU_PER_NODE"
echo "NODES_NUM: $NODES_NUM"
# —— 环境准备 —— 
export NCCL_DEBUG=INFO
export NCCL_TIMEOUT=3600
export NCCL_IB_TIMEOUT=3600
export NCCL_SOCKET_TIMEOUT=3600

export NCCL_IB_CUDA_SUPPORT=1
export NCCL_NET_GDR_READ=1
export NCCL_TREE_THRESHOLD=0
export NCCL_IB_DISABLE=0  # 保持启用IB

# 增加IB重试和连接参数
export NCCL_IB_RETRY_CNT=7  # 增加重试次数
# export NCCL_IB_TC=138
# export NCCL_IB_QPS_PER_CONNECTION=4
# export NCCL_IB_GID_INDEX=3

# 调整网络缓冲区大小
export NCCL_BUFFSIZE=33554432  # 增加到32MB
export NCCL_NCHANNELS_PER_NET_PEER=8  # 减少通道数，降低复杂度
export NCCL_MIN_NCHANNELS=16  # 减少最小通道数

# 保持您的网络接口配置
export NCCL_SOCKET_IFNAME=vlan0.2135

# 增加连接建立超时
export NCCL_IB_CONNECT_TIMEOUT=3600  # 60秒连接超时

export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$(/data/user/sshao213/miniconda3/envs/video_dit_xc_dmd/bin/python -c "import torch; print(torch.__path__[0])")/lib
export TORCH_DISTRIBUTED_DEBUG=INFO
source /data/user/sshao213/miniconda3/etc/profile.d/conda.sh
module load cuda/12.1
module load gcc/11.5
source activate base
conda activate video_dit_xc_dmd


export NCCL_DEBUG=INFO

export NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_6,mlx5_7,mlx5_8,mlx5_9,mlx5_10
export NCCL_NSOCKS_PERTHREAD=4
export NCCL_SOCKET_NTHREADS=2
export NCCL_NVLS_ENABLE=0
export NCCL_IB_GID_INDEX=3
export NCCL_IB_TC=138
export NCCL_IB_QPS_PER_CONNECTION=4
export NCCL_NCHANNELS_PER_NET_PEER=16
export NCCL_MIN_CTAS=16
export NCCL_MAX_CTAS=16
export NCCL_MIN_NCHANNELS=32
export NCCL_BUFFSIZE=16777216
export NCCL_P2P_NET_CHUNKSIZE=1048576
export NCCL_DEBUG=INFO
export NCCL_P2P_LEVEL=nvl
export NCCL_ALGO=ring
export NCCL_LL_MAX_NCHANNELS=2



pkill python


echo $GPU_PER_NODE

srun --ntasks=$((GPU_PER_NODE * NODES_NUM)) \
     --ntasks-per-node=$GPU_PER_NODE \
     --cpus-per-task=1 \
      /data/user/sshao213/miniconda3/envs/video_dit_xc_dmd/bin/python $PY \
     --config $CONFIG --devices $GPU_PER_NODE --num_nodes $NODES_NUM \
     --distributed_init_method 'env://' \
     --dist_backend 'nccl'
