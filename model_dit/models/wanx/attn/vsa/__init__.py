import torch
from typing import Tuple
block_sparse_attn=None
import torch
major, minor = torch.cuda.get_device_capability(0)
if major == 9 and minor == 0:# check if H100
    from vsa_cuda import block_sparse_fwd, block_sparse_bwd
    from vsa.block_sparse_wrapper import block_sparse_attn_SM90
    block_sparse_attn = block_sparse_attn_SM90
else:
    from vsa.block_sparse_wrapper import block_sparse_attn_triton
    block_sparse_fwd = None
    block_sparse_bwd = None
    block_sparse_attn = block_sparse_attn_triton

BLOCK_M = 64
BLOCK_N = 64
import time
import warnings

def torch_attention(q, k, v) -> Tuple[torch.Tensor, torch.Tensor]:
    QK = torch.matmul(q, k.transpose(-2, -1))
    QK /= (q.size(-1)**0.5)

    # Causal mask removed since causal is always false

    QK = torch.nn.functional.softmax(QK, dim=-1)
    output = torch.matmul(QK, v)
    return output, QK


def video_sparse_attn(q, k, v, variable_block_sizes, topk, block_size, compress_attn_weight=None, coarse_flash_attn=False):
    """
    q: [batch_size, num_heads, seq_len, head_dim]
    k: [batch_size, num_heads, seq_len, head_dim]
    v: [batch_size, num_heads, seq_len, head_dim]
    topk: int
    block_size: int or tuple of 3 ints
    video_shape: tuple of (T, H, W)
    compress_attn_weight: [batch_size, num_heads, seq_len, head_dim]
    select_attn_weight: [batch_size, num_heads, seq_len, head_dim]
    NOTE: We assume q, k, v is zero padded!!
    V1 of sparse attention. Include compress attn and sparse attn branch, use average pooling to compress. 
    Assume q, k, v is flattened in this way: [batch_size, num_heads, T//block_size[0], H//block_size[1], W//block_size[2], block_size[0], block_size[1], block_size[2]]
    """

    if isinstance(block_size, int):
        block_size = (block_size, block_size, block_size)

    block_elements = block_size[0] * block_size[1] * block_size[2]
    assert block_elements == 64
    assert q.shape[2] % block_elements == 0
    batch_size, num_heads, seq_len, head_dim = q.shape
    # compress attn
    # torch.cuda.synchronize()
    # time_start = time.time()
    q_compress = (q.view(batch_size, num_heads, seq_len // block_elements,
                        block_elements, head_dim).float().sum(dim=3) / variable_block_sizes.view(1, 1, -1, 1)).to(q.dtype)
    k_compress = (k.view(batch_size, num_heads, seq_len // block_elements,
                        block_elements, head_dim).float().sum(dim=3) / variable_block_sizes.view(1, 1, -1, 1)).to(k.dtype)
    v_compress = (v.view(batch_size, num_heads, seq_len // block_elements,
                        block_elements, head_dim).float().sum(dim=3) / variable_block_sizes.view(1, 1, -1, 1)).to(v.dtype)

    output_compress, block_attn_score = torch_attention(q_compress, k_compress,
                                                        v_compress)

    output_compress = output_compress.view(batch_size, num_heads,
                                           seq_len // block_elements, 1,
                                           head_dim)
    output_compress = output_compress.repeat(1, 1, 1, block_elements,
                                             1).view(batch_size, num_heads,
                                                     seq_len, head_dim)
    # torch.cuda.synchronize()
    # time_end = time.time()
    # print("compress time: ", time_end - time_start)
    topK_indices = torch.topk(block_attn_score, topk, dim=-1).indices
    block_mask = torch.zeros_like(block_attn_score, dtype=torch.bool).scatter_(-1, topK_indices, True)
    output_select, _ = block_sparse_attn(q, k, v, block_mask, variable_block_sizes)
    # torch.cuda.synchronize()
    # time_end_new = time.time()
    # print("block_sparse_attn time: ", time_end_new - time_end)
    if compress_attn_weight is not None:
        final_output = output_compress * compress_attn_weight + output_select
    else:
        final_output = output_compress + output_select
    return final_output


def vsa_pad(x, non_pad_index, num_blocks, block_size):
    padded_x = torch.zeros((1, x.shape[1], num_blocks * BLOCK_M, x.shape[3]), device=x.device, dtype=x.dtype)
    padded_x[:, :, non_pad_index, :] = x
    return padded_x

def get_non_pad_index(
    vid_len: torch.LongTensor,
    n_win: int,
    win_size: int,
):
    device = vid_len.device
    starts_pad = torch.arange(n_win, device=device) * win_size
    index_pad = starts_pad[:, None] + torch.arange(win_size, device=device)[None, :]
    index_mask = torch.arange(win_size, device=device)[None, :] < vid_len[:, None]

    return index_pad[index_mask]


def easy_video_sparse_attn(q, k, v):
    assert q.shape[3] == 128 or q.shape[3] == 64, "D must be 128 or 64"
    B, H, S, D = q.shape
    NUM_BLOCKS = (S + BLOCK_M - 1) // BLOCK_M
    variable_block_sizes = torch.ones(NUM_BLOCKS, device=q.device, dtype=torch.int32) * BLOCK_M
    variable_block_sizes[-1] = S - (NUM_BLOCKS-1) * BLOCK_M
    non_pad_index = get_non_pad_index(variable_block_sizes, NUM_BLOCKS, BLOCK_M)
    if k.shape[2] != S:
        raise ValueError("k.shape[2] != S")
    else:
        Q = vsa_pad(q, non_pad_index, NUM_BLOCKS, BLOCK_M)
        K = vsa_pad(k, non_pad_index, NUM_BLOCKS, BLOCK_M)
        V = vsa_pad(v, non_pad_index, NUM_BLOCKS, BLOCK_M)
    O = video_sparse_attn(Q.bfloat16(), K.bfloat16(), V.bfloat16(), variable_block_sizes, NUM_BLOCKS // 8, (4, 4, 4))
    O = O[:, :, non_pad_index, :]
    return O
