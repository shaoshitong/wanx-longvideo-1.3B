from vsa import video_sparse_attn
import torch
# from tests.utils import generate_block_sparse_mask_for_function, create_full_mask_from_block_mask

BLOCK_M = 64

# def vsa_pad(x, non_pad_index, num_blocks, block_size):
#     padded_x = torch.zeros((1, x.shape[1], num_blocks * BLOCK_M, x.shape[3]), device=x.device, dtype=x.dtype)
#     padded_x[:, :, non_pad_index, :] = x
#     return padded_x

# def get_non_pad_index(
#     vid_len: torch.LongTensor,
#     n_win: int,
#     win_size: int,
# ):
#     device = vid_len.device
#     starts_pad = torch.arange(n_win, device=device) * win_size
#     index_pad = starts_pad[:, None] + torch.arange(win_size, device=device)[None, :]
#     index_mask = torch.arange(win_size, device=device)[None, :] < vid_len[:, None]

#     return index_pad[index_mask]

# def torch_attention(q, k, v):
#     QK = torch.matmul(q, k.transpose(-2, -1))
#     QK /= (q.size(-1)**0.5)

#     # Causal mask removed since causal is always false

#     QK = torch.nn.functional.softmax(QK, dim=-1)
#     output = torch.matmul(QK, v)
#     return output, QK

H, S, D = 1, 40000, 64
ori_Q = Q = torch.randn(1, S, H, D).to("cuda")
ori_V = V = torch.randn(1, S, H, D).to("cuda")
ori_K = K = torch.randn(1, S, H, D).to("cuda")

from vsa import easy_video_sparse_attn
from vsa.flash_attn_with_softmax import easy_flash_attn
import time
torch.cuda.synchronize()
time_start = time.time()
for i in range(100):
    _ori_Q, _ori_K, _ori_V = ori_Q.transpose(1, 2).contiguous(), ori_K.transpose(1, 2).contiguous(), ori_V.transpose(1, 2).contiguous()
    O_2, _ = easy_flash_attn(_ori_Q.bfloat16(),_ori_K.bfloat16(),_ori_V.bfloat16())
    O_2 = O_2.transpose(1, 2).contiguous()
torch.cuda.synchronize()
time_end = time.time()


print("flash time: ", time_end - time_start)

torch.cuda.synchronize()
time_start = time.time()
for i in range(100):
    _ori_Q, _ori_K, _ori_V = ori_Q.transpose(1, 2).contiguous(), ori_K.transpose(1, 2).contiguous(), ori_V.transpose(1, 2).contiguous()
    O_1 = easy_video_sparse_attn(_ori_Q.bfloat16(),_ori_K.bfloat16(),_ori_V.bfloat16())
    O_1 = O_1.transpose(1, 2).contiguous()
torch.cuda.synchronize()
time_end = time.time()
print("vsa time: ", time_end - time_start)






