import torch

z = torch.load("/data/user/sshao213/lc_workspace/wanx-2.1-1.3B/checkpoints/ode_init.pth", map_location="cpu")['generator']

print(z.keys())