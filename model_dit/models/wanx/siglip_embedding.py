from modules.siglip import SiglipModel
import torch
from PIL import Image
from torchvision import transforms

clip = SiglipModel(
                dtype=torch.bfloat16,
                device=torch.device('cuda')
            )
image = Image.open("/shared/home/hpcadmin/yt_workspace/Project/wanx_training/test_examples/001_768x768.jpg").convert("RGB")
image = transforms.ToTensor()(image)
image = image.unsqueeze(0).transpose(0,1)
out = clip.visual([image])
print(out.shape)

