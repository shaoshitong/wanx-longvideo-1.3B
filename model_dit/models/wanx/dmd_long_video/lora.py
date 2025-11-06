import torch
import torch.nn as nn

class LoRALayer(torch.nn.Module):
    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        # std_dev = 1 / torch.sqrt(torch.tensor(rank).float())
        self.A = torch.nn.Parameter(torch.randn(in_dim, rank))
        self.B = torch.nn.Parameter(torch.zeros(rank, out_dim))
        self.alpha = alpha

    def forward(self, x):
        x = self.alpha * (x @ self.A @ self.B)
        return x

class LinearWithLoRA(torch.nn.Module):
    def __init__(self, linear, rank, alpha, weak_lora_alpha=0.1):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(
            linear.in_features, linear.out_features, rank, alpha
        )
        self.use_lora = True
        self.weak_lora = False
        self.weak_lora_alpha = weak_lora_alpha

    def forward(self, x):
        if self.use_lora:
            if self.weak_lora:
                return self.linear(x) + self.lora(x) * self.weak_lora_alpha
            else:
                return self.linear(x) + self.lora(x)
        else:
            if self.training:
                return self.linear(x) + 0 * self.lora(x)
            else:
                return self.linear(x)

def replace_linear_with_lora(module, rank=16, alpha=1., tag=0, weak_lora_alpha=0.1):
    for name, child in module.named_children():
        if name == "blocks":
            tag = tag + 1
        if isinstance(child, nn.Linear) and tag >= 1:
            setattr(module, name, LinearWithLoRA(child, rank, alpha, weak_lora_alpha=weak_lora_alpha))
        else:
            replace_linear_with_lora(child, rank, alpha, tag, weak_lora_alpha=weak_lora_alpha)


def lora_false(model):
    for name, module in model.named_modules():
        if isinstance(module, LinearWithLoRA):
            for n, param in module.lora.named_parameters():
                param.requires_grad_(True)
            module.use_lora = False
            module.weak_lora = False

def lora_true(model, alpha=0.25):
    for name, module in model.named_modules():
        if isinstance(module, LinearWithLoRA):
            for n, param in module.lora.named_parameters():
                param.requires_grad_(True)
            module.use_lora = True
            module.weak_lora_alpha = alpha
            module.weak_lora = True
            

def weak_lora(model, alpha=0.25):
    for name, module in model.named_modules():
        if isinstance(module, LinearWithLoRA):
            module.weak_lora = True
            module.use_lora = True
            module.weak_lora_alpha = alpha
            
            
def ori_lora(model):
    for name, module in model.named_modules():
        if isinstance(module, LinearWithLoRA):
            module.weak_lora = False
            module.use_lora = True