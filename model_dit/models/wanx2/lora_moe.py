import torch
import torch.nn as nn

class LoRALayer(torch.nn.Module):
    def __init__(self, in_dim, out_dim, rank, alpha=1., hard_route=False, hard_route_index=[0.1,0.4,0.5]):
        super().__init__()
        # std_dev = 1 / torch.sqrt(torch.tensor(rank).float())
        self.A1 = torch.nn.Parameter(torch.randn(out_dim, rank))
        self.B1 = torch.nn.Parameter(torch.zeros(in_dim, rank))
        self.A2 = torch.nn.Parameter(torch.randn(out_dim, rank))
        self.B2 = torch.nn.Parameter(torch.zeros(in_dim, rank))
        self.A3 = torch.nn.Parameter(torch.randn(out_dim, rank))
        self.B3 = torch.nn.Parameter(torch.zeros(in_dim, rank))

        self.router = torch.nn.Linear(in_dim, 3)
        self.alpha = alpha
        self.hard_route = hard_route
        self.hard_route_index = hard_route_index

    def forward(self, x):
        if self.hard_route:
            x1 = (x @ self.B1) @ self.A1.T
            x2 = (x @ self.B2) @ self.A2.T
            x3 = (x @ self.B3) @ self.A3.T
            x = x1 * self.hard_route_index[0] + x2 * self.hard_route_index[1] + x3 * self.hard_route_index[2]
        else:
            _rx = x.reshape(x.shape[0], -1, x.shape[-1]).mean(dim=1)
            router_logits = self.router(_rx)
            self._router_logits = router_logits
            if self.training:
                norm = torch.norm(router_logits, dim=-1, keepdim=True) / 3
                router_probs = torch.softmax(router_logits + torch.randn_like(router_logits) * norm * 0.25, dim=-1)
                x1 = (x @ self.B1) @ self.A1.T
                x2 = (x @ self.B2) @ self.A2.T
                x3 = (x @ self.B3) @ self.A3.T
                x = x1 * router_probs[..., 0].unsqueeze(-1) + x2 * router_probs[..., 1].unsqueeze(-1) + x3 * router_probs[..., 2].unsqueeze(-1)
            else:
                router_probs = torch.argmax(router_logits, dim=-1).float().mean().item()
                if router_probs == 0:
                    x = (x @ self.B1) @ self.A1.T
                elif router_probs == 1:
                    x = (x @ self.B2) @ self.A2.T
                elif router_probs == 2:
                    x = (x @ self.B3) @ self.A3.T
                else:
                    raise ValueError(f"Invalid router_probs: {router_probs}")
        x = self.alpha * x
        return x

class LinearWithLoRA(torch.nn.Linear):
    def __init__(self, linear, rank, alpha, weak_lora_alpha=0.1):
        super().__init__(linear.in_features, linear.out_features)
        self.weight.data = linear.weight.data
        self.bias.data = linear.bias.data
        self.lora = LoRALayer(
            linear.in_features, linear.out_features, rank, alpha
        )
        self.use_lora = True

    def forward(self, x):
        if self.use_lora:
            return super().forward(x) + self.lora(x)
        else:
            return super().forward(x)

def replace_linear_with_lora(module, rank=16, alpha=1., tag=0):
    for name, child in module.named_children():
        if name == "blocks":
            tag = tag + 1
        if isinstance(child, nn.Linear) and tag >= 1:
            setattr(module, name, LinearWithLoRA(child, rank, alpha))
        else:
            replace_linear_with_lora(child, rank, alpha, tag)


def lora_false(model):
    for name, module in model.named_modules():
        if isinstance(module, LinearWithLoRA):
            for n, param in module.lora.named_parameters():
                param.requires_grad_(True)
            module.use_lora = False

def lora_true(model, hard_route=False, hard_route_index=[0.1,0.4,0.5]):
    for name, module in model.named_modules():
        if isinstance(module, LinearWithLoRA):
            for n, param in module.lora.named_parameters():
                param.requires_grad_(True)
            module.use_lora = True
            module.lora.hard_route = hard_route
            module.lora.hard_route_index = hard_route_index
            