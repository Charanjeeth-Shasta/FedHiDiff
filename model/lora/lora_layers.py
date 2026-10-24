import math
import re
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16, dropout=0.0):
        super().__init__()
        self.base, self.r, self.scaling = base, r, alpha / r
        w = base.weight
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=w.device, dtype=w.dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=w.device, dtype=w.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scaling


class LoRAConv2d(nn.Module):
    def __init__(self, base: nn.Conv2d, r=8, alpha=16, dropout=0.0):
        super().__init__()
        self.base, self.r, self.scaling = base, r, alpha / r
        w = base.weight
        self.lora_A = nn.Conv2d(base.in_channels, r, base.kernel_size, base.stride,
                                base.padding, base.dilation, bias=False).to(w.device, w.dtype)
        self.lora_B = nn.Conv2d(r, base.out_channels, 1, bias=False).to(w.device, w.dtype)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return self.base(x) + self.lora_B(self.lora_A(self.drop(x))) * self.scaling


def inject_lora(model, target_regex, r=8, alpha=16, dropout=0.0,
                include_conv=False, exclude_regex=None, train_bn=False):
    """Freeze everything, wrap matching Linear (and optionally Conv2d, groups==1) layers.
    Call AFTER loading the pretrained state dict (wrapping renames keys to *.base.*)."""
    tgt = re.compile(target_regex)
    exc = re.compile(exclude_regex) if exclude_regex else None
    for p in model.parameters():
        p.requires_grad = False

    todo = []
    for name, mod in model.named_modules():
        if isinstance(mod, (LoRALinear, LoRAConv2d)) or ".base" in name and name.endswith(".base"):
            continue
        if not tgt.search(name) or (exc and exc.search(name)):
            continue
        if isinstance(mod, nn.Linear) or (include_conv and isinstance(mod, nn.Conv2d) and mod.groups == 1):
            todo.append(name)

    for name in todo:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        mod = getattr(parent, child)
        cls = LoRALinear if isinstance(mod, nn.Linear) else LoRAConv2d
        setattr(parent, child, cls(mod, r, alpha, dropout))

    if train_bn:  # FedBN: BN affine params stay trainable and local
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                for p in m.parameters():
                    p.requires_grad = True
    return todo


def lora_state_dict(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}


def load_lora_state_dict(model, sd):
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad = [k for k in missing if "lora_" in k] + list(unexpected)
    assert not bad, f"adapter mismatch: {bad[:5]}"


def count_params(model):
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return tr, sum(p.numel() for p in model.parameters())