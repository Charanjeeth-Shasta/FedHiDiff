import argparse
import copy
import re
from collections import defaultdict

import torch
import torch.nn as nn

from model.lora.lora_layers import (inject_lora, lora_state_dict,
                                    load_lora_state_dict, count_params)


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.bn = nn.BatchNorm2d(8)
        self.attn = nn.ModuleDict(dict(qkv=nn.Linear(8, 24), proj=nn.Linear(8, 8)))
        self.head = nn.Conv2d(8, 2, 1)

    def forward(self, x):
        x = torch.relu(self.bn(self.conv(x)))
        t = x.flatten(2).transpose(1, 2)
        t = self.attn["proj"](self.attn["qkv"](t)[..., :8])
        x = t.transpose(1, 2).reshape_as(x)
        return self.head(x)


def selftest():
    torch.manual_seed(0)
    base = Toy().eval()
    x = torch.randn(2, 3, 8, 8)
    ref = base(x)
    fresh = copy.deepcopy(base)
    m = copy.deepcopy(base)
    names = inject_lora(m, r"attn|head", r=4, alpha=8, include_conv=True)
    print("wrapped:", names)
    assert torch.allclose(m(x), ref, atol=1e-6), "output changed at init"
    tr, tot = count_params(m)
    print(f"trainable {tr} / total {tot}")
    assert all("lora_" in n for n, p in m.named_parameters() if p.requires_grad)
    m(x).sum().backward()
    assert all(p.grad is not None for n, p in m.named_parameters() if p.requires_grad and "lora_B" in n)
    for n, p in m.named_parameters():  # make adapters non-trivial
        if "lora_" in n:
            p.data.normal_(0, 0.1)
    sd = lora_state_dict(m)
    inject_lora(fresh, r"attn|head", r=4, alpha=8, include_conv=True)
    load_lora_state_dict(fresh, sd)
    assert torch.allclose(m.eval()(x), fresh.eval()(x), atol=1e-6), "adapter roundtrip failed"
    print("SELFTEST OK")


def list_layers(ckpt):
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd.get("state_dict", sd)) if isinstance(sd, dict) and "conv.0.weight" not in sd else sd
    groups = defaultdict(lambda: [0, 0, None])
    for k, v in sd.items():
        if k.endswith(".weight") and v.ndim in (2, 4):
            g = re.sub(r"\.\d+", ".#", k)
            kind = "Linear" if v.ndim == 2 else ("DWConv" if v.ndim == 4 and v.shape[1] == 1 and v.shape[0] > 1 else "Conv")
            groups[(kind, g)][0] += 1
            groups[(kind, g)][1] += v.numel()
            groups[(kind, g)][2] = tuple(v.shape)
    for (kind, g), (n, p, shp) in sorted(groups.items()):
        print(f"{kind:7s} x{n:<3d} {p:>10d}p  e.g.{str(shp):22s} {g}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    a = ap.parse_args()
    selftest()
    if a.ckpt:
        list_layers(a.ckpt)