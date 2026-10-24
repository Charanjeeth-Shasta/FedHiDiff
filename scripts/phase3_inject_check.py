import argparse
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
from scripts.train_merit_pretrain import load_yaml, ensure_maxvit_weights
from training.merit_pretrain import build_merit
from model.lora.lora_layers import (inject_lora, lora_state_dict,
                                    load_lora_state_dict, count_params)

EXPECTED_WRAPPED = 180  # 2 backbones x 11 blocks x 2 (block/grid) x 4 linears + 4 heads


def fresh_model(config, ckpt, device):
    m = build_merit(config, device)
    sd = torch.load(ckpt, map_location=device)
    m.load_state_dict(sd.get("model", sd))
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--backbone_config", default="configs/model/hidiff_backbone.yaml")
    ap.add_argument("--lora_config", default="configs/model/lora.yaml")
    ap.add_argument("--train_bn", action="store_true")
    ap.add_argument("--out", default="/kaggle/working/lora_roundtrip_test.pth")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_yaml(a.backbone_config)
    lc = load_yaml(a.lora_config)["lora"]
    ensure_maxvit_weights(cfg)
    H, W = tuple(cfg["merit"]["img_size_s1"])
    torch.manual_seed(0)
    x = torch.randn(2, 3, H, W, device=dev)

    kw = dict(target_regex=lc["target_regex"], r=lc["r"], alpha=lc["alpha"],
              dropout=lc["dropout"], include_conv=lc["include_conv"],
              train_bn=a.train_bn or lc["train_bn"])

    # 1) base logits
    model = fresh_model(cfg, a.ckpt, dev)
    with torch.no_grad():
        base_logits = model(x)[1].clone()

    # 2) inject
    names = inject_lora(model, **kw)
    tr, tot = count_params(model)
    print(f"wrapped {len(names)} layers (expected {EXPECTED_WRAPPED})")
    print(f"trainable {tr:,} / total {tot:,} = {100 * tr / tot:.2f}%")
    assert len(names) == EXPECTED_WRAPPED, "wrapped count mismatch: check target_regex / names"
    if not kw["train_bn"]:
        assert all("lora_" in n for n, p in model.named_parameters() if p.requires_grad)

    # 3) output unchanged at init
    model.eval()
    with torch.no_grad():
        l0 = model(x)[1]
    d = (l0 - base_logits).abs().max().item()
    print(f"max |logit diff| at init: {d:.2e}")
    assert d < 1e-4, "LoRA changed output at init"

    # 4) every adapter is actually used in forward (catches bypassed layers)
    model.zero_grad()
    model(x)[1].float().mean().backward()
    Bs = [(n, p) for n, p in model.named_parameters() if "lora_B" in n]
    unused = [n for n, p in Bs if p.grad is None]
    nonzero = sum(1 for n, p in Bs if p.grad is not None and p.grad.abs().sum() > 0)
    print(f"lora_B tensors: {len(Bs)}  grad-None: {len(unused)}  nonzero-grad: {nonzero}")
    assert not unused, f"adapters not on the forward path: {unused[:5]}"
    frozen_with_grad = [n for n, p in model.named_parameters()
                        if not p.requires_grad and p.grad is not None]
    assert not frozen_with_grad, "frozen params received grads"

    # 5) adapter-only save/load round trip on a fresh model
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.add_(torch.randn_like(p) * 0.02)
        l_pert = model(x)[1].clone()
    print(f"perturbed vs base logit diff: {(l_pert - base_logits).abs().max().item():.3e}")
    sd = lora_state_dict(model)
    torch.save(sd, a.out)
    print(f"adapter file: {os.path.getsize(a.out) / 1e6:.1f} MB, {len(sd)} tensors")

    model2 = fresh_model(cfg, a.ckpt, dev)
    inject_lora(model2, **kw)
    load_lora_state_dict(model2, torch.load(a.out, map_location=dev))
    model2.eval()
    with torch.no_grad():
        d2 = (model2(x)[1] - l_pert).abs().max().item()
    print(f"round-trip max diff: {d2:.2e}")
    assert d2 < 1e-4, "adapter round trip failed"
    print("CHUNK 2 OK")


if __name__ == "__main__":
    main()