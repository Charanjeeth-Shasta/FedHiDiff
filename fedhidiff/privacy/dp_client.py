"""fedhidiff/privacy/dp_client.py - Phase 5.2: DP-SGD federated client (FedBN mode only).

Exact Poisson sampling (each sample of this client included independently with prob q = B/N,
pre-drawn per round), per-sample clipping via batch-size-1 microbatches, BN in eval mode
(frozen stage-2 running stats), Gaussian noise, AdamW on the noisy gradient (post-processing).
dp_eps=inf -> same pipeline with sigma=0 (clipping-only control).
"""
import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

from fedhidiff.federated.client import Client, _BN
from fedhidiff.privacy.accountant import calibrate_sigma, epsilon
from fedhidiff.privacy.dp_sgd import DPAccumulator
from training.lora_finetune import adapter_state
from training.merit_pretrain import _prepare, valid_classes_for
from utils.label_remap import remap_mask


class _Flat(Dataset):
    def __init__(self, datasets, items):
        self.ds, self.items = datasets, items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        name, j = self.items[i]
        s = self.ds[name][j]
        return {"image": s["image"], "mask": s["mask"], "dataset_name": name}


class DPClient(Client):
    def __init__(self, *args, dp_eps=8.0, dp_delta=1e-5, dp_clip=1.0, dp_batch=8, **kw):
        super().__init__(*args, **kw)
        self.delta, self.clip, self.B = dp_delta, dp_clip, dp_batch
        self.index = [(n, j) for n in sorted(self.datasets) for j in range(len(self.datasets[n]))]
        self.N = len(self.index)
        self.q = dp_batch / self.N
        self.eps_target = dp_eps
        self.sigma = 0.0 if dp_eps == float("inf") else calibrate_sigma(dp_eps, dp_delta, self.q, self.total)
        print(f"[{self.cid}] DP N={self.N} q={self.q:.4f} steps={self.total} sigma={self.sigma:.3f} "
              f"eps_target={dp_eps} delta={dp_delta} clip={dp_clip}", flush=True)

    def local_train(self, model, device, global_adapter, steps, mode, grad_hook=None,
                    grad_clip=1.0, c_global=None):
        assert mode == "fedbn", "DP arm is FedBN only"
        self._load(model, global_adapter, mode)
        model.train()
        for m in model.modules():
            if isinstance(m, _BN):
                m.eval()                     # frozen running stats: no cross-sample leakage
        params = [p for p in model.parameters() if p.requires_grad]

        rng = np.random.default_rng([self.seed, self.step])
        draws = [np.flatnonzero(rng.random(self.N) < self.q) for _ in range(steps)]
        flat = [self.index[i] for d in draws for i in d]
        gen = torch.Generator(device=device)
        gen.manual_seed(self.seed * 1000003 + self.step)
        it = iter(DataLoader(_Flat(self.datasets, flat), batch_size=1, shuffle=False,
                             num_workers=self.nw)) if flat else iter(())

        opt = AdamW(params, lr=self.lr, weight_decay=self.wd)
        size = model.img_size_s1
        ema, norms, snr = {}, [], []
        for k in range(steps):
            acc = DPAccumulator(params, self.clip, self.sigma, self.B, gen)
            for _ in draws[k]:
                batch = next(it)
                image, mask = batch["image"].to(device), batch["mask"].to(device)
                name = batch["dataset_name"]
                name = name[0] if isinstance(name, (list, tuple)) else name
                image, mask = _prepare(image, mask, name, size)
                _, _, loss = model(image, mask=remap_mask(mask, name), valid_classes=valid_classes_for(name))
                acc.add(loss)
                prev = ema.get(name, loss.item())
                ema[name] = 0.95 * prev + 0.05 * loss.item()
            st = acc.finalize()
            norms += st["norms"]
            if self.sigma > 0:
                snr.append(st["signal_norm"] / st["noise_norm"])
            for g in opt.param_groups:
                g["lr"] = self._lr(self.step)
            opt.step()
            self.step += 1

        out = adapter_state(model, include_bn=True)
        self.private = out
        eps = None if self.sigma == 0 else epsilon(self.sigma, self.q, self.step, self.delta)[0]
        nz = np.asarray(norms) if norms else np.zeros(1)
        dp = {"sigma": self.sigma, "q": self.q, "N": self.N, "steps_total": self.step, "eps": eps,
              "delta": self.delta, "clip": self.clip, "mean_batch": len(flat) / max(steps, 1),
              "clip_frac": float((nz > self.clip).mean()),
              "norm_p10_p50_p90": [float(x) for x in np.percentile(nz, [10, 50, 90])],
              "snr_mean": float(np.mean(snr)) if snr else None}
        print(f"[{self.cid}] dp eps={'inf' if eps is None else f'{eps:.2f}'} sigma={self.sigma:.3f} "
              f"batch={dp['mean_batch']:.1f} clip_frac={dp['clip_frac']:.2f} "
              f"norm p10/50/90={dp['norm_p10_p50_p90']}", flush=True)
        return {"adapter": out, "n": sum(self.n_samples.values()), "loss": ema, "steps": steps, "dp": dp}