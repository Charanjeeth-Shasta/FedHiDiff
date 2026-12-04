"""Metric-rich evaluation of FL clients: Dice / IoU / precision / recall (+HD95 for binary sets), per client x dataset."""
import numpy as np

from evaluation.merit_eval import METRICS, evaluate, monitor_subset
from fedhidiff.federated.client import restore_bn
from scripts.train_merit_pretrain import build_dataset
from training.merit_pretrain import CROP_DATASETS


def eval_clients_full(model, clients, global_adapter, mode, device, cfg_dir, names, cache,
                      recal=True, monitor=False, want_hd95=False):
    """Each client's model (per mode) on the shared val sets; BN recalibrated on the client's own shard.
    monitor=True evaluates a cheap deterministic subset (used for best-round tracking)."""
    size = tuple(model.img_size_s1)
    res = {}
    for c in clients:
        c._load(model, global_adapter, mode)
        res[c.cid] = {}
        for n in names:
            if n not in c.shard:
                continue
            if (n, monitor) not in cache:
                ds = build_dataset(n, f"{cfg_dir}/{n}.yaml", split="val")
                cache[(n, monitor)] = monitor_subset(ds, n) if monitor else ds
            tok = c.recalibrate_bn(model, n, device, size) if recal else None
            if not recal:
                model.eval()
            r = evaluate(model, n, cache[(n, monitor)], device, size, n in CROP_DATASETS, want_hd95=want_hd95)
            r.pop("_samples", None)
            if tok is not None:
                restore_bn(tok)
            res[c.cid][n] = r
    return res


def summarize_full(res, names):
    """{dataset: {metric: [mean over clients, std over clients]}, 'mean': mean Dice over datasets}."""
    out = {}
    for n in names:
        rows = [r[n] for r in res.values() if n in r]
        out[n] = {m: [float(np.mean([x[m] for x in rows])), float(np.std([x[m] for x in rows]))] for m in METRICS}
        hd = [x["hd95"] for x in rows if x.get("hd95") is not None]
        out[n]["hd95"] = [float(np.mean(hd)), float(np.std(hd))] if hd else None
        out[n]["n_clients"] = len(rows)
    out["mean"] = float(np.mean([out[n]["dice"][0] for n in names]))
    return out