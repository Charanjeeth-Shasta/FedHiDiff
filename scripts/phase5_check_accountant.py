import argparse
import os
import sys

sys.path.insert(0, os.getcwd())
from fedhidiff.privacy.accountant import client_plan, epsilon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[961, 916, 405, 1256])  # dirichlet a0.5 s0
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=1000)   # rounds x local_steps
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--eps", type=float, nargs="+", default=[1, 3, 8])
    a = ap.parse_args()
    ns = {f"c{i}": n for i, n in enumerate(a.n)}
    try:
        from opacus.accountants.utils import get_noise_multiplier
    except Exception as e:                      # cross-check is optional
        get_noise_multiplier = None
        print("opacus get_noise_multiplier unavailable, cross-check skipped:", e)

    print(f"steps={a.steps} batch={a.batch} delta={a.delta}")
    print(f"{'eps':>4} {'cid':>3} {'N':>5} {'q':>8} {'sigma':>7} {'eps_chk':>8} {'opacus_sigma':>12} {'sigma/B':>8}")
    for te in a.eps:
        for cid, p in client_plan(ns, a.batch, a.steps, te, a.delta).items():
            ref = "-"
            if get_noise_multiplier:
                ref = f"{get_noise_multiplier(target_epsilon=te, target_delta=a.delta, sample_rate=p['q'], steps=a.steps, accountant='rdp'):.3f}"
            print(f"{te:>4} {cid:>3} {p['n']:>5} {p['q']:>8.4f} {p['sigma']:>7.3f} "
                  f"{epsilon(p['sigma'], p['q'], a.steps, a.delta)[0]:>8.3f} {ref:>12} {p['noise_per_batch']:>8.3f}")


if __name__ == "__main__":
    main()