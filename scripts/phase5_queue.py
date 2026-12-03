"""Run Phase 5 DP arms one after another on this process's GPU (a failed arm does not stop the rest).
  python -u scripts/phase5_queue.py [--smoke] arm1 arm2 ...
arms: frozen_norecal dp_inf dp_8 dp_32 dp_128 dp_512 dpr1_inf dpr1_32 dpr1_128
Protocol (continuity with the earlier session-C runs): FedBN, B=64 Poisson, clip 1.0, delta 1e-5, 6 rounds x 10 steps,
lr 5e-3, warmup 5, BN = frozen stage-2 statistics, NO recalibration at eval, no best-round selection (selecting on
validation data would be an unaccounted privacy cost)."""
import subprocess
import sys

args = sys.argv[1:]
smoke = "--smoke" in args
arms = [a for a in args if not a.startswith("--")]
out = "/kaggle/working/outputs/fl_phase5" + ("_smoke" if smoke else "")
rounds, steps = (2, 2) if smoke else (6, 10)
failed = []
for arm in arms:
    print(f"\n===== arm {arm} ({rounds} rounds x {steps} steps) =====", flush=True)
    if arm == "frozen_norecal":
        cmd = [sys.executable, "-u", "scripts/phase4_frozen.py", "--out_dir", out, "--no_recal"] + (["--smoke"] if smoke else [])
    else:
        fam, eps = arm.split("_", 1)
        cfg = "configs/model/lora_dp_r1.yaml" if fam == "dpr1" else "configs/model/lora_wide.yaml"
        cmd = [sys.executable, "-u", "scripts/phase4_run_fl.py", "--mode", "fedbn", "--regime", "dirichlet", "--alpha", "0.5",
               "--seed", "0", "--rounds", str(rounds), "--local_steps", str(steps), "--lr", "5e-3", "--warmup", "5",
               "--dp_eps", eps, "--dp_batch", "64", "--no_recal", "--final_full", "--num_workers", "1",
               "--lora_config", cfg, "--out_dir", out, "--tag", f"{fam}_fedbn_eps{eps}_r{rounds}x{steps}",
               "--eval_every", "1000"] + (["--no_resume"] if smoke else [])
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        failed.append(arm)
        print(f"!! arm {arm} FAILED (rc={rc}), continuing", flush=True)
print("queue done; failed:", failed or "none", flush=True)
sys.exit(1 if failed else 0)