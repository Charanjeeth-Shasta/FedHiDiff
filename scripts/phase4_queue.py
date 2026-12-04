"""Run Phase 4 arms one after another on this process's GPU (a failed arm does not stop the rest).
  python -u scripts/phase4_queue.py [--smoke] [--rounds 12] [--steps 100] arm1 arm2 ...
arms: frozen fedbn fedavg local scaffold fedbn_equal fedbn_s1 local_s1"""
import subprocess
import sys

ARMS = {"fedbn": ("fedbn", "dirichlet", 0), "fedavg": ("fedavg", "dirichlet", 0), "local": ("local", "dirichlet", 0),
        "scaffold": ("scaffold", "dirichlet", 0), "fedbn_equal": ("fedbn", "equal", 0),
        "fedbn_s1": ("fedbn", "dirichlet", 1), "local_s1": ("local", "dirichlet", 1)}

args, smoke, rounds, steps, arms, i = sys.argv[1:], False, 12, 100, [], 0
while i < len(args):
    if args[i] == "--smoke":
        smoke = True
    elif args[i] in ("--rounds", "--steps"):
        i += 1
        rounds, steps = (int(args[i]), steps) if args[i - 1] == "--rounds" else (rounds, int(args[i]))
    else:
        arms.append(args[i])
    i += 1
if smoke:
    rounds, steps = 3, 2          # 3 rounds so a rollback can happen; --margin -1 --patience 1 makes any non-improving score count
out = "/kaggle/working/outputs/fl" + ("_smoke" if smoke else "")
failed = []
for arm in arms:
    print(f"\n===== arm {arm} ({rounds} rounds x {steps} steps) =====", flush=True)
    if arm == "frozen":
        cmd = [sys.executable, "-u", "scripts/phase4_frozen.py", "--out_dir", out] + (["--smoke"] if smoke else [])
    else:
        mode, regime, seed = ARMS[arm]
        cmd = [sys.executable, "-u", "scripts/phase4_run_fl.py", "--mode", mode, "--regime", regime, "--alpha", "0.5",
               "--seed", str(seed), "--rounds", str(rounds), "--local_steps", str(steps), "--lr", "2e-3",
               "--monitor_every", "1" if smoke else "2", "--final_full", "--num_workers", "1",
               "--out_dir", out, "--tag", f"{arm}_r{rounds}x{steps}", "--eval_every", "1000"] + (["--no_resume", "--margin", "-1", "--patience", "1"] if smoke else [])
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        failed.append(arm)
        print(f"!! arm {arm} FAILED (rc={rc}), continuing", flush=True)
print("queue done; failed:", failed or "none", flush=True)
sys.exit(1 if failed else 0)