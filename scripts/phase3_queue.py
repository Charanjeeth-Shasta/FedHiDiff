"""Run several Phase 3 arms one after another on this process's GPU; a failed arm does not stop the rest.
  python -u scripts/phase3_queue.py [--smoke] arm1 arm2 ...   (exit code 1 if any arm failed)"""
import subprocess
import sys

args = sys.argv[1:]
flags, arms = [a for a in args if a.startswith("--")], [a for a in args if not a.startswith("--")]
failed = []
for arm in arms:
    print(f"\n===== arm {arm} =====", flush=True)
    rc = subprocess.run([sys.executable, "-u", "scripts/phase3_run.py", "--arm", arm, *flags]).returncode
    if rc != 0:
        failed.append(arm)
        print(f"!! arm {arm} FAILED (rc={rc}), continuing", flush=True)
print("queue done; failed:", failed or "none", flush=True)
sys.exit(1 if failed else 0)