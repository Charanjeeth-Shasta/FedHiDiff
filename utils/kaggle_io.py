"""Kaggle helpers: requirement install, concurrent per-GPU jobs with live logs, zip + browser download."""
import base64, os, selectors, subprocess, sys, time, zipfile

_SKIP = ("scikit-image", "torch", "torchvision", "torchaudio", "numpy", "scipy", "pandas",
         "scikit-learn", "pyyaml", "matplotlib", "grpcio", "markupsafe", "contourpy",
         "kiwisolver", "pywavelets", "docopt", "ruamel.yaml.clib", "opacus", "statsmodels",
         "tokenizers", "simpleitk")


def install_requirements(path="requirements.txt", dp=False):
    """One-by-one --no-deps wheel installs (the single `pip install -r` fails on Kaggle py3.13)."""
    subprocess.run("pip install nibabel tifffile --quiet", shell=True, capture_output=True)
    if dp:   # privacy accountant only (training clip/noise is our own code)
        subprocess.run("pip install opacus==1.5.2 opt-einsum==3.3.0 --no-deps --only-binary=:all: --quiet", shell=True)
    reqs = [l.split("#")[0].strip() for l in open(path)
            if l.strip() and not l.startswith("#") and not l.lower().startswith(_SKIP)]
    for r in reqs:
        try:
            subprocess.run(f"pip install {r!r} --no-deps --only-binary=:all: --quiet",
                           shell=True, capture_output=True, text=True, timeout=90)
        except subprocess.TimeoutExpired:
            print("TIMEOUT", r)
    subprocess.run("pip install nibabel tifffile --quiet", shell=True, capture_output=True)

def install_pyradiomics():
    """PyPI pyradiomics 3.1.0 is broken; GitHub master builds on Kaggle py3.12/3.13. Falls back to skimage features."""
    for cmd in ["pip install -q --no-deps PyWavelets pykwalify docopt ruamel.yaml six SimpleITK",
                "pip install -q --no-deps git+https://github.com/AIM-Harvard/pyradiomics.git"]:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        print(("ok: " if r.returncode == 0 else "FAILED (skimage fallback): ") + cmd[:60], (r.stderr[-300:] if r.returncode else ""))

def run_jobs(jobs, n_gpu):
    """jobs: [(label, cmd)]; job i runs on GPU i % n_gpu, all concurrently, live interleaved logs."""
    procs, sel, bufs = {}, selectors.DefaultSelector(), {}
    for i, (label, cmd) in enumerate(jobs):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i % max(n_gpu, 1)), PYTHONUNBUFFERED="1")
        procs[label] = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, bufsize=0)
        sel.register(procs[label].stdout, selectors.EVENT_READ, label)
        bufs[label] = ""
    alive = len(procs)
    while alive:
        for key, _ in sel.select():
            chunk = os.read(key.fd, 65536)
            if chunk:
                *lines, bufs[key.data] = (bufs[key.data] + chunk.decode(errors="replace")).split("\n")
                for line in lines:
                    print(f"[{key.data}] {line}", flush=True)
            else:
                sel.unregister(key.fileobj)
                alive -= 1
    bad = {l: p.wait() for l, p in procs.items() if p.wait() != 0}
    if bad:
        raise RuntimeError(f"jobs failed: {bad}")


def pack(zp, files, stored=False, base="/kaggle/working"):
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED,
                         allowZip64=True) as z:
        for f in files:
            z.write(f, os.path.relpath(f, base))
    return zp


def send_zip(zp, label="", chunk_mb=12, mode="single"):
    """Download `zp` to the user's machine from a Kaggle notebook.
    single: chunks are accumulated in the browser and saved as ONE zip (no .partNNN files).
    parts : legacy fallback, one browser download per chunk (rejoin with copy /b)."""
    from IPython.display import Javascript, display, clear_output
    base, size, cs = os.path.basename(zp), os.path.getsize(zp), chunk_mb * 10**6
    n = max(1, (size + cs - 1) // cs)
    with open(zp, "rb") as f:
        for i in range(n):
            b64 = base64.b64encode(f.read(cs)).decode()
            last = i == n - 1
            if mode == "single":
                js = f"""
                window.__fh = window.__fh || {{}};
                (window.__fh['{base}'] = window.__fh['{base}'] || []).push(Uint8Array.from(atob('{b64}'), c => c.charCodeAt(0)));
                if ({str(last).lower()}) {{
                  const a = document.createElement('a');
                  a.href = URL.createObjectURL(new Blob(window.__fh['{base}'], {{type: 'application/zip'}}));
                  a.download = '{base}';
                  document.body.appendChild(a); a.click(); a.remove();
                  delete window.__fh['{base}'];
                }}"""
            else:
                js = f"""
                const u = Uint8Array.from(atob('{b64}'), c => c.charCodeAt(0));
                const a = document.createElement('a');
                a.href = URL.createObjectURL(new Blob([u]));
                a.download = '{base}.part{i:03d}';
                document.body.appendChild(a); a.click(); a.remove();"""
            display(Javascript(js))
            time.sleep(4 if mode == "single" else 6)
            clear_output(wait=True)
            print(f"[{label}] {base}: sent {i + 1}/{n} chunks ({size / 1e6:.0f} MB)")
    print(f"[{label}] DONE {base}" + ("" if mode == "single" else f" -> Windows: copy /b {base}.part* {base}"))