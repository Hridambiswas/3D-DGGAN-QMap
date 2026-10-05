"""
Pre-flight check: is this machine ready to train?

Checks Python, PyTorch, the GPU, that the datasets arrived intact, that the
networks build, and that the published weights in ../weights load. Prints
PASS/FAIL per item. Run it after INSTALL.bat, or any time:

    ..\\.venv\\Scripts\\python.exe check_environment.py
"""
import glob
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "model"))

# expected volume counts, as built by data/scripts/preprocess_v2.py
EXPECTED = {("liver", "train"): 783, ("liver", "val"): 83,
            ("spine", "train"): 1019, ("spine", "val"): 117,
            ("brain", "train"): 105, ("brain", "val"): 11,
            ("brain_mri_hcp", "all"): 10}
VOLUME_BYTES = 8388736          # float32 128^3 + .npy header

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:30s} {detail}")


print(f"\npackage root: {ROOT}\n")
v = sys.version_info
check("python >= 3.10", v >= (3, 10), sys.version.split()[0])

try:
    import numpy as np
    check("numpy", True, np.__version__)
except ImportError:
    check("numpy", False, "pip install -r requirements.txt")

try:
    import torch
    check("pytorch", True, torch.__version__)
    cuda = torch.cuda.is_available()
    if cuda:
        p = torch.cuda.get_device_properties(0)
        check("CUDA GPU", True, f"{p.name}, {p.total_memory / 2**30:.1f} GB")
    else:
        check("CUDA GPU", False,
              "none visible - training would run on CPU (days). "
              "Reinstall torch with INSTALL.bat if the PC has an NVIDIA GPU.")
except ImportError:
    torch = None
    check("pytorch", False, "run INSTALL.bat")

for (organ, split), n_exp in EXPECTED.items():
    files = glob.glob(os.path.join(ROOT, "data", organ, split, "*.npy"))
    bad = [f for f in files if os.path.getsize(f) != VOLUME_BYTES]
    check(f"data {organ}/{split}"[:30],len(files) == n_exp and not bad,
          f"{len(files)}/{n_exp} volumes" + (f", {len(bad)} wrong size" if bad else ""))

if torch is not None:
    try:
        from dggan3d import build, load_generator
        nets = build("liver")
        n = [sum(p.numel() for p in m.parameters()) / 1e6 for m in nets]
        check("networks build", True,
              "G {:.1f}M  E {:.1f}M  D_vol {:.1f}M  D_slab {:.1f}M  D_slice {:.1f}M params".format(*n))
    except Exception as e:
        check("networks build", False, f"{type(e).__name__}: {e}")

    for ck in sorted(glob.glob(os.path.join(ROOT, "weights", "*.pt"))):
        name = os.path.basename(ck)[:-3]
        try:
            _, _, meta = load_generator(ck)
            check(f"weights {name}"[:30], True,
                  f"{meta.get('arch', 'dggan')}, epoch {meta['epoch'] + 1}, step {meta['step']}")
        except Exception as e:
            check(f"weights {name}"[:30], False, f"{type(e).__name__}: {e}")

print()
if fails:
    print(f"{fails} check(s) FAILED - fix these before training.")
else:
    print("ALL CHECKS PASSED - next: training\\SMOKE_TEST.bat")
sys.exit(1 if fails else 0)
