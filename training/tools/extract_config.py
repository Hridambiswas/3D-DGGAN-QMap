"""
Recover the exact configuration of a training run from the settings lines
train.py prints at the top of every launch, so the published configurations
are the ones that ran rather than ones retyped by hand.

    python extract_config.py ../../results/r2/liver_adam/train.log > ../configs/r2_liver_adam.json
"""
import json
import re
import sys


def parse(log_path):
    lines = open(log_path, encoding="utf-8", errors="replace").read().splitlines()
    cfg, launches = {}, 0
    for ln in lines:
        if "] start organ=" in ln:
            launches += 1
            m = re.search(r"organ=(\w+) device=(\w+) \((.*?)\)", ln)
            if m and launches == 1:
                cfg.update(organ=m.group(1), device=m.group(2), gpu=m.group(3))
        elif ln.startswith("data: ") and launches == 1:
            m = re.match(r"data: (\S+)\s+(\d+) volumes\s+(\d+) steps/epoch", ln)
            if m:
                cfg.update(data_dir=m.group(1), volumes=int(m.group(2)), steps_per_epoch=int(m.group(3)))
        elif launches == 1 and re.match(r"^(arch|alpha)=", ln):
            for k, v in re.findall(r"(\w+)=([^\s()]+)", ln):
                try:
                    v = float(v) if "." in v or "e-" in v else int(v)
                except ValueError:
                    pass
                cfg[k] = v
        elif ln.startswith("validation: ") and launches == 1:
            m = re.search(r"(\d+) held-out volumes every (\d+) steps", ln)
            if m:
                cfg.update(val_volumes=int(m.group(1)), val_every=int(m.group(2)))
        elif ln.startswith("split: ") and launches == 1:
            m = re.search(r"training on (\d+) of (\d+)", ln)
            if m:
                cfg.update(trained_on=int(m.group(1)), available=int(m.group(2)))
    epochs = [int(m.group(1)) for m in re.finditer(r"ep \d+/(\d+) step", "\n".join(lines))]
    if epochs:
        cfg["epochs"] = epochs[-1]
    cfg["launches"] = launches
    cfg.setdefault("slice_axis", 0)
    cfg.setdefault("optim", "rmsprop")
    return cfg


if __name__ == "__main__":
    print(json.dumps(parse(sys.argv[1]), indent=1))
