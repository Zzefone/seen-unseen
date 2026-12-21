"""Train one of the planned experiments (docs/plan.md 2.1 / 2.2) with Ultralytics YOLO.

    python scripts/train.py E1                       # baseline, full settings
    python scripts/train.py E2 --batch 32 --device 0
    python scripts/train.py E1 --smoke               # 1 epoch, small images: checks the pipeline only
    python scripts/train.py E1 --resume              # continue an interrupted run
    python scripts/train.py --list

Run `python scripts/build_dataset.py` first. Outputs go to runs/<experiment>/ (git-ignored);
a short summary (final metrics, time) is appended to results/train_summary.csv.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "yolo"
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache" / "ultralytics"))

NO_AUG = dict(mosaic=0.0, mixup=0.0, copy_paste=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, degrees=0.0,
              translate=0.0, scale=0.0, shear=0.0, perspective=0.0, fliplr=0.0, erasing=0.0)

# id: (description, model size, pretrained, data yaml, extra Ultralytics arguments)
EXPERIMENTS = {
    "E1": ("baseline: n, COCO-pretrained, 100% data", "n", True, "seen14.yaml", {}),
    "E2": ("model size: s, COCO-pretrained, 100% data", "s", True, "seen14.yaml", {}),
    "E3": ("from scratch: n, 100% data", "n", False, "seen14.yaml", {}),
    "E4": ("data size: n, COCO-pretrained, 25% data", "n", True, "seen14_frac25.yaml", {}),
    "E5": ("data size: n, COCO-pretrained, 50% data", "n", True, "seen14_frac50.yaml", {}),
    "E6": ("augmentation off: n, COCO-pretrained, 100% data", "n", True, "seen14.yaml", NO_AUG),
    "E8": ("from scratch: s, 100% data", "s", False, "seen14.yaml", {}),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exp", nargs="?", choices=list(EXPERIMENTS))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--family", default="yolo26", choices=["yolo26", "yolo11"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=float, default=16, help="images per batch; -1 = auto, 0.7 = 70%% of GPU memory")
    ap.add_argument("--device", default=None, help="0, 0,1, cpu ... (default: Ultralytics picks)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", help="run name (default: experiment id)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="1 epoch at 320 px on CPU-friendly settings")
    a = ap.parse_args()

    if a.list or not a.exp:
        for k, (desc, *_ ) in EXPERIMENTS.items():
            print(f"{k}: {desc}")
        return

    from ultralytics import YOLO

    desc, size, pretrained, data, extra = EXPERIMENTS[a.exp]
    name = a.name or (f"{a.exp}_smoke" if a.smoke else a.exp)
    run_dir = ROOT / "runs" / name
    if a.resume:
        model = YOLO(run_dir / "weights" / "last.pt")
        model.train(resume=True)
        return

    weights_dir = ROOT / ".cache" / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    arch = f"{a.family}{size}"
    model = YOLO(str(weights_dir / f"{arch}.pt") if pretrained else f"{arch}.yaml")
    args = dict(data=str(DATA / data), epochs=a.epochs, imgsz=a.imgsz,
                batch=int(a.batch) if a.batch >= 1 or a.batch == -1 else a.batch,
                workers=a.workers, patience=a.patience, seed=a.seed, deterministic=False,
                project=str(ROOT / "runs"), name=name, exist_ok=True, pretrained=pretrained, plots=True)
    if a.device is not None:
        args["device"] = a.device
    if a.smoke:
        args.update(epochs=1, imgsz=320, batch=8, workers=2, plots=False)
    args.update(extra)

    print(f"{a.exp}: {desc} | {arch} | {args}")
    t0 = time.time()
    model.train(**args)
    minutes = (time.time() - t0) / 60

    if a.smoke:  # pipeline check only: do not log as a result
        print(f"smoke run done in {minutes:.1f} min -> {run_dir}")
        return
    m = model.metrics if hasattr(model, "metrics") else None
    box = getattr(m, "box", None)
    row = {"date": datetime.now().isoformat(timespec="minutes"), "run": name, "exp": a.exp, "arch": arch,
           "pretrained": pretrained, "data": data, "epochs": args["epochs"], "imgsz": args["imgsz"],
           "minutes": round(minutes, 1),
           "val_mAP50": round(float(box.map50), 4) if box else "", "val_mAP50_95": round(float(box.map), 4) if box else ""}
    out = ROOT / "results" / "train_summary.csv"
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"done in {minutes:.1f} min -> {run_dir}; summary appended to {out}")


if __name__ == "__main__":
    sys.exit(main())
