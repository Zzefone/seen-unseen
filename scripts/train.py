"""Train one of the planned experiments (docs/plan.md 2.1 / 2.2) with Ultralytics YOLO.

    python scripts/train.py E1                       # baseline, full settings
    python scripts/train.py E2 --batch 32 --device 0
    python scripts/train.py E1 --smoke               # 1 epoch, small images: checks the pipeline only
    python scripts/train.py E1 --resume              # continue an interrupted run (also automatic)
    python scripts/train.py --list

Run `python scripts/build_dataset.py` first. Outputs go to runs/<experiment>/ (git-ignored);
a short summary (best val metrics, time) is appended to results/train_summary.csv.

Preemption-safe (Albator's preemptable partition): if runs/<experiment>/weights/last.pt exists the
same command resumes it, so a requeued job just runs again. After each save an atomic copy
(last_good.pt, best_good.pt) is kept in case the job was killed while Ultralytics was writing.
A finished run leaves runs/<experiment>/DONE and is not trained again.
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
    wdir = run_dir / "weights"
    arch = f"{a.family}{size}"

    if (run_dir / "DONE").exists() and not a.smoke:
        print(f"{name} already finished ({run_dir / 'DONE'}); delete that file to train again")
        return

    # Resume automatically when a checkpoint exists: on Albator a preempted job is requeued and simply
    # runs the same command again (`#SBATCH --requeue`).
    state = None if a.smoke else checkpoint_state(wdir)
    t0 = time.time()
    if state == "finished":
        print(f"{name}: training had finished before the job stopped; writing the summary only")
        model = None
    elif state is not None:
        print(f"{name}: resuming from {wdir / 'last.pt'} (epoch {state + 1} done)")
        model = YOLO(str(wdir / "last.pt"))
        model.add_callback("on_model_save", backup_checkpoints)
        over = {"resume": True, "workers": a.workers}
        if a.device is not None:
            over["device"] = a.device
        model.train(**over)
    else:
        if a.resume:
            sys.exit(f"nothing to resume: no checkpoint in {wdir}")
        weights_dir = ROOT / ".cache" / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)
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
        if not a.smoke:
            model.add_callback("on_model_save", backup_checkpoints)
        model.train(**args)
    minutes = (time.time() - t0) / 60

    if a.smoke:  # pipeline check only: do not log as a result
        print(f"smoke run done in {minutes:.1f} min -> {run_dir}")
        return
    restore_if_corrupt(wdir / "best.pt", wdir / "best_good.pt")
    write_summary(run_dir, name, a.exp, arch, pretrained, data, minutes)
    (run_dir / "DONE").write_text(datetime.now().isoformat(timespec="minutes") + "\n")


# ---------------------------------------------------------------- checkpoints (preemption-safe)
def _epoch(path: Path):
    """Epoch stored in an Ultralytics checkpoint (-1 = finished, optimizer stripped); None if unreadable."""
    import torch
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        return int(ck.get("epoch", -1))
    except Exception:
        return None


def _copy_atomic(src: Path, dst: Path) -> None:
    tmp = dst.with_name(f".{dst.name}.tmp")
    tmp.write_bytes(src.read_bytes())
    os.replace(tmp, dst)


def backup_checkpoints(trainer) -> None:
    """Ultralytics overwrites last.pt / best.pt in place, so a kill during the write leaves a broken
    file. After each successful save, keep an atomic copy to fall back on."""
    _copy_atomic(trainer.last, trainer.wdir / "last_good.pt")
    if trainer.best.exists() and trainer.best_fitness == trainer.fitness:
        _copy_atomic(trainer.best, trainer.wdir / "best_good.pt")


def restore_if_corrupt(path: Path, backup: Path) -> None:
    if path.exists() and _epoch(path) is None and backup.exists() and _epoch(backup) is not None:
        print(f"{path.name} unreadable, restoring {backup.name}")
        _copy_atomic(backup, path)


def checkpoint_state(wdir: Path):
    """None = no checkpoint (fresh start), "finished", or the last completed epoch (0-based)."""
    last = wdir / "last.pt"
    if not last.exists():
        return None
    restore_if_corrupt(last, wdir / "last_good.pt")
    ep = _epoch(last)
    if ep is None:
        sys.exit(f"{last} is unreadable and there is no usable last_good.pt; delete {wdir.parent} to restart")
    return "finished" if ep == -1 else ep


def write_summary(run_dir: Path, name, exp, arch, pretrained, data, minutes) -> None:
    import pandas as pd
    res = run_dir / "results.csv"
    r = pd.read_csv(res) if res.exists() else pd.DataFrame()
    r.columns = [c.strip() for c in r.columns]
    best = r.loc[r["metrics/mAP50-95(B)"].idxmax()] if "metrics/mAP50-95(B)" in r else None
    row = {"date": datetime.now().isoformat(timespec="minutes"), "run": name, "exp": exp, "arch": arch,
           "pretrained": pretrained, "data": data, "epochs_done": len(r),
           "best_epoch": int(best["epoch"]) if best is not None else "",
           "val_mAP50": round(float(best["metrics/mAP50(B)"]), 4) if best is not None else "",
           "val_mAP50_95": round(float(best["metrics/mAP50-95(B)"]), 4) if best is not None else "",
           "train_hours": round(float(r["time"].iloc[-1]) / 3600, 2) if "time" in r and len(r) else "",
           "last_job_minutes": round(minutes, 1)}
    out = ROOT / "results" / "train_summary.csv"
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"{name} finished -> {run_dir}; summary appended to {out}")


if __name__ == "__main__":
    sys.exit(main())
