"""Manual audit of "false positives" on unverified images (docs/plan.md 3.1, item 4).

    python scripts/audit.py export runs/E1/weights/best.pt            # top 100 detections -> sheets + CSV
    python scripts/audit.py export runs/E1/weights/best.pt --n 60
    python scripts/audit.py summarize E1                               # after the verdict column is filled

`export` takes the T3-pool images (Open Images val + test images with no box and no image-level label of our
classes, scripts/t3_build.py), keeps detections with conf >= tau (results/eval/<run>/threshold.json), and
writes the N most confident ones to results/eval/<run>/audit/:
    audit.csv          one row per detection; fill `verdict` with one of
                         true_fp        nothing of that class there
                         missing_label  the object is there (Open Images just has no box / label for it)
                         unclear        cannot tell (too small, ambiguous object, ...)
    sheet_XX.jpg       contact sheets, 20 tiles each: the box (orange) with context, "#idx class conf"
Every tile is an Open Images image (CC BY 2.0, author and URL in audit.csv).

`summarize` counts the verdicts (overall and per class) and scales the pool's detection rate by the share of
true false positives: corrected rate = detections per image at tau x share of true_fp among the audited.
The audited detections are the most confident ones, so the share is an estimate for the top of the
confidence range, not necessarily for all detections; the summary says so.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402
from classes import CLASSES  # noqa: E402

VERDICTS = ["true_fp", "missing_label", "unclear"]
TILE, COLS, ROWS = 256, 5, 4
ORANGE = (244, 114, 48)


def tile(path: Path, r, idx: int, font) -> Image.Image:
    im = Image.open(path).convert("RGB")
    W, H = im.size
    x1, y1, x2, y2 = r.x1 * W, r.y1 * H, r.x2 * W, r.y2 * H
    bw, bh = x2 - x1, y2 - y1
    side = max(bw, bh) * 2.0 + 32  # square crop: the box plus the same again as context
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    cx1, cy1 = max(0, cx - side / 2), max(0, cy - side / 2)
    cx2, cy2 = min(W, cx1 + side), min(H, cy1 + side)
    crop = im.crop((int(cx1), int(cy1), int(cx2), int(cy2)))
    s = (TILE - 20) / max(crop.size)
    crop = crop.resize((max(1, round(crop.width * s)), max(1, round(crop.height * s))), Image.LANCZOS)
    out = Image.new("RGB", (TILE, TILE), (255, 255, 255))
    ox, oy = (TILE - crop.width) // 2, 20 + (TILE - 20 - crop.height) // 2
    out.paste(crop, (ox, oy))
    d = ImageDraw.Draw(out)
    d.rectangle([ox + (x1 - int(cx1)) * s, oy + (y1 - int(cy1)) * s, ox + (x2 - int(cx1)) * s,
                 oy + (y2 - int(cy1)) * s], outline=ORANGE, width=2)
    d.text((4, 3), f"#{idx} {CLASSES[int(r.cls)]} {r.conf:.2f}", fill=(25, 25, 25), font=font)
    return out


def export(a) -> None:
    name = a.name or ev.run_name(a.weights)
    res = ev.ROOT / "results" / "eval" / name
    thr = json.loads((res / "threshold.json").read_text())
    pr = ev.Predictor(a.weights, ev.ROOT / "runs" / "eval" / name, a.imgsz, a.device, a.batch, False)
    e = ev.t3_eval(pr, thr["tau"])
    det = e["det"]
    top = det[(det.in_pool == 1) & (det.conf >= thr["tau"])].sort_values("conf", ascending=False).head(a.n)
    top = top.reset_index(drop=True)
    sel = e["sel"].set_index("ImageID")
    out = res / "audit"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("sheet_*.jpg"):
        old.unlink()
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 13)
    except OSError:
        font = ImageFont.load_default()
    per = COLS * ROWS
    sheet = None
    for i, r in top.iterrows():
        if i % per == 0:
            sheet = Image.new("RGB", (COLS * TILE, ROWS * TILE), (255, 255, 255))
        sheet.paste(tile(ev.T3 / "images" / f"{r.image}.jpg", r, i, font), ((i % COLS) * TILE, (i % per // COLS) * TILE))
        if i % per == per - 1 or i == len(top) - 1:
            sheet.save(out / f"sheet_{i // per:02d}.jpg", quality=85)
    csv = top[["image", "cls", "conf", *ev.dm.BOX]].copy()
    csv.insert(0, "idx", range(len(csv)))
    csv["cls"] = csv.cls.map(lambda c: CLASSES[int(c)])
    csv["sheet"] = [f"sheet_{i // per:02d}.jpg" for i in range(len(csv))]
    for col in ("Author", "License", "OriginalLandingURL"):
        csv[col] = csv.image.map(sel[col]) if col in sel else ""
    csv["verdict"] = ""
    csv["note"] = ""
    dst = out / "audit.csv"
    if dst.exists() and not a.overwrite:
        old = pd.read_csv(dst, keep_default_na=False)
        if (old.verdict != "").any():
            sys.exit(f"{dst} already has verdicts; use --overwrite to replace it")
    csv.to_csv(dst, index=False, float_format="%.4f")
    pool = e["sel"].in_pool.sum()
    print(f"{len(csv)} detections (of {int(((det.in_pool == 1) & (det.conf >= thr['tau'])).sum())} at conf >= "
          f"{thr['tau']:.2f} on {pool} pool images) -> {out}")


def summarize(a) -> None:
    res = ev.ROOT / "results" / "eval" / a.name
    df = pd.read_csv(res / "audit" / "audit.csv", keep_default_na=False)
    bad = sorted(set(df.verdict) - set(VERDICTS) - {""})
    if bad:
        sys.exit(f"unknown verdicts {bad}; use one of {VERDICTS}")
    done = df[df.verdict != ""]
    if done.empty:
        sys.exit("no verdicts filled in yet")
    share = done.verdict.value_counts(normalize=True).reindex(VERDICTS, fill_value=0)
    by_cls = done.groupby("cls").verdict.value_counts().unstack(fill_value=0).reindex(columns=VERDICTS, fill_value=0)
    t3 = json.loads((res / "t3_summary.json").read_text())
    rate = t3["pool"]["dets_per_image"]
    out = {"n_audited": int(len(done)), "n_total": int(len(df)), "share": share.round(4).to_dict(),
           "pool_dets_per_image_at_tau": rate,
           "corrected_dets_per_image_true_fp": rate * float(share["true_fp"]),
           "corrected_range_if_unclear_all_fp": rate * float(share["true_fp"] + share["unclear"]),
           "note": "audited detections are the most confident ones in the pool; the true_fp share may differ "
                   "at lower confidence", "per_class": by_cls.to_dict(orient="index")}
    ev.jdump(out, res / "audit" / "audit_summary.json")
    print(json.dumps({k: v for k, v in out.items() if k != "per_class"}, indent=1))
    print(by_cls.to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("weights", type=Path)
    e.add_argument("--name")
    e.add_argument("--n", type=int, default=100)
    e.add_argument("--imgsz", type=int)
    e.add_argument("--device", default=None)
    e.add_argument("--batch", type=int, default=16)
    e.add_argument("--overwrite", action="store_true", help="replace an audit.csv that has verdicts")
    s = sub.add_parser("summarize")
    s.add_argument("name", help="run name, e.g. E1")
    a = ap.parse_args()
    export(a) if a.cmd == "export" else summarize(a)


if __name__ == "__main__":
    main()
