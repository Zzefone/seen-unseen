"""Build the Open Images part of the dataset (our classes 0-5).

    python scripts/oi_build.py select                  # choose images, ~5 min (reads ~5 GB of CSVs)
    python scripts/oi_build.py download                # fetch all chosen images (resumable)
    python scripts/oi_build.py download --limit 50     # smoke test: 50 images per split
    python scripts/oi_build.py status

`select` writes
    data/openimages/selection.csv  one row per image: id, OI subset, our split, rotation, attribution
    data/openimages/boxes.csv      boxes of our classes (normalised to the file as stored on S3)
Rules (docs/plan.md 1.2, 1.3, 3.1):
  * train + val pool from the Open Images train subset, at most CAP images per class (rarest class
    first); split 90/10 by a hash of the image id.
  * test = Open Images validation + test subsets, every image with a box of our classes.
  * an image is dropped if any box of our classes is IsGroupOf=1 or IsDepiction=1 (such boxes cannot
    be ignored in YOLO training, and dropping only the box would leave an unlabelled object).
  * Glasses and Sunglasses merge into "glasses"; duplicate boxes (IoU > 0.5) are removed.
  * test images keep a list of our classes with a verified positive image-level label but no box
    (`pos_no_box`), so that evaluation can ignore detections of those classes (plan 3.1).

`download` fetches each image from the Open Images S3 bucket, rotates it upright using the
`Rotation` column (boxes are given for the file as stored, checked visually on 4 rotated validation
images), resizes it to a long side of at most MAX_SIDE px and writes
    data/openimages/images/<id>.jpg
    data/openimages/labels/<id>.txt   (YOLO format, class ids from scripts/classes.py)
"""
from __future__ import annotations

import argparse
import hashlib
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oi_common as oi  # noqa: E402
from classes import CLASS_ID, OI_CLASSES, OI_TO_OURS  # noqa: E402

OI_DIR = oi.ROOT / "data" / "openimages"
IMG_DIR = OI_DIR / "images"
LBL_DIR = OI_DIR / "labels"
SEL_CSV = OI_DIR / "selection.csv"
BOX_CSV = OI_DIR / "boxes.csv"
S3 = "https://open-images-dataset.s3.amazonaws.com/{subset}/{id}.jpg"
CAP = 1500
MAX_SIDE = 1024
SEED = 0
BOX_COLS = ["ImageID", "LabelName", "XMin", "XMax", "YMin", "YMax", "IsOccluded", "IsTruncated",
            "IsGroupOf", "IsDepiction"]
META_COLS = ["ImageID", "OriginalURL", "OriginalLandingURL", "License", "Author", "Rotation"]


def split_of(image_id: str) -> str:
    h = int(hashlib.md5(f"{SEED}:{image_id}".encode()).hexdigest(), 16) % 10
    return "val" if h == 0 else "train"


# ---------------------------------------------------------------- select
def read_boxes(key: str, mid2ours: dict[str, str]) -> pd.DataFrame:
    parts = []
    for chunk in pd.read_csv(oi.download(key), usecols=BOX_COLS, chunksize=2_000_000):
        parts.append(chunk[chunk.LabelName.isin(mid2ours)])
    b = pd.concat(parts, ignore_index=True)
    b["cls"] = b.LabelName.map(mid2ours)
    return b.drop(columns="LabelName")


def clean(b: pd.DataFrame, subset: str) -> pd.DataFrame:
    """Drop images with group/depiction boxes; dedupe merged-class boxes."""
    bad = b[(b.IsGroupOf == 1) | (b.IsDepiction == 1)].ImageID.unique()
    print(f"  {subset}: {b.ImageID.nunique():,} images with our classes, "
          f"{len(bad):,} dropped for IsGroupOf/IsDepiction boxes")
    b = b[~b.ImageID.isin(bad)].drop(columns=["IsGroupOf", "IsDepiction"])
    return dedupe(b)


def dedupe(b: pd.DataFrame, thr: float = 0.5) -> pd.DataFrame:
    """Remove boxes of the same class in the same image overlapping with IoU > thr (Glasses+Sunglasses)."""
    keep = np.ones(len(b), bool)
    b = b.reset_index(drop=True)
    multi = b.groupby(["ImageID", "cls"]).filter(lambda g: len(g) > 1) if len(b) else b
    for _, g in multi.groupby(["ImageID", "cls"]):
        idx = g.index.to_numpy()
        xy = g[["XMin", "YMin", "XMax", "YMax"]].to_numpy()
        for i in range(len(idx)):
            if not keep[idx[i]]:
                continue
            for j in range(i + 1, len(idx)):
                if keep[idx[j]] and iou(xy[i], xy[j]) > thr:
                    keep[idx[j]] = False
    print(f"    removed {int((~keep).sum()):,} duplicate boxes")
    return b[keep]


def iou(a, b) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def pick(b: pd.DataFrame, cap: int) -> set[str]:
    pool = b.groupby("cls").ImageID.unique()
    chosen: set[str] = set()
    for cls in sorted(pool.index, key=lambda c: len(pool[c])):
        cand = pd.Series(sorted(pool[cls]))
        have = cand.isin(chosen)
        need = max(cap - int(have.sum()), 0)
        chosen.update(cand[~have].sample(n=min(need, int((~have).sum())), random_state=SEED))
    return chosen


def read_meta(keys: list[str], ids: set[str]) -> pd.DataFrame:
    parts = []
    for key in keys:
        for chunk in pd.read_csv(oi.download(key), usecols=META_COLS, chunksize=1_000_000):
            parts.append(chunk[chunk.ImageID.isin(ids)])
    return pd.concat(parts).drop_duplicates("ImageID").set_index("ImageID")


def pos_without_box(boxes: pd.DataFrame, mid2ours: dict[str, str]) -> pd.Series:
    """Per test image: our classes with a verified positive image-level label but no box."""
    out = {}
    for key in ("labels_val", "labels_test"):
        lab = pd.read_csv(oi.download(key))
        lab = lab[(lab.Confidence > 0.5) & lab.LabelName.isin(mid2ours)]
        lab["cls"] = lab.LabelName.map(mid2ours)
        for img, g in lab.groupby("ImageID"):
            out.setdefault(img, set()).update(g.cls)
    boxed = boxes.groupby("ImageID").cls.agg(set)
    return pd.Series({i: ";".join(sorted(c - boxed.get(i, set()))) for i, c in out.items()})


def select(cap: int = CAP) -> None:
    mid2name = oi.load_classes()
    mid2ours = {m: OI_TO_OURS[n] for m, n in mid2name.items() if n in OI_TO_OURS}

    print("train subset")
    tb = clean(read_boxes("bbox_train", mid2ours), "train")
    chosen = pick(tb, cap)
    tb = tb[tb.ImageID.isin(chosen)]
    train = pd.DataFrame({"ImageID": sorted(chosen), "subset": "train"})
    train["split"] = train.ImageID.map(split_of)

    print("validation + test subsets")
    vt = []
    for key, subset in (("bbox_val", "validation"), ("bbox_test", "test")):
        b = clean(read_boxes(key, mid2ours), subset)
        b["subset"] = subset
        vt.append(b)
    vb = pd.concat(vt)
    test = vb.drop_duplicates("ImageID")[["ImageID", "subset"]].assign(split="test")
    vb = vb.drop(columns="subset")

    sel = pd.concat([train, test], ignore_index=True)
    print("reading image metadata (rotation, license, author)")
    meta = read_meta(["images_train", "images_val", "images_test"], set(sel.ImageID))
    sel = sel.join(meta, on="ImageID")
    sel["Rotation"] = sel.Rotation.fillna(0).astype(int)
    pnb = pos_without_box(vb, mid2ours)
    sel["pos_no_box"] = sel.ImageID.map(pnb).where(sel.split == "test", "").fillna("")

    boxes = pd.concat([tb, vb], ignore_index=True)
    OI_DIR.mkdir(parents=True, exist_ok=True)
    sel.to_csv(SEL_CSV, index=False)
    boxes.to_csv(BOX_CSV, index=False, float_format="%.6f")
    print(f"\nselected {len(sel):,} images, {len(boxes):,} boxes -> {SEL_CSV}")
    t = boxes.merge(sel[["ImageID", "split"]]).groupby(["cls", "split"]).ImageID.nunique().unstack(fill_value=0)
    print(t.loc[[c for c in OI_CLASSES if c in t.index]].to_string())
    print(f"test images with a positive label but no box for some class: {(sel.pos_no_box != '').sum():,}")


# ---------------------------------------------------------------- download
def rotate_boxes(b: pd.DataFrame, rot: int) -> pd.DataFrame:
    """Boxes (normalised, file frame) after rotating the image `rot` degrees counter-clockwise."""
    x1, x2, y1, y2 = b.XMin, b.XMax, b.YMin, b.YMax
    if rot == 90:      # (x, y) -> (y, 1 - x)
        x1, x2, y1, y2 = y1, y2, 1 - x2, 1 - x1
    elif rot == 180:   # (x, y) -> (1 - x, 1 - y)
        x1, x2, y1, y2 = 1 - x2, 1 - x1, 1 - y2, 1 - y1
    elif rot == 270:   # (x, y) -> (1 - y, x)
        x1, x2, y1, y2 = 1 - y2, 1 - y1, x1, x2
    return pd.DataFrame({"cls": b.cls.values, "x1": np.asarray(x1), "x2": np.asarray(x2),
                         "y1": np.asarray(y1), "y2": np.asarray(y2)})


def get_upright(row, session: requests.Session) -> Image.Image | str:
    """Download one image (row: ImageID, subset, Rotation), rotate it upright and shrink it to MAX_SIDE.

    Returns the image, or "missing" / "failed". Also used by scripts/t3_build.py.
    """
    for attempt in range(3):
        try:
            r = session.get(S3.format(subset=row.subset, id=row.ImageID), timeout=30)
            if r.status_code == 404:
                return "missing"
            r.raise_for_status()
            break
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))
    else:
        return "failed"
    im = Image.open(io.BytesIO(r.content)).convert("RGB")
    rot = int(row.Rotation)
    if rot in (90, 180, 270):
        im = im.rotate(rot, expand=True)
    w, h = im.size
    s = MAX_SIDE / max(w, h)
    if s < 1:
        im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
    return im


def fetch(row, b: pd.DataFrame, session: requests.Session) -> str:
    name = row.ImageID
    if (LBL_DIR / f"{name}.txt").exists():
        return "skip"
    im = get_upright(row, session)
    if isinstance(im, str):
        return im
    rot = int(row.Rotation)
    rb = rotate_boxes(b, rot)
    lines = [f"{CLASS_ID[r.cls]} {(r.x1 + r.x2) / 2:.6f} {(r.y1 + r.y2) / 2:.6f} {r.x2 - r.x1:.6f} {r.y2 - r.y1:.6f}"
             for r in rb.itertuples()]
    im.save(IMG_DIR / f"{name}.jpg", quality=92)
    lbl = LBL_DIR / f"{name}.txt"  # label last = done marker; atomic, as a job can be killed any time
    lbl.with_suffix(".part").write_text("\n".join(lines) + "\n")
    lbl.with_suffix(".part").replace(lbl)
    return "ok"


def download(limit: int | None, workers: int, splits: list[str]) -> None:
    sel = pd.read_csv(SEL_CSV)
    sel = sel[sel.split.isin(splits)]
    if limit:  # smoke test; keep the test images with pos_no_box so that evaluation's ignore rule is exercised
        pnb = sel.pos_no_box.fillna("") != ""
        sel = pd.concat([sel.groupby("split").head(limit), sel[pnb]]).drop_duplicates("ImageID")
    boxes = pd.read_csv(BOX_CSV).groupby("ImageID")
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    LBL_DIR.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    t0 = time.time()
    with requests.Session() as s, ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(fetch, row, boxes.get_group(row.ImageID), s) for row in sel.itertuples()]
        for i, f in enumerate(as_completed(futs), 1):
            res = f.result()
            counts[res] = counts.get(res, 0) + 1
            if i % 500 == 0 or i == len(futs):
                print(f"  {i:,}/{len(futs):,} {counts} {time.time() - t0:.0f} s", flush=True)


def status() -> None:
    sel = pd.read_csv(SEL_CSV)
    have = {p.stem for p in LBL_DIR.glob("*.txt")} if LBL_DIR.exists() else set()
    print(sel.assign(done=sel.ImageID.isin(have)).groupby("split").done.agg(["sum", "size"]).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--cap", type=int, default=CAP)
    d = sub.add_parser("download")
    d.add_argument("--limit", type=int, help="at most N images per split (smoke test)")
    d.add_argument("--workers", type=int, default=16)
    d.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    sub.add_parser("status")
    a = ap.parse_args()
    if a.cmd == "select":
        select(a.cap)
    elif a.cmd == "download":
        download(a.limit, a.workers, a.splits)
    else:
        status()


if __name__ == "__main__":
    main()
