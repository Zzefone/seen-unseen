"""Build the Objects365 part of the dataset: choose images, then pull them out of the image patches.

Two steps (run `select` once, then `extract` on one machine or as parallel cluster jobs):

    python scripts/o365_build.py select
    python scripts/o365_build.py extract --patches 0-50          # everything, one patch at a time
    python scripts/o365_build.py extract --patches 0-9           # or split across jobs
    python scripts/o365_build.py status

`select` reads the annotation parquet files (HuggingFace jxu124/objects365, downloaded by
scripts/o365_class_stats.py if missing) and writes
    data/objects365/selection.csv   one row per chosen image (patch, split, size)
    data/objects365/boxes.csv       every box of our 13 mapped classes on those images
Selection rule: for each new class, images with at least one box of that class whose shorter side
is >= MIN_SIDE px; at most CAP images per class (rarest class first, so shared images count once).
All boxes of mapped classes on a chosen image are kept, whatever their size, so that no labelled
object is left unboxed. Split by image: 80% train, 10% val, 10% test.

`extract` streams each patchN.tar.gz from the HuggingFace mirror (guozonghao96/objects365, ~3.8 GB
each), keeps only the chosen images, resizes them to a long side of at most MAX_SIDE px, and writes
    data/objects365/images/<name>.jpg
    data/objects365/labels/<name>.txt   (YOLO format, class ids from scripts/classes.py)
The tar file is never stored on disk. A finished patch leaves data/objects365/done/patchN, so a job
that is stopped can be restarted with the same command.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import sys
import tarfile
import time
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classes import CLASS_ID, O365_NEW_CLASSES, O365_TO_OURS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
O365_DIR = ROOT / "data" / "objects365"
ANN_DIR = O365_DIR / "annotations"
IMG_DIR = O365_DIR / "images"
LBL_DIR = O365_DIR / "labels"
DONE_DIR = O365_DIR / "done"
SEL_CSV = O365_DIR / "selection.csv"
BOX_CSV = O365_DIR / "boxes.csv"

IMAGES_URL = os.environ.get(
    "O365_IMAGES_URL", "https://huggingface.co/datasets/guozonghao96/objects365/resolve/main/{patch}.tar.gz")
MISSING_PATCHES = {"patch47"}  # not in the HuggingFace mirror
CAP = 1500
MIN_SIDE = 32
MAX_SIDE = 1024
SEED = 0


def split_of(name: str) -> str:
    """Deterministic 80/10/10 split from a hash of the image name (same on every machine)."""
    h = int(hashlib.md5(f"{SEED}:{name}".encode()).hexdigest(), 16) % 100
    return "train" if h < 80 else ("val" if h < 90 else "test")


# ---------------------------------------------------------------- select
def select(cap: int = CAP, min_side: int = MIN_SIDE) -> None:
    paths = sorted(ANN_DIR.glob("train-*.parquet"))
    if not paths:
        import o365_class_stats
        paths = o365_class_stats.download_annotations()

    rows, images = [], []
    for path in paths:  # one file at a time to stay within memory
        d = pd.read_parquet(path, columns=["image_path", "image_info", "anns_info"])
        for img, info, anns in zip(d.image_path, d.image_info, d.anns_info):
            patch = img.split("/")[2]
            if patch in MISSING_PATCHES:
                continue
            w, h = info["width"], info["height"]
            mine = [a for a in anns if a["category"] in O365_TO_OURS]
            if not any(O365_TO_OURS[a["category"]] in O365_NEW_CLASSES for a in mine):
                continue
            images.append((img, patch, w, h))
            for a in mine:
                x1, y1, x2, y2 = a["bbox"]
                rows.append((img, O365_TO_OURS[a["category"]], x1, y1, x2, y2,
                             min(x2 - x1, y2 - y1), a["iscrowd"]))
        print(f"  {path.name}: {len(images):,} candidate images so far", flush=True)
        del d

    boxes = pd.DataFrame(rows, columns=["image_path", "cls", "x1", "y1", "x2", "y2", "min_side", "crowd"])
    imgs = pd.DataFrame(images, columns=["image_path", "patch", "width", "height"]).set_index("image_path")

    # rarest class first, so images already chosen for a rare class count towards the others
    big = boxes[(boxes.min_side >= min_side) & boxes.cls.isin(O365_NEW_CLASSES)]
    pool = big.groupby("cls").image_path.unique()
    chosen: set[str] = set()
    report = []
    for cls in sorted(pool.index, key=lambda c: len(pool[c])):
        cand = pd.Series(sorted(pool[cls]))
        have = cand.isin(chosen)
        need = max(cap - int(have.sum()), 0)
        extra = cand[~have].sample(n=min(need, int((~have).sum())), random_state=SEED)
        chosen.update(extra)
        report.append((cls, len(cand), int(have.sum()) + len(extra)))

    sel = imgs.loc[sorted(chosen)].reset_index()
    sel["name"] = sel.image_path.str.rsplit("/", n=1).str[-1].str.removesuffix(".jpg")
    sel["split"] = sel.name.map(split_of)
    out_boxes = boxes[boxes.image_path.isin(chosen)].drop(columns="min_side")
    O365_DIR.mkdir(parents=True, exist_ok=True)
    sel.to_csv(SEL_CSV, index=False)
    out_boxes.to_csv(BOX_CSV, index=False, float_format="%.2f")

    print(f"\nselected {len(sel):,} images, {len(out_boxes):,} boxes -> {SEL_CSV}")
    print("class      candidates(>=%dpx)  chosen" % min_side)
    for cls, n, k in sorted(report, key=lambda r: CLASS_ID[r[0]]):
        print(f"  {cls:10s} {n:>10,}  {k:>8,}")
    per_cls = out_boxes.merge(sel[["image_path", "split"]]).groupby(["cls", "split"]).image_path.nunique()
    print("\nimages per class and split (any box size):")
    t = per_cls.unstack(fill_value=0)
    print(t.loc[sorted(t.index, key=CLASS_ID.get)].to_string())


# ---------------------------------------------------------------- extract
def parse_patches(spec: str) -> list[str]:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return [f"patch{i}" for i in out]


def yolo_lines(b: pd.DataFrame, w: int, h: int) -> list[str]:
    lines = []
    for r in b.itertuples():
        x1, x2 = sorted((min(max(r.x1, 0), w), min(max(r.x2, 0), w)))
        y1, y2 = sorted((min(max(r.y1, 0), h), min(max(r.y2, 0), h)))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        lines.append(f"{CLASS_ID[r.cls]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                     f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return lines


def extract_patch(patch: str, sel: pd.DataFrame, boxes: pd.DataFrame, retries: int = 3) -> int:
    want = sel[sel.patch == patch].set_index("name")
    if want.empty or (DONE_DIR / patch).exists():
        return 0
    todo = {n for n in want.index if not (LBL_DIR / f"{n}.txt").exists()}
    url = IMAGES_URL.format(patch=patch)
    for attempt in range(1, retries + 1):
        try:
            n = 0
            t0 = time.time()
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                r.raw.decode_content = True
                with tarfile.open(fileobj=r.raw, mode="r|gz") as tf:
                    for m in tf:
                        name = Path(m.name).stem
                        if name not in todo:
                            continue
                        data = tf.extractfile(m).read()
                        save_image(name, data, want.loc[name], boxes.get_group(want.loc[name, "image_path"]))
                        todo.discard(name)
                        n += 1
                        if not todo:
                            break  # stop reading the rest of the tar early
            print(f"  {patch}: {n} images in {time.time() - t0:.0f} s"
                  + (f", {len(todo)} not found in the tar" if todo else ""), flush=True)
            DONE_DIR.mkdir(parents=True, exist_ok=True)
            (DONE_DIR / patch).write_text(f"{n} extracted, {len(todo)} missing\n")
            return n
        except (requests.RequestException, tarfile.TarError, OSError, EOFError) as e:
            print(f"  {patch}: attempt {attempt} failed: {e!r}", flush=True)
            time.sleep(10 * attempt)
    raise RuntimeError(f"{patch}: giving up after {retries} attempts")


def save_image(name: str, data: bytes, row: pd.Series, b: pd.DataFrame) -> None:
    im = Image.open(io.BytesIO(data)).convert("RGB")
    # Boxes are in the coordinate frame of the annotation's width/height; labels are normalised by it.
    w, h = int(row.width), int(row.height)
    if im.size != (w, h):
        im = im.resize((w, h))
    scale = MAX_SIDE / max(w, h)
    if scale < 1:
        im = im.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    LBL_DIR.mkdir(parents=True, exist_ok=True)
    im.save(IMG_DIR / f"{name}.jpg", quality=92)
    lbl = LBL_DIR / f"{name}.txt"  # label last = done marker; atomic, as a job can be killed any time
    lbl.with_suffix(".part").write_text("\n".join(yolo_lines(b, w, h)) + "\n")
    lbl.with_suffix(".part").replace(lbl)


def extract(spec: str) -> None:
    sel = pd.read_csv(SEL_CSV)
    boxes = pd.read_csv(BOX_CSV).groupby("image_path")
    for patch in parse_patches(spec):
        extract_patch(patch, sel, boxes)


def status() -> None:
    sel = pd.read_csv(SEL_CSV)
    done = sorted(p.name for p in DONE_DIR.glob("patch*")) if DONE_DIR.exists() else []
    have = {p.stem for p in LBL_DIR.glob("*.txt")} if LBL_DIR.exists() else set()
    print(f"patches done: {len(done)} / {sel.patch.nunique()}  ({', '.join(done)})")
    print(f"images extracted: {len(have):,} / {len(sel):,}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--cap", type=int, default=CAP)
    s.add_argument("--min-side", type=int, default=MIN_SIDE)
    e = sub.add_parser("extract")
    e.add_argument("--patches", default="0-50", help="e.g. 0-50, 3, 0-9,20-29")
    sub.add_parser("status")
    a = ap.parse_args()
    if a.cmd == "select":
        select(a.cap, a.min_side)
    elif a.cmd == "extract":
        extract(a.patches)
    else:
        status()


if __name__ == "__main__":
    main()
