"""Build the T3 "new classes" test sets from Open Images validation + test (docs/plan.md 3.1, 3.2).

    python scripts/t3_build.py select                 # ~1 min, reads ~250 MB of val/test CSVs
    python scripts/t3_build.py download               # all chosen images (resumable)
    python scripts/t3_build.py download --limit 40    # smoke test: 40 images per set
    python scripts/t3_build.py status

Three image sets (an image can be in more than one):
  neg   T3-neg: no box of our Open Images classes, no verified-positive image label for them, and a
        verified-negative label (Confidence 0) for at least one of our 6 Open Images classes. A
        detection of class c counts as a false positive only on images where c is verified negative.
  obj   T3-obj: boxes of classes that are not ours ("novel" boxes), in three groups:
          near       look or use similar to one of our classes (NEAR below)
          ambiguous  objects that can honestly be called one of our classes (AMBIGUOUS below:
                     Goggles are often also labelled Glasses, plan 1.1); reported separately
          far        boxes of randomly chosen other classes
        Only boxes with IsGroupOf=0, IsDepiction=0 and both sides >= MIN_SIDE of the image are used.
        Excluded from every group: our classes, their ancestors in the Open Images hierarchy
        (Clothing, Fashion accessory, ...), Footwear (contains slippers) and people / body parts.
  pool  unverified pool for the manual audit (plan 3.1, item 4): random images with no box and no
        image-level label (positive or negative) for any of our Open Images classes.
Our 8 Objects365 classes are not Open Images classes, so no image is verified negative for them;
T3 FPPI is reported for the 6 Open Images classes only.

`select` writes
    data/t3/selection.csv  one row per image: id, OI subset, rotation, attribution, sets, neg_classes
    data/t3/boxes.csv      novel boxes (group near / far / ambiguous, `evaluated` = sampled for T3-obj,
                           `overlaps_target` = IoU >= 0.5 with a box of our classes) and every box of
                           our classes on the same images (group target). Coordinates are normalised to
                           the file as stored on S3; scripts/evaluate.py rotates them like the image.
`download` writes data/t3/images/<id>.jpg (upright, long side <= 1024 px, as scripts/oi_build.py).
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oi_common as oi  # noqa: E402
from classes import OI_TO_OURS  # noqa: E402
from oi_build import META_COLS, get_upright  # noqa: E402

T3_DIR = oi.ROOT / "data" / "t3"
IMG_DIR = T3_DIR / "images"
SEL_CSV = T3_DIR / "selection.csv"
BOX_CSV = T3_DIR / "boxes.csv"
SEED = 0
MIN_SIDE = 0.04          # of image width / height (~26 px at 640 px input)
NEAR_CAP = 150           # boxes per near / ambiguous class
FAR_CLASSES = 40         # random far classes ...
FAR_PER_CLASS = 25       # ... and boxes per far class
FAR_MIN_BOXES = 20       # a far class needs at least this many usable boxes
POOL_SIZE = 2000

# Similar in look or use to one of our 14 classes. Descendants in the hierarchy are reported under the
# listed name (Clock includes Wall clock, Alarm clock, Digital clock; Helmet includes Bicycle helmet ...).
NEAR = ["Necklace", "Earring", "Glove", "Belt", "Microphone", "Camera", "Mobile phone", "Clock",
        "Helmet", "Tiara", "Boot", "High heels", "Handbag", "Remote control", "Computer mouse",
        "Pencil case", "Calculator", "Tie"]
# Could honestly be called one of our classes: goggles ~ glasses (plan 1.1), sandals include flip-flops
# ~ slippers, power plugs and sockets include power strips ~ charger (Objects365 "Converter").
AMBIGUOUS = ["Goggles", "Sandal", "Power plugs and sockets"]
EXCLUDE_EXTRA = ["Footwear"]  # superclass of footwear, would contain slippers


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area = lambda x: (x[:, 2:] - x[:, :2]).prod(1)  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-12)


def select(a) -> None:
    mid2name = oi.load_classes()
    name2mid = {n: m for m, n in mid2name.items()}
    desc, _ = oi.load_hierarchy(mid2name)
    anc: dict[str, set[str]] = {}
    for p, d in desc.items():
        for c in d:
            anc.setdefault(c, set()).add(p)

    target_names = set(OI_TO_OURS)
    target_mid = {name2mid[n]: OI_TO_OURS[n] for n in target_names}
    head = {}  # our class -> its main Open Images label (first in OI_TO_OURS): Glasses, Hat, ...
    for n, c in OI_TO_OURS.items():
        head.setdefault(c, n)
    head_mid = {name2mid[n]: c for c, n in head.items()}

    excluded = set(target_names) | set(EXCLUDE_EXTRA) | set(oi.COCO_TO_OI["person"])
    for n in target_names:
        excluded |= anc.get(n, set())
    group_of: dict[str, tuple[str, str]] = {}  # OI name -> (group, reported label)
    for grp, names in (("near", NEAR), ("ambiguous", AMBIGUOUS)):
        for n in names:
            assert n in name2mid, f"unknown Open Images class {n}"
            for m in {n} | desc.get(n, set()):
                if m in excluded:
                    sys.exit(f"{m} ({grp}) is one of our classes or their ancestors")
                group_of[m] = (grp, n)

    print("reading val + test boxes and image-level labels")
    boxes, labels = [], []
    for bkey, lkey, subset in (("bbox_val", "labels_val", "validation"), ("bbox_test", "labels_test", "test")):
        b = pd.read_csv(oi.download(bkey), usecols=["ImageID", "LabelName", "XMin", "XMax", "YMin", "YMax",
                                                     "IsGroupOf", "IsDepiction"])
        b["subset"] = subset
        boxes.append(b)
        lab = pd.read_csv(oi.download(lkey), usecols=["ImageID", "LabelName", "Confidence"])
        lab["subset"] = subset
        labels.append(lab)
    boxes = pd.concat(boxes, ignore_index=True)
    labels = pd.concat(labels, ignore_index=True)
    boxes["name"] = boxes.LabelName.map(mid2name)
    subset_of = pd.concat([boxes[["ImageID", "subset"]], labels[["ImageID", "subset"]]]).drop_duplicates(
        "ImageID").set_index("ImageID").subset

    is_target = boxes.LabelName.isin(target_mid)
    with_target = set(boxes.ImageID[is_target])
    tl = labels[labels.LabelName.isin(target_mid)]
    pos = set(tl.ImageID[tl.Confidence > 0.5])
    labelled = set(tl.ImageID)
    neg = labels[labels.LabelName.isin(head_mid) & (labels.Confidence < 0.5)]
    neg = neg[~neg.ImageID.isin(with_target | pos) & neg.ImageID.isin(subset_of.index)]
    neg_classes = neg.assign(cls=neg.LabelName.map(head_mid)).groupby("ImageID").cls.agg(
        lambda s: ";".join(sorted(set(s))))
    print(f"  T3-neg: {len(neg_classes):,} images verified negative for >= 1 of our classes "
          f"(no box / positive label of ours)")
    print("  verified-negative images per class: "
          + ", ".join(f"{c} {n:,}" for c, n in neg.assign(cls=neg.LabelName.map(head_mid))
                      .groupby("cls").ImageID.nunique().items()))

    # novel boxes
    w, h = boxes.XMax - boxes.XMin, boxes.YMax - boxes.YMin
    usable = (boxes.IsGroupOf == 0) & (boxes.IsDepiction == 0) & (w >= a.min_side) & (h >= a.min_side)
    nov = boxes[usable & ~boxes.name.isin(excluded)].copy()
    nov["group"] = nov.name.map(lambda n: group_of.get(n, ("far", n))[0])
    nov["label"] = nov.name.map(lambda n: group_of.get(n, ("far", n))[1])
    rng = np.random.default_rng(SEED)
    picked = []
    for grp in ("near", "ambiguous"):
        for lab, g in nov[nov.group == grp].groupby("label"):
            picked.append(g.sample(n=min(a.near_cap, len(g)), random_state=SEED))
    far = nov[nov.group == "far"]
    counts = far.label.value_counts()
    far_labels = sorted(counts[counts >= FAR_MIN_BOXES].index)
    chosen_far = sorted(rng.choice(far_labels, size=min(a.far_classes, len(far_labels)), replace=False))
    for lab in chosen_far:
        g = far[far.label == lab]
        picked.append(g.sample(n=min(a.far_per_class, len(g)), random_state=SEED))
    picked = pd.concat(picked)
    obj_ids = set(picked.ImageID)
    print(f"  T3-obj: {len(picked):,} novel boxes on {len(obj_ids):,} images; far classes: {', '.join(chosen_far)}")

    tgt = boxes[is_target & boxes.ImageID.isin(obj_ids)].copy()
    tgt["group"], tgt["label"] = "target", tgt.name
    tgt["cls"] = tgt.LabelName.map(target_mid)
    picked["cls"] = ""
    picked["evaluated"] = 1
    tgt["evaluated"] = 0
    # flag novel boxes that coincide with a box of our classes (e.g. goggles also boxed as glasses)
    picked["overlaps_target"] = 0
    tg = tgt.groupby("ImageID")
    xy = ["XMin", "YMin", "XMax", "YMax"]
    for img, g in picked.groupby("ImageID"):
        if img in tg.groups:
            t = tg.get_group(img)[xy].to_numpy()
            ov = (iou_matrix(g[xy].to_numpy(), t) >= 0.5).any(1)
            picked.loc[g.index[ov], "overlaps_target"] = 1
    tgt["overlaps_target"] = 0
    print("  novel boxes that overlap a box of our classes (IoU >= 0.5, left out of T3-obj metrics): "
          + ", ".join(f"{k} {v}" for k, v in picked[picked.overlaps_target == 1].label.value_counts().items()))

    # unverified pool
    cand = np.array(sorted(set(subset_of.index) - with_target - labelled))
    pool_ids = set(rng.choice(cand, size=min(a.pool_size, len(cand)), replace=False))
    print(f"  T3-pool: {len(pool_ids):,} of {len(cand):,} unverified images")

    ids = sorted(set(neg_classes.index) | obj_ids | pool_ids)
    sel = pd.DataFrame({"ImageID": ids})
    sel["subset"] = sel.ImageID.map(subset_of)
    sel["in_neg"] = sel.ImageID.isin(neg_classes.index).astype(int)
    sel["in_obj"] = sel.ImageID.isin(obj_ids).astype(int)
    sel["in_pool"] = sel.ImageID.isin(pool_ids).astype(int)
    sel["neg_classes"] = sel.ImageID.map(neg_classes).fillna("")
    meta = []
    for key in ("images_val", "images_test"):
        m = pd.read_csv(oi.download(key), usecols=META_COLS)
        meta.append(m[m.ImageID.isin(set(ids))])
    sel = sel.join(pd.concat(meta).drop_duplicates("ImageID").set_index("ImageID"), on="ImageID")
    sel["Rotation"] = sel.Rotation.fillna(0).astype(int)

    cols = ["ImageID", "group", "label", "cls", "XMin", "YMin", "XMax", "YMax", "IsGroupOf", "IsDepiction",
            "evaluated", "overlaps_target"]
    out = pd.concat([picked[cols], tgt[cols]], ignore_index=True)
    T3_DIR.mkdir(parents=True, exist_ok=True)
    sel.to_csv(SEL_CSV, index=False)
    out.to_csv(BOX_CSV, index=False, float_format="%.6f")
    print(f"\nselected {len(sel):,} images (neg {sel.in_neg.sum():,}, obj {sel.in_obj.sum():,}, "
          f"pool {sel.in_pool.sum():,}) -> {SEL_CSV}")
    print(picked.groupby(["group", "label"]).size().to_string())


def fetch(row, session: requests.Session) -> str:
    dst = IMG_DIR / f"{row.ImageID}.jpg"
    if dst.exists():
        return "skip"
    im = get_upright(row, session)
    if isinstance(im, str):
        return im
    tmp = dst.with_suffix(".part")
    im.save(tmp, format="JPEG", quality=92)
    tmp.replace(dst)
    return "ok"


def download(limit: int | None, workers: int, sets: list[str]) -> None:
    sel = pd.read_csv(SEL_CSV)
    parts = [sel[sel[f"in_{s}"] == 1] for s in sets]
    if limit:
        parts = [p.sample(n=min(limit, len(p)), random_state=SEED) for p in parts]
    sel = pd.concat(parts).drop_duplicates("ImageID")
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    t0 = time.time()
    with requests.Session() as s, ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(fetch, row, s) for row in sel.itertuples()]
        for i, f in enumerate(as_completed(futs), 1):
            res = f.result()
            counts[res] = counts.get(res, 0) + 1
            if i % 500 == 0 or i == len(futs):
                print(f"  {i:,}/{len(futs):,} {counts} {time.time() - t0:.0f} s", flush=True)


def status() -> None:
    sel = pd.read_csv(SEL_CSV)
    have = {p.stem for p in IMG_DIR.glob("*.jpg")} if IMG_DIR.exists() else set()
    done = sel.ImageID.isin(have)
    for s in ("neg", "obj", "pool"):
        m = sel[f"in_{s}"] == 1
        print(f"{s:5s} {int((m & done).sum()):6,} / {int(m.sum()):,}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--min-side", type=float, default=MIN_SIDE)
    s.add_argument("--near-cap", type=int, default=NEAR_CAP)
    s.add_argument("--far-classes", type=int, default=FAR_CLASSES)
    s.add_argument("--far-per-class", type=int, default=FAR_PER_CLASS)
    s.add_argument("--pool-size", type=int, default=POOL_SIZE)
    d = sub.add_parser("download")
    d.add_argument("--limit", type=int, help="at most N images per set (smoke test)")
    d.add_argument("--workers", type=int, default=16)
    d.add_argument("--sets", nargs="+", default=["neg", "obj", "pool"], choices=["neg", "obj", "pool"])
    sub.add_parser("status")
    a = ap.parse_args()
    if a.cmd == "select":
        select(a)
    elif a.cmd == "download":
        download(a.limit, a.workers, a.sets)
    else:
        status()


if __name__ == "__main__":
    main()
