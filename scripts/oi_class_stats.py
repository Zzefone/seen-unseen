"""Per-class statistics for the Open Images V7 boxable classes, to choose the project's classes.

For every boxable class and split (train / validation / test) it counts images and boxes,
how many boxes survive the cleaning rule (drop IsGroupOf=1 and IsDepiction=1), and box
attributes (occluded, truncated, small). For validation and test it also counts the human
verified image-level labels (positive / negative), which matter for the T3 "new classes" test.

Usage:
    python scripts/oi_class_stats.py            # downloads ~2.5 GB of CSVs on first run
    python scripts/oi_class_stats.py --splits validation test   # quick run without train

Writes results/class_stats/oi_class_stats.csv and results/class_stats/candidates.md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oi_common as oi  # noqa: E402

OUT_DIR = oi.ROOT / "results" / "class_stats"
SMALL_AREA = 0.0025  # relative box area; ~32x32 px in a 640x640 image (COCO "small")

# Everyday, hand-sized objects a person could lose at home and carry to a demo.
CANDIDATES = [
    "Glasses", "Sunglasses", "Goggles", "Watch", "Headphones", "Pen", "Earring", "Necklace",
    "Ring binder", "Pencil case", "Stapler", "Calculator", "Eraser", "Ruler", "Envelope",
    "Adhesive tape", "Flashlight", "Camera", "Tablet computer", "Ipod", "Microphone",
    "Light bulb", "Coin", "Dice", "Lipstick", "Perfume", "Candle", "Belt", "Glove", "Scarf",
    "Sock", "Hat", "Tripod", "Binoculars", "Screwdriver", "Hammer", "Wrench", "Kettle",
    "Teapot", "Plate", "Toilet paper", "Towel", "Corded phone", "Power plugs and sockets",
    "Light switch", "Picture frame", "Drinking straw", "Chopsticks", "Measuring cup",
]

SPLIT_FILES = {"train": "bbox_train", "validation": "bbox_val", "test": "bbox_test"}
LABEL_FILES = {"validation": "labels_val", "test": "labels_test"}
BOX_COLS = ["ImageID", "LabelName", "XMin", "XMax", "YMin", "YMax",
            "IsOccluded", "IsTruncated", "IsGroupOf", "IsDepiction"]


def _flag_mean(s: pd.Series) -> float:
    s = s[s >= 0]  # train uses -1 for "unknown"
    return float(s.mean()) if len(s) else float("nan")


def box_stats(path: Path, chunksize: int = 2_000_000) -> pd.DataFrame:
    """Aggregate box statistics per class, reading the CSV in chunks (train is 14.6M rows)."""
    agg: dict[str, list] = {}
    img_pairs = []        # unique (ImageID, LabelName) per chunk
    clean_pairs = []
    carry = None          # rows of the last ImageID in a chunk (file is sorted by ImageID)
    dtypes = {c: "int8" for c in BOX_COLS[6:]} | {c: "float32" for c in BOX_COLS[2:6]}
    for chunk in pd.read_csv(path, usecols=BOX_COLS, dtype=dtypes, chunksize=chunksize):
        if carry is not None:
            chunk = pd.concat([carry, chunk], ignore_index=True)
        last = chunk["ImageID"].iloc[-1]
        carry = chunk[chunk["ImageID"] == last]
        chunk = chunk[chunk["ImageID"] != last]
        _accumulate(chunk, agg, img_pairs, clean_pairs)
        print(f"  {path.name}: {sum(v[0] for v in agg.values()):,} boxes", flush=True)
    if carry is not None:
        _accumulate(carry, agg, img_pairs, clean_pairs)

    df = pd.DataFrame.from_dict(
        agg, orient="index",
        columns=["boxes", "boxes_clean", "n_group", "n_depiction", "occ_sum", "occ_n",
                 "trunc_sum", "trunc_n", "small_clean", "area_list"])
    df["images"] = pd.concat(img_pairs).value_counts()
    df["images_clean"] = pd.concat(clean_pairs).value_counts()
    df["frac_group"] = df.n_group / df.boxes
    df["frac_depiction"] = df.n_depiction / df.boxes
    df["frac_occluded"] = df.occ_sum / df.occ_n
    df["frac_truncated"] = df.trunc_sum / df.trunc_n
    df["frac_small_clean"] = df.small_clean / df.boxes_clean
    df["median_area_clean"] = df.area_list.map(lambda xs: float(pd.Series(xs).median()) if xs else float("nan"))
    keep = ["images", "images_clean", "boxes", "boxes_clean", "frac_group", "frac_depiction",
            "frac_occluded", "frac_truncated", "frac_small_clean", "median_area_clean"]
    return df[keep].fillna({"images_clean": 0}).astype({"images_clean": int})


def _accumulate(chunk, agg, img_pairs, clean_pairs):
    clean = (chunk.IsGroupOf != 1) & (chunk.IsDepiction != 1)
    area = (chunk.XMax - chunk.XMin) * (chunk.YMax - chunk.YMin)
    chunk = chunk.assign(clean=clean, area=area, small=clean & (area < SMALL_AREA))
    for label, g in chunk.groupby("LabelName", sort=False):
        a = agg.setdefault(label, [0, 0, 0, 0, 0, 0, 0, 0, 0, []])
        a[0] += len(g)
        a[1] += int(g.clean.sum())
        a[2] += int((g.IsGroupOf == 1).sum())
        a[3] += int((g.IsDepiction == 1).sum())
        occ, tr = g.IsOccluded[g.IsOccluded >= 0], g.IsTruncated[g.IsTruncated >= 0]
        a[4] += int(occ.sum()); a[5] += len(occ)
        a[6] += int(tr.sum()); a[7] += len(tr)
        a[8] += int(g.small.sum())
        # keep a bounded sample of areas for the median
        areas = g.area[g.clean]
        if len(a[9]) < 20_000:
            a[9].extend(areas.iloc[: 20_000 - len(a[9])].tolist())
    img_pairs.append(chunk.drop_duplicates(["ImageID", "LabelName"]).LabelName)
    clean_pairs.append(chunk[chunk.clean].drop_duplicates(["ImageID", "LabelName"]).LabelName)


def label_stats(path: Path) -> pd.DataFrame:
    """Human-verified image-level labels: positive and negative images per class."""
    d = pd.read_csv(path, usecols=["ImageID", "LabelName", "Confidence"])
    pos = d[d.Confidence > 0.5].groupby("LabelName").ImageID.nunique()
    neg = d[d.Confidence <= 0.5].groupby("LabelName").ImageID.nunique()
    return pd.DataFrame({"img_pos": pos, "img_neg": neg, "img_total": d.ImageID.nunique()})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["train", "validation", "test"], choices=list(SPLIT_FILES))
    args = ap.parse_args()

    mid2name = oi.load_classes()
    overlap = oi.coco_overlap(mid2name)
    _, parents = oi.load_hierarchy(mid2name)

    table = pd.DataFrame({"name": pd.Series(mid2name)})
    table["coco_overlap"] = table.name.map(overlap).fillna("")
    table["is_parent"] = table.name.isin(parents)
    table["candidate"] = table.name.isin(CANDIDATES)
    assert set(CANDIDATES) <= set(table.name), set(CANDIDATES) - set(table.name)

    for split in args.splits:
        print(f"[{split}] boxes")
        s = box_stats(oi.download(SPLIT_FILES[split]))
        table = table.join(s.add_prefix(f"{split}_"))
        if split in LABEL_FILES:
            print(f"[{split}] image-level labels")
            table = table.join(label_stats(oi.download(LABEL_FILES[split])).add_prefix(f"{split}_"))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.index.name = "mid"
    table = table.sort_values(f"{args.splits[0]}_boxes_clean", ascending=False)
    table.to_csv(OUT_DIR / "oi_class_stats.csv", float_format="%.4f")
    write_candidates(table, args.splits)
    print(f"wrote {OUT_DIR / 'oi_class_stats.csv'} and candidates.md")


def write_candidates(table: pd.DataFrame, splits: list[str]) -> None:
    cand = table[table.candidate & (table.coco_overlap == "")].copy()
    cols = ["name"]
    for s in splits:
        cols += [f"{s}_images_clean", f"{s}_boxes_clean"]
    first = splits[0]
    cols += [f"{first}_frac_group", f"{first}_frac_depiction", f"{first}_frac_small_clean",
             f"{first}_median_area_clean"]
    for s in ("validation", "test"):
        if s in splits:
            cols += [f"{s}_img_pos", f"{s}_img_neg"]
    cand = cand[cols]
    lines = ["# Candidate classes (Open Images V7, not in COCO 80)", "",
             "Generated by `scripts/oi_class_stats.py`. `clean` = boxes with IsGroupOf=0 and "
             f"IsDepiction=0. `small` = relative box area < {SMALL_AREA}. "
             "`img_pos` / `img_neg` = images with a human-verified positive / negative image-level label.", "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in cand.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c == "name":
                cells.append(str(v))
            elif pd.isna(v):
                cells.append("")
            elif "frac" in c or "area" in c:
                cells.append(f"{v:.3f}")
            else:
                cells.append(f"{int(v):,}")
        lines.append("| " + " | ".join(cells) + " |")
    (OUT_DIR / "candidates.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
