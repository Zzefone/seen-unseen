"""Draw YOLO labels on images and tile them into one contact sheet, to check labels by eye.

    python scripts/show_labels.py data/objects365/images --n 12 --out results/samples/o365_labels.jpg
    python scripts/show_labels.py data/openimages/images --cls key --n 12 --out sheet.jpg
Labels are read from the sibling `labels/` directory (same layout Ultralytics uses).
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classes import CLASS_ID, CLASSES  # noqa: E402

COLORS = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
          (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128), (220, 190, 255),
          (170, 110, 40), (128, 0, 0)]


def label_path(img: Path) -> Path:
    return img.parent.parent / "labels" / (img.stem + ".txt")


def draw(img: Path, tile: int) -> Image.Image:
    im = Image.open(img).convert("RGB")
    w, h = im.size
    d = ImageDraw.Draw(im)
    lw = max(2, round(max(w, h) / 300))
    for line in label_path(img).read_text().split("\n"):
        if not line.strip():
            continue
        c, x, y, bw, bh = line.split()
        c = int(c)
        x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
        d.rectangle([x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2], outline=COLORS[c % len(COLORS)], width=lw)
        d.text((x - bw / 2 + 2, y - bh / 2 + 2), CLASSES[c], fill=COLORS[c % len(COLORS)])
    im.thumbnail((tile, tile))
    return im


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", type=Path)
    ap.add_argument("--cls", help="only images that contain this class")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--tile", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("labels_sheet.jpg"))
    a = ap.parse_args()
    imgs = sorted(p for p in a.images.glob("*.jpg") if label_path(p).exists())
    if a.cls:
        cid = str(CLASS_ID[a.cls])
        imgs = [p for p in imgs if any(l.split()[:1] == [cid] for l in label_path(p).read_text().split("\n"))]
    random.Random(a.seed).shuffle(imgs)
    imgs = imgs[: a.n]
    cols = 4
    sheet = Image.new("RGB", (cols * a.tile, -(-len(imgs) // cols) * a.tile), "white")
    for i, p in enumerate(imgs):
        sheet.paste(draw(p, a.tile), ((i % cols) * a.tile, (i // cols) * a.tile))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(a.out, quality=85)
    print(f"{len(imgs)} images -> {a.out}")


if __name__ == "__main__":
    main()
