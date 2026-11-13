"""Shared helpers for Open Images metadata: download, class names, hierarchy, COCO overlap."""
from __future__ import annotations

import json
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANN_DIR = ROOT / "data" / "openimages" / "annotations"

BASE = "https://storage.googleapis.com/openimages"
FILES = {
    "classes": "v7/oidv7-class-descriptions-boxable.csv",
    "hierarchy": "2018_04/bbox_labels_600_hierarchy.json",
    "bbox_train": "v6/oidv6-train-annotations-bbox.csv",            # ~2.3 GB
    "bbox_val": "v5/validation-annotations-bbox.csv",               # ~25 MB
    "bbox_test": "v5/test-annotations-bbox.csv",                    # ~77 MB
    "labels_val": "v7/oidv7-val-annotations-human-imagelabels.csv",  # ~28 MB
    "labels_test": "v7/oidv7-test-annotations-human-imagelabels.csv",  # ~94 MB
    "labels_train": "v7/oidv7-train-annotations-human-imagelabels.csv",  # ~2.7 GB
    # Per-image metadata: Flickr URL, license, author (for attribution) and EXIF rotation.
    "images_train": "v6/oidv6-train-images-with-labels-with-rotation.csv",  # ~2.7 GB
    "images_val": "2018_04/validation/validation-images-with-rotation.csv",  # ~15 MB
    "images_test": "2018_04/test/test-images-with-rotation.csv",            # ~45 MB
}

# COCO 80 class -> Open Images boxable classes that mean the same thing.
# Every Open Images descendant of a listed class (per the official hierarchy) is excluded too.
COCO_TO_OI = {
    "person": ["Person", "Human body", "Human face", "Human head", "Human hand", "Human arm",
               "Human leg", "Human foot", "Human eye", "Human ear", "Human nose", "Human mouth",
               "Human hair", "Beard"],  # body parts: always next to a person, out of scope
    "bicycle": ["Bicycle", "Bicycle wheel"], "car": ["Car", "Taxi", "Ambulance"],
    "motorcycle": ["Motorcycle"], "airplane": ["Aircraft"], "bus": ["Bus"], "train": ["Train"],
    "truck": ["Truck"], "boat": ["Watercraft"], "traffic light": ["Traffic light"],
    "fire hydrant": ["Fire hydrant"], "stop sign": ["Stop sign"],
    "parking meter": ["Parking meter"], "bench": ["Bench"], "bird": ["Bird"], "cat": ["Cat"],
    "dog": ["Dog"], "horse": ["Horse", "Mule"], "sheep": ["Sheep"], "cow": ["Cattle", "Bull"],
    "elephant": ["Elephant"], "bear": ["Bear"], "zebra": ["Zebra"], "giraffe": ["Giraffe"],
    "backpack": ["Backpack"], "umbrella": ["Umbrella"], "handbag": ["Handbag"], "tie": ["Tie"],
    "suitcase": ["Suitcase"], "frisbee": ["Flying disc"], "skis": ["Ski"],
    "snowboard": ["Snowboard"], "sports ball": ["Ball (Object)"], "kite": ["Kite"],
    "baseball bat": ["Baseball bat"], "baseball glove": ["Baseball glove"],
    "skateboard": ["Skateboard"], "surfboard": ["Surfboard"], "tennis racket": ["Racket"],
    "bottle": ["Bottle"], "wine glass": ["Wine glass"], "cup": ["Coffee cup", "Mug"],
    "fork": ["Fork"], "knife": ["Knife", "Kitchen knife"], "spoon": ["Spoon"],
    "bowl": ["Bowl", "Mixing bowl"], "banana": ["Banana"], "apple": ["Apple"],
    "sandwich": ["Sandwich"], "orange": ["Orange (fruit)"], "broccoli": ["Broccoli"],
    "carrot": ["Carrot"], "hot dog": ["Hot dog"], "pizza": ["Pizza"], "donut": ["Doughnut"],
    "cake": ["Cake"], "chair": ["Chair"], "couch": ["Couch", "Studio couch"],
    "potted plant": ["Houseplant", "Flowerpot"], "bed": ["Bed"], "dining table": ["Table"],
    "toilet": ["Toilet"], "tv": ["Television", "Computer monitor"], "laptop": ["Laptop"],
    "mouse": ["Computer mouse"], "remote": ["Remote control"], "keyboard": ["Computer keyboard"],
    "cell phone": ["Mobile phone"], "microwave": ["Microwave oven"], "oven": ["Oven"],
    "toaster": ["Toaster"], "sink": ["Sink"], "refrigerator": ["Refrigerator"], "book": ["Book"],
    "clock": ["Clock"], "vase": ["Vase"], "scissors": ["Scissors"], "teddy bear": ["Teddy bear"],
    "hair drier": ["Hair dryer"], "toothbrush": ["Toothbrush"],
}


def download(key: str, force: bool = False) -> Path:
    """Download one metadata file into data/openimages/annotations (skips if already there)."""
    rel = FILES[key]
    dst = ANN_DIR / Path(rel).name
    if dst.exists() and not force:
        return dst
    ANN_DIR.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"downloading {BASE}/{rel} -> {dst}")
    with urllib.request.urlopen(f"{BASE}/{rel}") as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.replace(dst)
    return dst


def load_classes() -> dict[str, str]:
    """MID (e.g. /m/0jbk) -> display name for the 600 boxable classes."""
    import csv
    with open(download("classes"), newline="", encoding="utf-8") as f:
        return {row["LabelName"]: row["DisplayName"] for row in csv.DictReader(f)}


def load_hierarchy(mid2name: dict[str, str]) -> tuple[dict[str, set[str]], set[str]]:
    """Return (name -> set of descendant names, set of non-leaf names)."""
    tree = json.loads(download("hierarchy").read_text(encoding="utf-8"))
    desc: dict[str, set[str]] = {}

    def walk(node) -> set[str]:
        name = mid2name.get(node["LabelName"], node["LabelName"])
        out: set[str] = set()
        for child in node.get("Subcategory", []):
            cname = mid2name.get(child["LabelName"], child["LabelName"])
            out |= {cname} | walk(child)
        desc[name] = desc.get(name, set()) | out
        return out

    walk(tree)
    parents = {n for n, d in desc.items() if d}
    return desc, parents


def coco_overlap(mid2name: dict[str, str]) -> dict[str, str]:
    """Open Images display name -> COCO class it overlaps with (including hierarchy descendants)."""
    desc, _ = load_hierarchy(mid2name)
    names = set(mid2name.values())
    out: dict[str, str] = {}
    for coco, oi_list in COCO_TO_OI.items():  # direct matches first (Teddy bear is under Bear)
        for oi in oi_list:
            assert oi in names, f"unknown Open Images class: {oi}"
            out[oi] = coco
    for coco, oi_list in COCO_TO_OI.items():
        for oi in oi_list:
            for n in desc.get(oi, set()):
                out.setdefault(n, coco)
    return out
