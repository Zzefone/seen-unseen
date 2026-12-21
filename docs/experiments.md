# Experiment log

One entry per run: date, where it ran (cloud CPU / local GPU), command, key parameters, results, conclusion.
Raw outputs stay in `runs/` (git-ignored); small metrics files and figures go to `results/`.

## Template

Copy this block for each new entry, newest at the bottom.

```markdown
## YYYY-MM-DD — <short title>

- **Where:** cloud CPU / local GPU (RTX 3060 Laptop)
- **Environment:** Python x.y, torch x.y, ultralytics x.y (only when it changed)
- **Goal:** what question this run answers (e.g. E1 baseline)
- **Command:** `python scripts/... --arg value`
- **Parameters:** model, init weights, data fraction, epochs, imgsz, batch, augmentation, seed
- **Data:** which split / how many images
- **Results:** key numbers (table if several); files in `results/...`
- **Time:** wall-clock time (and time per epoch for training)
- **Conclusion:** what we learned; what to do next
- **Problems:** anything that broke and how it was fixed (optional)
```

## 2026-11-13 — Open Images class statistics and class choice

- **Where:** cloud CPU
- **Environment:** Python 3.13, pandas 3.0.5
- **Goal:** choose 6–8 Open Images classes that are not in COCO 80, based on data volume.
- **Command:** `python scripts/oi_class_stats.py` (downloads ~2.5 GB of annotation CSVs on first run)
- **Data:** Open Images V7 boxable classes (600); box annotations of train (V6 file, 14.6M boxes), validation and test; V7 human-verified image-level labels of validation and test.
- **Results:** `results/class_stats/oi_class_stats.csv` (all 600 classes), `results/class_stats/candidates.md`. After removing COCO-overlapping classes (and their descendants in the Open Images hierarchy) and body parts: 383 leaf classes. Train-split clean images (IsGroupOf=0, IsDepiction=0) for the chosen classes: Glasses 40,779; Sunglasses 14,792; Hat 7,955; Scarf 1,941; Watch 1,399; Headphones 1,060; Pen 956.
- **Label completeness check (validation + test, 167,056 images):** for every chosen class more than 98% of images have no verified label at all; only 2,078 images are verified negative for at least one of the 6 classes, 1 image for at least 3, 0 for all 6. Glasses and Sunglasses boxes overlap with IoU > 0.5 in 324 pairs (the same sunglasses labelled twice); Glasses vs Goggles: 246 pairs.
- **Time:** train annotation download ~1.5 min; statistics run 35 s once the CSVs are downloaded.
- **Conclusion:** core classes glasses (Glasses + Sunglasses merged), hat, scarf, watch, headphones, pen; backups camera, necklace, plate, glove. T3 cannot treat "no box" as "absent": use verified negatives, object-level overlap with other classes' boxes, and a manual audit (see `docs/plan.md` 3.1).

## 2026-12-21 — Objects365 class statistics for the extra classes

- **Where:** cloud CPU
- **Environment:** Python 3.13, pandas 3.0.5, pyarrow (installed for parquet)
- **Goal:** find 5–10 extra classes that are in neither COCO 80 nor the Open Images 600 boxable classes, from a dataset this environment can download.
- **Command:** `python scripts/o365_class_stats.py` (downloads ~1.6 GB of annotation parquet files from HuggingFace `jxu124/objects365`)
- **Data:** Objects365 train split annotations (1,742,292 images, 365 classes). Images: HuggingFace `guozonghao96/objects365` (patch0–50, patch47 missing); a 300 MB range download of patch0 ran at ~25 MB/s. The official image host and the COCO image host (for LVIS) are blocked by this environment's network policy.
- **Checks:** drew boxes on 12 patch0 images: boxes are `[x1, y1, x2, y2]` in pixels; `Converter` = power strips and power adapters.
- **Results:** `results/class_stats/o365_class_stats.csv`, `results/class_stats/o365_candidates.md`. Objects365 objects are small (median box area / image area: Key 0.0015, Ring 0.0001, earphone 0.0002). Images with a box whose shorter side is >= 32 px: Bracelet 28,536; Slippers 11,751; Ring 2,568; Wallet/Purse 1,692; Mask 1,576; Globe 1,101; Key 589; Converter 575; Router/modem 447; earphone 172; Lighter 116.
- **Time:** statistics run 1 min 44 s after the annotations are downloaded.
- **Conclusion:** proposed extra classes key, wallet, mask, bracelet, slippers, ring, charger, globe (pending user confirmation). earphone, lighter, comb, notepaper have too few usable (>= 32 px) images. The images for any class are spread over all patches, so extraction needs a full streaming pass (~190 GB, ~2 h).
