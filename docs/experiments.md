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

## 2026-12-21 — Data build scripts and CPU smoke test (14 classes)

- **Where:** cloud CPU (4 vCPU, 16 GB RAM)
- **Environment:** Python 3.13, torch 2.16.0 (CPU), ultralytics 8.4.250
- **Goal:** write and check the full pipeline (select, download, labels, dataset lists, training) on a small subset before running it on the cluster.
- **Commands:**
  - `python scripts/oi_build.py select` (67 s) → 9,771 images (train 6,524 / val 704 / test 2,543), 14,133 boxes. Dropped for IsGroupOf/IsDepiction boxes: train 2,792 of 68,035 candidate images, validation 44 of 647, test 97 of 2,037. Duplicate merged-class boxes removed: train 10,564. Test images with a positive label but no box for one of our classes: 26.
  - `python scripts/o365_build.py select` (55 s) → 8,688 images, 33,785 boxes. Chosen per new class: key 570, wallet 1,500, mask 1,500, bracelet 1,500, slippers 1,500, ring 1,500, charger 567, globe 1,091.
  - `python scripts/oi_build.py download --limit 30` → 90 images in ~1 s (16 threads), plus 3 rotated images fetched by hand to check rotation.
  - `python scripts/o365_build.py extract --patches 0` → 150 images in 151 s (streamed the 3.8 GB patch, nothing stored but the chosen images; ~87 KB per image).
  - `python scripts/build_dataset.py` → train 156 / val 46 / test 41 images on disk.
  - `python scripts/train.py E1 --smoke --device cpu` (YOLO26n, 1 epoch, imgsz 320) → 31 s; also E3 (from scratch), E4 (25% list: 33 of 156 images) and `--family yolo11` ran without errors.
- **Checks (by eye, contact sheets drawn with `scripts/show_labels.py`; two kept in `results/samples/`):** Objects365 boxes are `[x1, y1, x2, y2]` pixels and land on the objects. Open Images boxes are given for the file as stored on S3; rotating the image counter-clockwise by `Rotation` and transforming the boxes gives upright images with correct boxes (checked on 6 images with Rotation 90/180/270). Seen problems: Open Images training images miss some boxes of our own classes (e.g. glasses on a face not labelled); some Objects365 `Key` boxes are on key icons in image watermarks.
- **Results:** pipeline works end to end. The smoke-run metrics (val mAP50 0.011 after 1 epoch on 156 images) mean nothing and are not used.
- **Conclusion:** ready for the full download and training on the cluster (`docs/cluster.md`). Estimated data volume: ~1.6 GB Open Images images, ~0.75 GB Objects365 images, ~6.6 GB annotation files.

## 2026-12-27 — SLURM template review

- **Where:** cloud CPU (SLURM itself not available; jobs simulated by setting `SLURM_SUBMIT_DIR`, `SLURM_CPUS_PER_TASK`, `SLURM_ARRAY_TASK_ID` and running the sbatch files with bash)
- **Goal:** check `cluster/` against common SLURM pitfalls before the user runs it.
- **Measured:** peak RSS of `oi_build.py select` 1.1 GB (102 s), `o365_build.py select` 5.9 GB (105 s); 16G for the data job is enough.
- **Checked in Ultralytics 8.4.250 source:** the AMP check builds `yolo26n.yaml` (no download); plot fonts fall back to Pillow's default when Arial is missing; label caches are written atomically. So training only needs the pretrained weights pre-downloaded to run on offline compute nodes.
- **Changes:** `pipeline.sh train` no longer rewrites the image lists (parallel jobs raced on them) and `build_dataset.py` writes atomically; new `pipeline.sh prefetch` (pretrained weights, run with internet); `cluster/slurm/env.sh` activates the Python environment in batch jobs; partition/account placeholders; no trailing comments on `#SBATCH` lines; train defaults placed before user options so they can be overridden; array concurrency 4.
- **Simulated runs:** `train.sbatch E1 --smoke --device cpu` (user `--device` overrode the default) finished; array tasks 47 (patch missing from the mirror) and 0 (already done) exited at once; `prefetch` downloaded yolo26n/s and yolo11n/s.
- **Conclusion:** templates ready; partition/account/GPU syntax still depend on the user's cluster.
