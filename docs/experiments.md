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

## 2026-12-27 — Evaluation scripts (threshold, T1, T3, unknown, audit) and CPU smoke test

- **Where:** cloud CPU (4 vCPU, 16 GB RAM)
- **Environment:** Python 3.13, torch 2.16.0 (CPU), ultralytics 8.4.262, pyarrow installed for the Objects365 parquet files
- **Goal:** write the evaluation of plan 3.1 / 3.2 so that one command evaluates a trained model on the cluster, and check it end to end on small data.
- **New scripts:** `scripts/t3_build.py` (T3 sets), `scripts/det_metrics.py` (IoU, matching, AP, P/R/F1 vs confidence, AUROC), `scripts/evaluate.py` (parts `val`, `t1`, `t3`, `unknown`), `scripts/audit.py` (contact sheets + CSV for the manual audit, verdict summary), `tests/test_det_metrics.py`. `scripts/oi_build.py`: download step split into `get_upright()` (reused by T3); `download --limit` now also fetches the 26 test images with `pos_no_box`, so a smoke test exercises the ignore rule.
- **Rules implemented:**
  - tau = argmax over a 0.01 grid (0.01–0.95) of the mean F1 (IoU 0.5) over the classes with boxes in our val split; unknown threshold u = score that keeps 95% of the correct val detections at conf >= tau. Test sets are not used for either.
  - T1 ignores detections of (image, class) pairs that cannot be judged: `pos_no_box` classes on Open Images test images, and `UNLABELED_IN` classes (the 8 Objects365 classes on Open Images images, scarf on Objects365 images; the latter also on val when choosing tau). AP: COCO-style matching (confidence order, best-IoU unmatched box of the same class), 101-point AP, classes without boxes left out of the mean.
  - T3-neg: FPPI of class c only on images verified negative for c (6 Open Images classes); false-positive image rate; unverified rates for reference. T3-obj: a novel box is "confused" if a detection at conf >= tau that does not match a box of our classes covers it with IoU >= 0.5 (highest-confidence one decides the class). Unknown: AUROC of the confidence, T1 correct detections vs T3-obj false detections (near + far, ambiguous left out).
- **T3 selection** (`python scripts/t3_build.py select`, ~1 min): T3-neg 1,942 images (verified negative: glasses 1,020, hat 433, watch 177, pen 162, scarf 129, headphones 102). T3-obj 3,475 novel boxes on 3,076 images: 18 near classes (Necklace, Earring, Glove, Belt, Microphone, Camera, Mobile phone, Clock, Helmet, Tiara, Boot, High heels, Handbag, Remote control, Computer mouse, Pencil case, Calculator, Tie; at most 150 boxes each, IsGroupOf/IsDepiction = 0, both sides >= 4% of the image), 3 ambiguous classes reported separately (Goggles, Sandal ~ slippers, Power plugs and sockets ~ charger), 40 random far classes x 25 boxes. Excluded from all groups: our classes, their hierarchy ancestors (Clothing, Fashion accessory, Personal care, Office supplies), Footwear, people and body parts. 118 novel boxes overlap a box of our classes with IoU >= 0.5 (Goggles 94, Clock 19, ...) and are left out of the T3-obj metrics. T3-pool: 2,000 random unverified images. Total 6,863 images.
- **Smoke data:** `oi_build.py download --limit 50` (+26 `pos_no_box` test images), `o365_build.py extract --patches 0`, `build_dataset.py` → val 65 / test 87 (Open Images 76, Objects365 11) images; `t3_build.py download --limit 40` → 120 T3 images; weights from `train.py E1 --smoke --device cpu`.
- **Command:** `python scripts/evaluate.py runs/E1_smoke/weights/best.pt --device cpu` (~25 s, all parts), then `python scripts/audit.py export runs/E1_smoke/weights/best.pt --n 30`; also `cluster/slurm/eval.sbatch` simulated with bash (`SLURM_SUBMIT_DIR`, `SLURM_CPUS_PER_TASK` set; the user option `--device cpu` overrode the template default).
- **Checks of the metric code:**
  - `python -m pytest tests -q`: 8 passed. Hand-computed case (3 boxes, 5 detections incl. a duplicate and an IoU-0.75 hit): AP50 = (34 + 33·2/3 + 34·0.6)/101, AP at IoU 0.8 = (34 + 33·0.4)/101, P/R/F1 at a threshold; best-IoU vs confidence-order matching; AUROC against brute force with ties; ignore rule; T3 box rotation equals `oi_build.rotate_boxes`; same tp matrix through Ultralytics' `ap_per_class` gives identical AP.
  - Same data, no ignore rules, against Ultralytics val (Open Images test, 76 images): Ultralytics mAP50-95 0.0557; our AP on Ultralytics' own predictions (`predictions.json`) 0.0560 (largest per-class difference 0.0013, hat). Fed Ultralytics' internal tp matrix, our AP equals its AP exactly for every class, so the integration is the same; the residual comes from the JSON export (boxes scaled back to the original image, clipped and rounded; scores rounded to 5 decimals, 22,695 distinct values become 1,390): hat's true-positive counts at IoU 0.65 / 0.70 / 0.75 differ by 1 / 1 / 2 (borderline matches). Our AP on our own `predict()` output: 0.0451. That gap is in the predictions themselves: Ultralytics val letterboxes rectangular batches (it returned 300 detections per image), `predict()` letterboxes each image alone (127 per image above conf 0.001) and the 1-epoch model's scores are very sensitive to that. A trained model should be compared again on the cluster.
  - Ignore rule: on the Open Images test images it dropped 7,927 detections at conf >= 0.001 (166 of them from the 26 `pos_no_box` pairs, the rest are Objects365 classes).
  - By eye: T3 boxes drawn on images with Rotation 90, 180 and 270 land on the objects; audit contact sheets show the right box with context.
- **Results:** pipeline works end to end and writes `results/eval/<run>/` (threshold, T1 tables + PR curves + Ultralytics comparison, T3-neg FPPI, T3-obj confusion rate and matrix, FPPI-vs-tau curve, confidence histogram, unknown.json, audit/). The smoke-weights numbers (e.g. tau 0.03) mean nothing and are not kept (`results/eval/*_smoke/` is git-ignored).
- **Conclusion:** ready to evaluate E1 on the cluster: `bash cluster/pipeline.sh eval runs/E1/weights/best.pt --device 0` after `t3_build.py select/download` (part of `pipeline.sh data`). After the run, the assistant fills `audit/audit.csv` by looking at the sheets and runs `audit.py summarize`.

## 2026-12-27 — Adapting the cluster scripts to Albator

- **Where:** cloud CPU (Albator itself not touched: its rules forbid AI agents on the cluster).
- **Input:** the user's Albator notes (SLURM, `preemptable` partition/QoS only, accounts `ima_7216` / `pro_7235`, GPUs `nvidia_l4` / `nvidia_h100_nvl` / `nvidia_h200_nvl` by name, no conda/modules, 4 GiB per user on the login node, compute nodes online, preemption = immediate kill + requeue up to 5 times).
- **Changes:** account/partition/QoS/`--gres=gpu:nvidia_l4:1`/`--requeue`/`--open-mode=append` in all sbatch files; `env.sh` activates the uv venv `~/venvs/seen`; `train.py` resumes automatically from `last.pt`, keeps an atomic `last_good.pt`/`best_good.pt` after each save (Ultralytics writes `last.pt` in place) and marks finished runs with `DONE`; Open Images / Objects365 labels written atomically; new `pipeline.sh smoke` + `smoke.sbatch`.
- **Tests:** a 3-epoch CPU run killed with `kill -9` after the first save, then `last.pt` truncated to 1 KB: the rerun restored `last_good.pt`, resumed at epoch 2, finished, wrote the summary; a third run stopped at once on `DONE`. `pipeline.sh smoke --device cpu` passed end to end in 3 min 39 s. `train.sbatch` run with simulated SLURM variables and a venv; with no venv, `env.sh` stops with a clear message.
- **Open issue:** permission to run this project's AI-written code on Albator (rule 4); the PickWise permission does not cover it.
