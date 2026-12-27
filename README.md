# Seen & Unseen

Closed-set vs. open-vocabulary detection of everyday objects. Final project for the HTI Artificial Intelligence course (Telecom SudParis, 2026).

**Status:** 14 classes chosen (6 from Open Images, 8 from Objects365); data, training and evaluation (T1, T3, unknown, audit) scripts written and smoke-tested on CPU; full download, training and evaluation to run on a cluster (`docs/cluster.md`).

## Idea

- Train a YOLO detector on everyday object classes that COCO doesn't have, using Open Images.
- Test what happens when it meets objects it has never seen: new scenes, new classes, hard conditions.
- Use open-vocabulary detectors (YOLO-World, Grounding DINO) to close the gap, then turn the result into a small "where is my …?" item finder that runs on a laptop and in a phone browser.

## Layout

| Path | Content |
|---|---|
| `docs/plan.md` | Project plan (Chinese) |
| `docs/experiments.md` | Experiment log |
| `docs/cloud-setup.md` | Claude Code cloud environment setup (Chinese) |
| `docs/local-setup.md` | Local Windows / GPU setup (Chinese) |
| `requirements.txt` | Python packages (install PyTorch separately) |
| `cloud/setup.sh` | Setup script for cloud sessions |
| `scripts/oi_common.py` | Open Images metadata download, class hierarchy, COCO-overlap table |
| `scripts/oi_class_stats.py` | Per-class image/box statistics used to choose the classes |
| `scripts/o365_class_stats.py` | Objects365 statistics for the extra classes |
| `scripts/classes.py` | The 14 classes and how Open Images / Objects365 labels map onto them |
| `scripts/oi_build.py` | Open Images: choose images, download, rotate, resize, write YOLO labels |
| `scripts/o365_build.py` | Objects365: choose images, stream them out of the image patches, write YOLO labels |
| `scripts/build_dataset.py` | Combine both sources into image lists and dataset YAML files |
| `scripts/train.py` | Train one planned experiment (E1-E8) |
| `scripts/show_labels.py` | Draw labels on images to check them by eye |
| `scripts/t3_build.py` | T3 test sets from Open Images val + test: verified-negative images, boxes of novel classes (near / far / ambiguous), unverified pool |
| `scripts/evaluate.py` | Evaluate one model: threshold on val, T1 (with ignore rules + Ultralytics reference), T3, unknown score |
| `scripts/det_metrics.py` | IoU, COCO-style matching, AP, P/R/F1 vs confidence, AUROC (numpy) |
| `scripts/audit.py` | Contact sheets + CSV of the most confident "false positives" on unverified images, and the verdict summary |
| `tests/` | Hand-computed checks of the metric code (`python -m pytest tests -q`) |
| `cluster/` | Pipeline script and SLURM templates for the cluster |
| `docs/cluster.md` | How to run download and training on the cluster (Chinese) |
| `results/` | Metrics and figures, small files only (`results/eval/<run>/`: evaluation outputs) |
| `data/`, `runs/` | Datasets and training outputs, local only (git-ignored) |

## Data and license

Open Images Dataset V7 (Google). Annotations: CC BY 4.0. Images: listed as CC BY 2.0 by their Flickr authors; per-image author and license are in the Open Images metadata files. Slides and web pages that show dataset images credit the source.

Objects365 (Shao et al., ICCV 2019), used for the 8 extra classes, via HuggingFace mirrors of its annotations and images. Its official license terms are not verified yet; third-party mirrors list CC BY 4.0.
