# Seen & Unseen

Closed-set vs. open-vocabulary detection of everyday objects. Final project for the HTI Artificial Intelligence course (Telecom SudParis, 2026).

**Status:** classes chosen from Open Images statistics (glasses, hat, scarf, watch, headphones, pen); data download script next.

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
| `results/` | Metrics and figures, small files only |
| `data/`, `runs/` | Datasets and training outputs, local only (git-ignored) |

## Data and license

Open Images Dataset V7 (Google). Annotations: CC BY 4.0. Images: listed as CC BY 2.0 by their Flickr authors; per-image author and license are in the Open Images metadata files. Slides and web pages that show dataset images credit the source.
