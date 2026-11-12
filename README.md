# Seen & Unseen

Closed-set vs. open-vocabulary detection of everyday objects. Final project for the HTI Artificial Intelligence course (Telecom SudParis, 2026).

**Status:** repository set up, no code yet.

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
| `cloud/setup.sh` | Setup script for cloud sessions |
| `scripts/` | Code (to be written) |
| `results/` | Metrics and figures, small files only |
| `data/`, `runs/` | Datasets and training outputs, local only (git-ignored) |
