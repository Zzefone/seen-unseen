"""Detection metrics in plain numpy: IoU, COCO-style matching, AP, P/R/F1 against confidence, AUROC.

Used by scripts/evaluate.py; checked against hand-computed cases in tests/test_det_metrics.py.

Data layout (pandas DataFrames, boxes normalised to [0, 1] in the image as stored; IoU does not change
under separate x/y scaling, so normalised boxes give the same IoU as pixel boxes):
    gt   columns image, cls, x1, y1, x2, y2
    det  columns image, cls, conf, x1, y1, x2, y2

Matching follows COCO / Ultralytics 8.4: per image and class, detections are taken in order of
decreasing confidence; each one is matched to the unmatched ground-truth box of the same class with
the highest IoU, if that IoU >= the threshold. This is done separately for each IoU threshold.
AP is COCO's 101-point interpolated AP (precision envelope sampled at recall 0, 0.01, ..., 1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

IOU_THRS = np.round(np.linspace(0.5, 0.95, 10), 2)
REC_X = np.linspace(0, 1, 101)
BOX = ["x1", "y1", "x2", "y2"]


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between boxes a (N, 4) and b (M, 4) in xyxy."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).clip(0).prod(1)
    area_b = (b[:, 2:] - b[:, :2]).clip(0).prod(1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def greedy_match(iou: np.ndarray, thrs: np.ndarray = IOU_THRS) -> np.ndarray:
    """iou: (n_gt, n_det) with detections already sorted by decreasing confidence.

    Returns tp (n_det, n_thr) bool."""
    n_gt, n_det = iou.shape
    tp = np.zeros((n_det, len(thrs)), bool)
    if n_gt == 0 or n_det == 0:
        return tp
    matched = np.zeros((n_gt, len(thrs)), bool)
    cols = np.arange(len(thrs))
    for j in np.flatnonzero((iou >= thrs.min()).any(0)):
        avail = np.where(matched, -1.0, iou[:, j, None])  # (n_gt, n_thr)
        k = avail.argmax(0)
        hit = avail[k, cols] >= thrs
        tp[j] = hit
        matched[k[hit], cols[hit]] = True
    return tp


def match(gt: pd.DataFrame, det: pd.DataFrame, thrs: np.ndarray = IOU_THRS) -> pd.DataFrame:
    """Return det sorted by (cls, -conf) with tp columns tp50 ... tp95 (one per IoU threshold).

    Ties in confidence keep the input order (stable sort), as in Ultralytics."""
    det = det.reset_index(drop=True)
    det = det.iloc[np.lexsort((-det.conf.to_numpy(), det.cls.to_numpy()))].reset_index(drop=True)
    tp = np.zeros((len(det), len(thrs)), bool)
    if len(det) and len(gt):
        g_groups = {k: v[BOX].to_numpy() for k, v in gt.groupby(["image", "cls"], sort=False)}
        for key, idx in det.groupby(["image", "cls"], sort=False).indices.items():
            g = g_groups.get(key)
            if g is None:
                continue
            idx = idx[np.argsort(-det.conf.to_numpy()[idx], kind="stable")]
            tp[idx] = greedy_match(box_iou(g, det.loc[idx, BOX].to_numpy()), thrs)
    cols = [f"tp{int(round(t * 100))}" for t in thrs]
    return pd.concat([det, pd.DataFrame(tp, columns=cols)], axis=1)


def ap_101(tp: np.ndarray, n_gt: int) -> tuple[float, np.ndarray]:
    """COCO AP from a tp vector ordered by decreasing confidence. Returns (AP, precision at REC_X)."""
    if n_gt == 0:
        return float("nan"), np.full(REC_X.shape, np.nan)
    if len(tp) == 0:
        return 0.0, np.zeros(REC_X.shape)
    tpc = np.cumsum(tp)
    recall = tpc / n_gt
    precision = tpc / np.arange(1, len(tp) + 1)
    env = np.maximum.accumulate(precision[::-1])[::-1]
    i = np.searchsorted(recall, REC_X, side="left")  # first detection reaching each recall level
    pr = np.where(i < len(env), env[np.minimum(i, len(env) - 1)], 0.0)
    return float(pr.mean()), pr


def per_class(matched: pd.DataFrame, gt: pd.DataFrame, classes: list[str], conf_thr: float | None = None,
              thrs: np.ndarray = IOU_THRS) -> pd.DataFrame:
    """Per-class AP50, AP50-95 and (if conf_thr) precision / recall / F1 at IoU 0.5 and conf >= conf_thr.

    Classes without ground truth get NaN AP (and are left out of the mean, as in Ultralytics)."""
    cols = [f"tp{int(round(t * 100))}" for t in thrs]
    n_gt = gt.cls.value_counts()
    rows = []
    for c, name in enumerate(classes):
        d = matched[matched.cls == c]  # already sorted by -conf within class
        ng = int(n_gt.get(c, 0))
        aps = [ap_101(d[col].to_numpy(), ng)[0] for col in cols]
        r = {"cls": name, "n_gt": ng, "n_det": len(d), "AP50": aps[0], "AP50_95": float(np.mean(aps)),
             "AP75": aps[cols.index("tp75")] if "tp75" in cols else np.nan}
        if conf_thr is not None:
            k = d[d.conf >= conf_thr]
            tp = int(k.tp50.sum())
            r.update(n_det_thr=len(k), tp_thr=tp, P=tp / len(k) if len(k) else np.nan,
                     R=tp / ng if ng else np.nan)
            r["F1"] = f1(r["P"], r["R"], tp)
        rows.append(r)
    return pd.DataFrame(rows)


def f1(p, r, n_tp=None):
    """Harmonic mean; 0 when there is no true positive (precision may then be undefined, i.e. NaN)."""
    p, r = np.asarray(p, float), np.asarray(r, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = 2 * p * r / (p + r)
    zero = (r == 0) if n_tp is None else (np.asarray(n_tp) == 0) & ~np.isnan(r)
    out = np.where(zero, 0.0, out)
    return out if out.ndim else float(out)


def conf_curves(matched: pd.DataFrame, gt: pd.DataFrame, n_cls: int, grid: np.ndarray) -> dict[str, np.ndarray]:
    """Precision, recall, F1 at IoU 0.5 for every confidence threshold in grid. Arrays are (n_cls, len(grid)).

    Precision is NaN when a class has no detection above the threshold (F1 is then 0); classes without
    ground truth are NaN everywhere."""
    n_gt = gt.cls.value_counts()
    P = np.full((n_cls, len(grid)), np.nan)
    R = np.full((n_cls, len(grid)), np.nan)
    for c in range(n_cls):
        ng = int(n_gt.get(c, 0))
        if ng == 0:
            continue
        d = matched[matched.cls == c]
        conf = d.conf.to_numpy()[::-1]          # increasing
        tp = d.tp50.to_numpy()[::-1]
        tp_above = np.concatenate([np.cumsum(tp[::-1])[::-1], [0]])  # tp with conf >= conf[i]
        i = np.searchsorted(conf, grid, side="left")
        n_det = len(conf) - i
        n_tp = tp_above[i]
        P[c] = np.where(n_det > 0, n_tp / np.maximum(n_det, 1), np.nan)
        R[c] = n_tp / ng
    return {"P": P, "R": R, "F1": f1(P, R)}


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score of a positive > score of a negative), ties count one half (Mann-Whitney U)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    avg_rank = np.cumsum(cnt) - (cnt - 1) / 2  # 1-based average rank of each distinct value
    u = avg_rank[inv[: len(pos)]].sum() - len(pos) * (len(pos) + 1) / 2
    return float(u / (len(pos) * len(neg)))
