"""Evaluate one trained model: confidence threshold on val, T1, T3 and the unknown-object score (plan 3.1, 3.2).

    python scripts/evaluate.py runs/E1/weights/best.pt                    # every part whose data exists
    python scripts/evaluate.py runs/E1/weights/best.pt --parts val t1     # only some parts
    python scripts/evaluate.py runs/E1/weights/best.pt --device 0 --batch 32

Needs data/yolo/*.txt (scripts/build_dataset.py) and, for T3, data/t3 (scripts/t3_build.py).
Predictions are cached in runs/eval/<run>/ (git-ignored) and reused while the weights file is unchanged;
metrics and figures go to results/eval/<run>/. <run> is the experiment folder name (runs/E1/weights/best.pt
-> E1) unless --name is given.

Parts
  val      confidence threshold tau = argmax of the mean F1 over the 14 classes on our val split (IoU 0.5),
           and the unknown threshold u = score that keeps 95% of correct val detections at conf >= tau.
           Writes threshold.json, threshold_curve.csv/.png. Test sets are never used to choose anything.
  t1       Open Images test, Objects365 test, both: AP50, AP50-95 per class, P/R/F1 at tau, PR curves.
           Detections that cannot be judged are ignored (plan 3.1):
             * on Open Images test images, classes in selection.csv `pos_no_box` (verified present, no box);
             * classes a source cannot label (classes.UNLABELED_IN: the 8 Objects365 classes on Open Images
               images, scarf on Objects365 images).
           Also runs Ultralytics' own val on the same lists as a reference, and our AP code without the
           ignore rules on both Ultralytics' predictions and ours (t1_vs_ultralytics.csv).
  t3       T3-neg FPPI and false-positive image rate (class c counted only on images verified negative for
           c), T3-obj confusion rate and matrix, unverified-pool detection rate (for the audit), and the
           confidence histogram of false vs correct detections.
  unknown  AUROC of the confidence for T1 correct detections vs T3-obj confusions, and the share of
           confusions blocked by u (decided on val).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import det_metrics as dm  # noqa: E402
from classes import CLASSES, CLASS_ID, OI_CLASSES, UNLABELED_IN  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
YOLO = DATA / "yolo"
T3 = DATA / "t3"
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache" / "ultralytics"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # Ultralytics must not pip-install anything here

PRED_CONF = 0.001   # keep (almost) every detection, as Ultralytics val does
MAX_DET = 300
TAU_GRID = np.round(np.arange(0.01, 0.951, 0.01), 2)
KEEP = 0.95         # unknown threshold keeps this share of correct val detections
T1_SETS = {"openimages": "test_openimages.txt", "objects365": "test_objects365.txt"}

# categorical slots 1-3 of the dataviz reference palette (validated), text inks
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2 = "#191919", "#666666"


# ---------------------------------------------------------------- data
def read_list(path: Path) -> list[Path]:
    return [Path(l.strip()) for l in path.read_text().splitlines() if l.strip()]


def source_of(img: Path) -> str:
    return img.parent.parent.name  # data/<source>/images/<name>.jpg


def yolo_gt(images: list[Path]) -> pd.DataFrame:
    rows = []
    for p in images:
        lbl = p.parent.parent / "labels" / f"{p.stem}.txt"
        for line in lbl.read_text().splitlines() if lbl.exists() else []:
            if line.strip():
                c, x, y, w, h = line.split()[:5]
                x, y, w, h = map(float, (x, y, w, h))
                rows.append((p.stem, int(c), x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    return pd.DataFrame(rows, columns=["image", "cls", *dm.BOX])


def ignore_pairs(images: list[Path]) -> pd.DataFrame:
    """(image, cls) pairs whose detections are ignored (see module docstring)."""
    pnb = {}
    sel = DATA / "openimages" / "selection.csv"
    if sel.exists():
        s = pd.read_csv(sel, usecols=["ImageID", "pos_no_box"]).dropna()
        pnb = {r.ImageID: r.pos_no_box.split(";") for r in s.itertuples() if r.pos_no_box}
    rows = []
    for p in images:
        src = source_of(p)
        for c in UNLABELED_IN.get(src, []) + (pnb.get(p.stem, []) if src == "openimages" else []):
            rows.append((p.stem, CLASS_ID[c]))
    return pd.DataFrame(rows, columns=["image", "cls"]).drop_duplicates()


def apply_ignore(det: pd.DataFrame, ign: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split detections into (kept, ignored)."""
    if ign.empty or det.empty:
        return det, det.iloc[:0]
    key = det.image + "|" + det.cls.astype(str)
    drop = key.isin(set(ign.image + "|" + ign.cls.astype(str)))
    return det[~drop].reset_index(drop=True), det[drop].reset_index(drop=True)


def rotate_norm(b: pd.DataFrame, rot: np.ndarray) -> pd.DataFrame:
    """Open Images boxes (XMin..YMax, file frame) -> x1..y2 in the upright image (as scripts/oi_build.py)."""
    x1, x2, y1, y2 = (b[c].to_numpy().copy() for c in ("XMin", "XMax", "YMin", "YMax"))
    out = np.stack([x1, y1, x2, y2], 1)
    for r, (nx1, ny1, nx2, ny2) in {90: (y1, 1 - x2, y2, 1 - x1), 180: (1 - x2, 1 - y2, 1 - x1, 1 - y1),
                                     270: (1 - y2, x1, 1 - y1, x2)}.items():
        m = rot == r
        out[m] = np.stack([nx1, ny1, nx2, ny2], 1)[m]
    b = b.copy()
    b[dm.BOX] = out
    return b


def load_t3() -> tuple[pd.DataFrame, pd.DataFrame, list[Path]]:
    sel = pd.read_csv(T3 / "selection.csv", keep_default_na=False)
    sel = sel[sel.ImageID.map(lambda i: (T3 / "images" / f"{i}.jpg").exists())].reset_index(drop=True)
    boxes = pd.read_csv(T3 / "boxes.csv", keep_default_na=False)
    boxes = boxes[boxes.ImageID.isin(set(sel.ImageID))].reset_index(drop=True)
    boxes = rotate_norm(boxes, boxes.ImageID.map(sel.set_index("ImageID").Rotation).to_numpy())
    boxes = boxes.rename(columns={"ImageID": "image"})
    return sel, boxes, [T3 / "images" / f"{i}.jpg" for i in sel.ImageID]


# ---------------------------------------------------------------- predictions
class Predictor:
    def __init__(self, weights: Path, out: Path, imgsz: int | None, device, batch: int, force: bool):
        from ultralytics import YOLO
        self.weights, self.out, self.device, self.batch, self.force = weights, out, device, batch, force
        self.model = YOLO(str(weights))
        args = getattr(self.model, "ckpt", {}) or {}
        self.imgsz = imgsz or int((args.get("train_args") or {}).get("imgsz", 640))
        st = weights.stat()
        self.tag = f"{weights.resolve()}|{st.st_size}|{st.st_mtime_ns}|{self.imgsz}|{PRED_CONF}|{MAX_DET}"
        out.mkdir(parents=True, exist_ok=True)

    def predict(self, name: str, images: list[Path]) -> pd.DataFrame:
        """All detections with conf >= PRED_CONF; boxes normalised to the image (cached)."""
        cache, meta = self.out / f"pred_{name}.csv.gz", self.out / f"pred_{name}.json"
        key = hashlib.md5((self.tag + "|" + "|".join(sorted(p.stem for p in images))).encode()).hexdigest()
        if not self.force and cache.exists() and meta.exists() and json.loads(meta.read_text()).get("key") == key:
            return pd.read_csv(cache, dtype={"image": str})
        print(f"predicting {name}: {len(images):,} images at imgsz {self.imgsz}", flush=True)
        rows = []
        for i in range(0, len(images), 256):  # chunks keep memory flat on long lists
            for r in self.model.predict([str(p) for p in images[i:i + 256]], imgsz=self.imgsz, conf=PRED_CONF,
                                        max_det=MAX_DET, device=self.device, batch=self.batch, verbose=False,
                                        stream=True):
                b = r.boxes
                if b is None or len(b) == 0:
                    continue
                xy = b.xyxyn.cpu().numpy()
                stem = Path(r.path).stem
                rows.extend((stem, int(c), float(s), *map(float, x)) for c, s, x in
                            zip(b.cls.cpu().numpy(), b.conf.cpu().numpy(), xy))
        det = pd.DataFrame(rows, columns=["image", "cls", "conf", *dm.BOX])
        det.to_csv(cache, index=False, float_format="%.6g")
        meta.write_text(json.dumps({"key": key, "weights": str(self.weights), "imgsz": self.imgsz,
                                    "n_images": len(images)}, indent=1))
        return det

    def ultralytics_val(self, name: str, list_file: Path) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
        """Ultralytics val on one image list: per-class table, summary, and its predictions (normalised)."""
        yaml = self.out / f"data_{name}.yaml"
        names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
        yaml.write_text(f"path: {YOLO.resolve().as_posix()}\ntrain: {list_file.resolve().as_posix()}\n"
                        f"val: {list_file.resolve().as_posix()}\nnames:\n{names}\n")
        m = self.model.val(data=str(yaml), split="val", imgsz=self.imgsz, batch=self.batch, conf=PRED_CONF,
                           max_det=MAX_DET, device=self.device, project=str(self.out), name=f"ultra_{name}",
                           exist_ok=True, plots=True, save_json=True, verbose=False)
        box = m.box
        rows = [{"cls": CLASSES[int(c)], "AP50": float(box.ap50[i]), "AP50_95": float(box.ap[i]),
                 "P_maxF1": float(box.p[i]), "R_maxF1": float(box.r[i])} for i, c in enumerate(box.ap_class_index)]
        summary = {"mAP50": float(box.map50), "mAP50_95": float(box.map), "P_maxF1": float(box.mp),
                   "R_maxF1": float(box.mr)}
        preds = pd.DataFrame()
        pj = Path(m.save_dir) / "predictions.json"
        if pj.exists():
            from PIL import Image
            j = pd.DataFrame(json.loads(pj.read_text()))
            if len(j):
                sizes = {p.stem: Image.open(p).size for p in read_list(list_file)}
                stem = j.file_name.map(lambda f: Path(f).stem)
                W = stem.map(lambda s: sizes[s][0]).to_numpy(float)
                H = stem.map(lambda s: sizes[s][1]).to_numpy(float)
                bb = np.stack(j.bbox.to_numpy())
                preds = pd.DataFrame({"image": stem, "cls": j.category_id.astype(int) - 1, "conf": j.score,
                                      "x1": bb[:, 0] / W, "y1": bb[:, 1] / H, "x2": (bb[:, 0] + bb[:, 2]) / W,
                                      "y2": (bb[:, 1] + bb[:, 3]) / H})
        return pd.DataFrame(rows), summary, preds


# ---------------------------------------------------------------- helpers
def summarize(tab: pd.DataFrame) -> dict:
    has = tab[tab.n_gt > 0]
    out = {"n_classes": int(len(has)), "mAP50": float(has.AP50.mean()), "mAP50_95": float(has.AP50_95.mean())}
    for k in ("P", "R", "F1"):
        if k in has:
            out[k] = float(has[k].mean())  # NaN precision (no detection) is left out, as with pandas mean
    return out


def jdump(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=1, default=lambda x: None if x != x else float(x)))


def style(ax, title=None, xlabel=None, ylabel=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=INK, fontsize=9, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=8)


def plt_():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# ---------------------------------------------------------------- parts
def part_val(pr: Predictor, res: Path) -> dict:
    images = read_list(YOLO / "val.txt")
    gt = yolo_gt(images)
    det, ign = apply_ignore(pr.predict("val", images), ignore_pairs(images))
    m = dm.match(gt, det)
    cur = dm.conf_curves(m, gt, len(CLASSES), TAU_GRID)
    has = np.array([(gt.cls == c).any() for c in range(len(CLASSES))])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # mean P is undefined where no class has a detection
        mean = {k: np.nanmean(v[has], 0) for k, v in cur.items()}
    i = int(np.nanargmax(mean["F1"]))
    tau = float(TAU_GRID[i])
    tp_conf = m[(m.conf >= tau) & m.tp50].conf.to_numpy()
    u = float(np.quantile(tp_conf, 1 - KEEP, method="lower")) if len(tp_conf) else float("nan")
    out = {"tau": tau, "mean_F1": float(mean["F1"][i]), "mean_P": float(mean["P"][i]), "mean_R": float(mean["R"][i]),
           "n_classes": int(has.sum()), "unknown_u": u, "unknown_keep": KEEP, "n_correct_val": int(len(tp_conf)),
           "n_images": len(images), "n_ignored_dets": int(len(ign)), "imgsz": pr.imgsz,
           "per_class_F1_at_tau": {CLASSES[c]: float(cur["F1"][c, i]) for c in range(len(CLASSES)) if has[c]}}
    jdump(out, res / "threshold.json")
    curve = pd.DataFrame({"tau": TAU_GRID, **{f"mean_{k}": v for k, v in mean.items()}})
    for c in np.flatnonzero(has):
        curve[f"F1_{CLASSES[c]}"] = cur["F1"][c]
    curve.to_csv(res / "threshold_curve.csv", index=False, float_format="%.4f")

    plt = plt_()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for k, col in (("F1", C1), ("P", C2), ("R", C3)):
        ax.plot(TAU_GRID, mean[k], color=col, lw=2, label=f"mean {k}")
    ax.axvline(tau, color=INK2, lw=1, ls="--")
    ax.text(tau + 0.01, 0.96, f"tau = {tau:.2f}", color=INK, fontsize=8, va="top")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks(np.arange(0, 1.01, 0.1))
    style(ax, f"val: mean over {has.sum()} classes with boxes, IoU 0.5 (P undefined where a class has no detection)",
          "confidence threshold tau", "")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(res / "threshold_curve.png", dpi=150)
    plt.close(fig)
    print(f"val: tau = {tau:.2f} (mean F1 {out['mean_F1']:.3f}), unknown u = {u:.3f}")
    return out


def t1_data(pr: Predictor):
    """Per set: (images, gt, det kept, det ignored). 'combined' = both sources."""
    sets = {}
    for name, lst in T1_SETS.items():
        if (YOLO / lst).exists() and read_list(YOLO / lst):
            sets[name] = read_list(YOLO / lst)
    allimg = [p for v in sets.values() for p in v]
    det_all = pr.predict("test", allimg)
    out = {}
    for name, images in {**sets, "combined": allimg}.items():
        stems = {p.stem for p in images}
        det = det_all[det_all.image.isin(stems)].reset_index(drop=True)
        kept, ign = apply_ignore(det, ignore_pairs(images))
        out[name] = (images, yolo_gt(images), kept, ign, det)
    return out


def part_t1(pr: Predictor, res: Path, tau: float, ultra: bool) -> dict:
    data = t1_data(pr)
    tabs, summ, curves, cmp_rows = [], {}, {}, []
    for name, (images, gt, kept, ign, det_raw) in data.items():
        m = dm.match(gt, kept)
        tab = dm.per_class(m, gt, CLASSES, tau)
        tab.insert(0, "set", name)
        tab["n_ignored"] = [int((ign.cls == c).sum()) for c in range(len(CLASSES))]
        tab["n_ignored_thr"] = [int(((ign.cls == c) & (ign.conf >= tau)).sum()) for c in range(len(CLASSES))]
        tabs.append(tab)
        s = summarize(tab)
        s.update(n_images=len(images), n_gt=int(len(gt)), n_ignored=int(len(ign)),
                 n_ignored_thr=int((ign.conf >= tau).sum()), tau=tau)
        summ[name] = s
        curves[name] = {c: dm.ap_101(m[m.cls == c].tp50.to_numpy(), int((gt.cls == c).sum()))[1]
                        for c in range(len(CLASSES))}
        # same AP code without the ignore rules, for the comparison with Ultralytics
        raw = summarize(dm.per_class(dm.match(gt, det_raw), gt, CLASSES))
        row = {"set": name, "ours_with_ignore_mAP50": s["mAP50"], "ours_with_ignore_mAP50_95": s["mAP50_95"],
               "ours_no_ignore_mAP50": raw["mAP50"], "ours_no_ignore_mAP50_95": raw["mAP50_95"]}
        if ultra and name in T1_SETS:
            utab, usum, upred = pr.ultralytics_val(name, YOLO / T1_SETS[name])
            utab.insert(0, "set", name)
            row.update(ultralytics_mAP50=usum["mAP50"], ultralytics_mAP50_95=usum["mAP50_95"])
            if len(upred):  # our AP code on Ultralytics' own predictions: should reproduce its numbers
                utk = dm.per_class(dm.match(gt, upred), gt, CLASSES)
                ur = summarize(utk)
                utab = utab.merge(utk[["cls", "AP50", "AP50_95"]].rename(
                    columns={"AP50": "AP50_ours_same_preds", "AP50_95": "AP50_95_ours_same_preds"}), on="cls")
                row.update(ours_on_ultralytics_preds_mAP50=ur["mAP50"], ours_on_ultralytics_preds_mAP50_95=ur["mAP50_95"],
                           max_abs_diff_AP50_95_same_preds=float((utab.AP50_95 - utab.AP50_95_ours_same_preds).abs().max()),
                           n_dets_ultralytics=len(upred), n_dets_ours=len(det_raw))
            utab.to_csv(res / f"t1_ultralytics_{name}.csv", index=False, float_format="%.5f")
        cmp_rows.append(row)
    t = pd.concat(tabs, ignore_index=True)
    t.to_csv(res / "t1_metrics.csv", index=False, float_format="%.4f")
    jdump(summ, res / "t1_summary.json")
    pd.DataFrame(cmp_rows).to_csv(res / "t1_vs_ultralytics.csv", index=False, float_format="%.4f")
    plot_pr(curves, t, res / "t1_pr_curves.png")
    for name, s in summ.items():
        print(f"T1 {name:10s}: mAP50 {s['mAP50']:.4f}  mAP50-95 {s['mAP50_95']:.4f}  ({s['n_images']} images, "
              f"{s['n_ignored']} detections ignored)")
    return summ


def plot_pr(curves: dict, tab: pd.DataFrame, path: Path) -> None:
    plt = plt_()
    fig, axes = plt.subplots(2, 7, figsize=(15, 4.8), sharex=True, sharey=True)
    colors = {"openimages": C1, "objects365": C2, "combined": C3}
    for c, ax in enumerate(axes.flat):
        for name, cur in curves.items():
            pr = cur[c]
            if np.isnan(pr).all():
                continue
            ap = tab[(tab.set == name) & (tab.cls == CLASSES[c])].AP50.iloc[0]
            ax.plot(dm.REC_X, pr, color=colors[name], lw=1.6, label=f"{name} {ap:.2f}")
        style(ax, CLASSES[c])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        if ax.lines:
            ax.legend(frameon=False, fontsize=6, labelcolor=INK2, loc="lower left", handlelength=1)
    fig.supxlabel("recall", color=INK2, fontsize=9)
    fig.supylabel("precision (IoU 0.5)", color=INK2, fontsize=9)
    fig.suptitle("T1 precision-recall per class (legend: test set, AP50; ignore rules applied)", color=INK,
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def t3_eval(pr: Predictor, tau: float):
    """Shared by t3 / unknown / audit: T3 tables and false-detection lists at conf >= tau."""
    sel, boxes, images = load_t3()
    det = pr.predict("t3", images)
    det = det.merge(sel[["ImageID", "in_neg", "in_obj", "in_pool", "neg_classes"]],
                    left_on="image", right_on="ImageID", how="left").drop(columns="ImageID")
    out = {"sel": sel, "boxes": boxes, "det": det}

    # T3-neg: class c only on images verified negative for c
    neg = sel[sel.in_neg == 1]
    negpairs = {(r.ImageID, CLASS_ID[c]) for r in neg.itertuples() for c in r.neg_classes.split(";") if c}
    dn = det[det.in_neg == 1]
    dn = dn.assign(verified=[(i, c) in negpairs for i, c in zip(dn.image, dn.cls)])
    out["neg_fp"] = dn[dn.verified]
    out["negpairs"] = negpairs
    out["neg_det"] = dn

    # T3-obj: novel boxes covered (IoU >= 0.5) by a detection that does not match a box of our classes
    nov = boxes[(boxes.evaluated == 1) & (boxes.overlaps_target == 0)].reset_index(drop=True)
    tgt = boxes[boxes.group == "target"].copy()
    tgt["cls"] = tgt.cls.map(CLASS_ID)
    do = det[(det.in_obj == 1) & (det.conf >= tau)].reset_index(drop=True)
    correct = np.zeros(len(do), bool)
    tg = {k: v[dm.BOX].to_numpy() for k, v in tgt.groupby(["image", "cls"])}
    for (img, c), idx in do.groupby(["image", "cls"]).indices.items():
        if (img, c) in tg:
            correct[idx] = (dm.box_iou(do.loc[idx, dm.BOX].to_numpy(), tg[(img, c)]) >= 0.5).any(1)
    do = do[~correct].reset_index(drop=True)
    cover = []  # (novel box index, det index) with IoU >= 0.5
    dg = do.groupby("image").indices
    for img, nidx in nov.groupby("image").indices.items():
        if img not in dg:
            continue
        didx = dg[img]
        iou = dm.box_iou(nov.loc[nidx, dm.BOX].to_numpy(), do.loc[didx, dm.BOX].to_numpy())
        for a, b in zip(*np.nonzero(iou >= 0.5)):
            cover.append((nidx[a], didx[b]))
    cv = pd.DataFrame(cover, columns=["box", "det"])
    cv["conf"] = do.conf.to_numpy()[cv.det] if len(cv) else []
    cv["cls"] = do.cls.to_numpy()[cv.det] if len(cv) else []
    top = cv.sort_values("conf", ascending=False).drop_duplicates("box")  # highest-confidence cover per box
    nov["pred"] = nov.index.map(dict(zip(top.box, top.cls))).astype("Int64")
    nov["pred_conf"] = nov.index.map(dict(zip(top.box, top.conf)))
    out["nov"] = nov
    cvd = cv.merge(nov[["group", "label"]], left_on="box", right_index=True)
    out["obj_fp"] = do.loc[sorted(set(cvd[cvd.group != "ambiguous"].det))]  # each detection once
    out["obj_fp_near"] = do.loc[sorted(set(cvd[cvd.group == "near"].det))]
    out["obj_fp_far"] = do.loc[sorted(set(cvd[cvd.group == "far"].det))]
    out["n_overlap_excluded"] = int(((boxes.evaluated == 1) & (boxes.overlaps_target == 1)).sum())
    return out


def part_t3(pr: Predictor, res: Path, tau: float, t1_correct: np.ndarray | None) -> dict:
    e = t3_eval(pr, tau)
    sel, det, nov = e["sel"], e["det"], e["nov"]
    summ = {"tau": tau}

    # ---- T3-neg
    neg = sel[sel.in_neg == 1]
    rows = []
    fp = e["neg_fp"][e["neg_fp"].conf >= tau]
    for c in OI_CLASSES:
        n_img = sum(1 for _, k in e["negpairs"] if k == CLASS_ID[c])
        n_fp = int((fp.cls == CLASS_ID[c]).sum())
        rows.append({"cls": c, "n_images_verified_neg": n_img, "n_fp": n_fp,
                     "n_images_with_fp": int(fp[fp.cls == CLASS_ID[c]].image.nunique()),
                     "FPPI": n_fp / n_img if n_img else np.nan})
    tn = pd.DataFrame(rows)
    tn.to_csv(res / "t3_neg_fppi.csv", index=False, float_format="%.4f")
    dn_all = e["neg_det"][e["neg_det"].conf >= tau]
    summ["neg"] = {"n_images": int(len(neg)), "mean_FPPI": float(tn.FPPI.mean()),
                   "fp_image_rate": float(fp.image.nunique() / len(neg)) if len(neg) else np.nan,
                   "any_det_image_rate_unverified": float(dn_all.image.nunique() / len(neg)) if len(neg) else np.nan,
                   "dets_per_image_unverified": float(len(dn_all) / len(neg)) if len(neg) else np.nan}
    # FPPI against tau (report only)
    grid = TAU_GRID[(TAU_GRID >= 0.1 - 1e-9) & (TAU_GRID <= 0.9 + 1e-9)]
    nimg = {CLASS_ID[c]: max(1, sum(1 for _, k in e["negpairs"] if k == CLASS_ID[c])) for c in OI_CLASSES}
    f = e["neg_fp"]
    fppi_curve = [np.mean([((f.cls == k) & (f.conf >= t)).sum() / n for k, n in nimg.items()]) for t in grid]

    # ---- T3-obj
    nov = nov.copy()
    nov["pred_name"] = nov.pred.map(lambda x: CLASSES[int(x)] if pd.notna(x) else "none")
    nov.to_csv(res / "t3_obj_boxes.csv", index=False, float_format="%.4f",
               columns=["image", "group", "label", *dm.BOX, "pred_name", "pred_conf"])
    by = nov.groupby(["group", "label"]).agg(n_boxes=("pred", "size"), n_confused=("pred", lambda s: s.notna().sum()))
    by["confusion_rate"] = by.n_confused / by.n_boxes
    by.reset_index().to_csv(res / "t3_obj_confusion_rate.csv", index=False, float_format="%.4f")
    grp = nov.groupby("group").pred.agg(lambda s: s.notna().mean())
    summ["obj"] = {"n_boxes": int(len(nov)), "n_images": int(nov.image.nunique()),
                   "n_boxes_overlapping_ours_excluded": e["n_overlap_excluded"],
                   **{f"confusion_rate_{g}": float(v) for g, v in grp.items()},
                   "confusion_rate_near_far": float(nov[nov.group != "ambiguous"].pred.notna().mean())}
    rowkey = np.where(nov.group == "far", "far (all)", nov.label)
    cm = pd.crosstab(pd.Series(rowkey, name="novel"), pd.Series(nov.pred_name.to_numpy(), name="detected_as"),
                     normalize="index")
    cm = cm.reindex(columns=[c for c in CLASSES + ["none"]], fill_value=0.0)
    order = (nov[nov.group == "near"].label.drop_duplicates().sort_values().tolist()
             + nov[nov.group == "ambiguous"].label.drop_duplicates().sort_values().tolist() + ["far (all)"])
    cm = cm.reindex([o for o in order if o in cm.index])
    cm.to_csv(res / "t3_obj_confusion_matrix.csv", float_format="%.4f")
    plot_cm(cm, nov, res / "t3_obj_confusion_matrix.png", tau)

    # ---- unverified pool (corrected later by the manual audit)
    pool = sel[sel.in_pool == 1]
    dp = det[(det.in_pool == 1) & (det.conf >= tau)]
    summ["pool"] = {"n_images": int(len(pool)), "dets_per_image": float(len(dp) / len(pool)) if len(pool) else np.nan,
                    "any_det_image_rate": float(dp.image.nunique() / len(pool)) if len(pool) else np.nan,
                    "dets_per_class": {CLASSES[c]: int(n) for c, n in dp.cls.value_counts().sort_index().items()}}
    jdump(summ, res / "t3_summary.json")

    # ---- plots: FPPI curve, confidence histogram
    plt = plt_()
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(grid, fppi_curve, color=C1, lw=2)
    ax.axvline(tau, color=INK2, lw=1, ls="--")
    ax.text(tau + 0.01, 0.96, f"tau = {tau:.2f}", color=INK, fontsize=8, va="top", transform=ax.get_xaxis_transform())
    style(ax, "T3-neg: mean false positives per verified-negative image (6 Open Images classes)",
          "confidence threshold tau", "FPPI")
    fig.tight_layout()
    fig.savefig(res / "t3_fppi_curve.png", dpi=150)
    plt.close(fig)

    false_conf = np.concatenate([fp.conf.to_numpy(), e["obj_fp"].conf.to_numpy()])
    if t1_correct is not None:
        fig, ax = plt.subplots(figsize=(6, 3.4))
        bins = np.linspace(tau, 1, 21)
        for v, col, lab in ((t1_correct, C1, f"T1 correct (n={len(t1_correct)})"),
                            (false_conf, C2, f"T3 false: neg + obj (n={len(false_conf)})")):
            if len(v):
                ax.hist(v, bins=bins, histtype="step", lw=2, color=col, density=True, label=lab)
        style(ax, f"confidence of detections at conf >= tau = {tau:.2f}", "confidence", "density")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
        fig.tight_layout()
        fig.savefig(res / "t3_conf_hist.png", dpi=150)
        plt.close(fig)
        pd.DataFrame({"kind": ["t1_correct"] * len(t1_correct) + ["t3_neg_fp"] * len(fp) + ["t3_obj_fp"] * len(e["obj_fp"]),
                      "conf": np.concatenate([t1_correct, false_conf])}).to_csv(
            res / "t3_conf_values.csv", index=False, float_format="%.4f")
    print(f"T3-neg: {summ['neg']['n_images']} images, mean FPPI {summ['neg']['mean_FPPI']:.4f}, "
          f"FP image rate {summ['neg']['fp_image_rate']:.4f}")
    print(f"T3-obj: {summ['obj']['n_boxes']} boxes, confusion near+far {summ['obj']['confusion_rate_near_far']:.4f}")
    return summ


def plot_cm(cm: pd.DataFrame, nov: pd.DataFrame, path: Path, tau: float) -> None:
    from matplotlib.colors import LinearSegmentedColormap
    plt = plt_()
    blues = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0f4a96"])
    n = nov.assign(row=np.where(nov.group == "far", "far (all)", nov.label)).row.value_counts()
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(cm) + 1.8))
    ax.imshow(cm.to_numpy(), cmap=blues, vmin=0, vmax=max(0.2, float(cm.drop(columns="none").to_numpy().max())),
              aspect="auto")
    ax.set_xticks(range(cm.shape[1]), cm.columns, rotation=45, ha="right", fontsize=8, color=INK2)
    ax.set_yticks(range(len(cm)), [f"{r} ({n.get(r, 0)})" for r in cm.index], fontsize=8, color=INK2)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1] - 1):
            v = cm.iat[i, j]
            if v >= 0.005:
                ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=7,
                        color="#ffffff" if v > 0.6 * ax.images[0].norm.vmax else INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"T3-obj: % of novel boxes covered (IoU >= 0.5) by a detection of each class, conf >= {tau:.2f}"
                 "\nrows: novel class (n boxes); last column 'none' = not covered", color=INK, fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def part_unknown(res: Path, thr: dict, t1_correct: np.ndarray, e: dict) -> dict:
    u, tau = thr["unknown_u"], thr["tau"]
    neg_fp = e["neg_fp"][e["neg_fp"].conf >= tau].conf.to_numpy()
    out = {"tau": tau, "u_from_val": u, "keep_target": KEEP, "n_t1_correct": int(len(t1_correct)),
           "t1_correct_kept_at_u": float((t1_correct >= u).mean()) if len(t1_correct) else np.nan}
    for name, key in (("obj", "obj_fp"), ("obj_near", "obj_fp_near"), ("obj_far", "obj_fp_far")):
        neg = e[key].conf.to_numpy()
        out[f"n_{name}_fp"] = int(len(neg))
        out[f"auroc_t1_vs_{name}"] = dm.auroc(t1_correct, neg)
        out[f"{name}_fp_blocked_at_u"] = float((neg < u).mean()) if len(neg) else np.nan
    out["n_neg_fp"] = int(len(neg_fp))
    out["auroc_t1_vs_neg"] = dm.auroc(t1_correct, neg_fp)
    out["neg_fp_blocked_at_u"] = float((neg_fp < u).mean()) if len(neg_fp) else np.nan
    # for reference only (not a decision): the threshold that keeps 95% of T1 correct detections
    if len(t1_correct):
        u_t1 = float(np.quantile(t1_correct, 1 - KEEP, method="lower"))
        neg = e["obj_fp"].conf.to_numpy()
        out["reference_u_from_t1"] = u_t1
        out["reference_obj_fp_blocked_at_u_t1"] = float((neg < u_t1).mean()) if len(neg) else np.nan
    jdump(out, res / "unknown.json")
    print(f"unknown: AUROC T1 correct vs T3-obj false {out['auroc_t1_vs_obj']:.3f}; at u = {u:.3f}: "
          f"T1 correct kept {out['t1_correct_kept_at_u']:.3f}, T3-obj false blocked {out['obj_fp_blocked_at_u']:.3f}")
    return out


def t1_correct_conf(pr: Predictor, tau: float) -> np.ndarray:
    images, gt, kept, _, _ = t1_data(pr)["combined"]
    m = dm.match(gt, kept)
    return m[(m.conf >= tau) & m.tp50].conf.to_numpy()


def run_name(weights: Path) -> str:
    return weights.parent.parent.name if weights.parent.name == "weights" else weights.stem


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", type=Path)
    ap.add_argument("--name", help="output folder name (default: experiment folder of the weights)")
    ap.add_argument("--parts", nargs="+", default=["val", "t1", "t3", "unknown"],
                    choices=["val", "t1", "t3", "unknown"])
    ap.add_argument("--imgsz", type=int, help="default: the training imgsz stored in the weights")
    ap.add_argument("--device", default=None, help="0, cpu ... (default: Ultralytics picks)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--no-ultralytics", action="store_true", help="skip the Ultralytics val reference in t1")
    ap.add_argument("--force", action="store_true", help="predict again even if cached")
    a = ap.parse_args()

    name = a.name or run_name(a.weights)
    res = ROOT / "results" / "eval" / name
    res.mkdir(parents=True, exist_ok=True)
    pr = Predictor(a.weights, ROOT / "runs" / "eval" / name, a.imgsz, a.device, a.batch, a.force)
    thr_file = res / "threshold.json"
    if "val" in a.parts or not thr_file.exists():
        thr = part_val(pr, res)
    else:
        thr = json.loads(thr_file.read_text())
        print(f"using tau = {thr['tau']:.2f} and u = {thr['unknown_u']:.3f} from {thr_file}")
    tau = thr["tau"]
    if "t1" in a.parts:
        part_t1(pr, res, tau, not a.no_ultralytics)
    t3_ok = (T3 / "selection.csv").exists() and (T3 / "images").exists()
    if not t3_ok and ({"t3", "unknown"} & set(a.parts)):
        print("T3 data missing (run scripts/t3_build.py select / download): t3 and unknown skipped")
        return
    t1c = t1_correct_conf(pr, tau) if {"t3", "unknown"} & set(a.parts) else None
    if "t3" in a.parts:
        part_t3(pr, res, tau, t1c)
    if "unknown" in a.parts:
        part_unknown(res, thr, t1c, t3_eval(pr, tau))
    print(f"results -> {res}")


if __name__ == "__main__":
    main()
