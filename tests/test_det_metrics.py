"""Checks of scripts/det_metrics.py and the ignore rule of scripts/evaluate.py on hand-computed cases.

    python -m pytest tests/ -q        (or: python tests/test_det_metrics.py)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import det_metrics as dm  # noqa: E402


def frame(rows, cols):
    return pd.DataFrame(rows, columns=cols)


# One class, two images, 3 ground-truth boxes, 5 detections (see test_ap_by_hand for the sequence).
GT = frame([("A", 0, 0.0, 0.0, 0.2, 0.2), ("A", 0, 0.5, 0.5, 0.7, 0.7), ("B", 0, 0.1, 0.1, 0.3, 0.3)],
           ["image", "cls", *dm.BOX])
DET = frame([
    ("A", 0, 0.9, 0.0, 0.0, 0.2, 0.2),    # exact on A1                    -> TP
    ("A", 0, 0.8, 0.0, 0.0, 0.2, 0.2),    # duplicate of A1                -> FP
    ("B", 0, 0.7, 0.1, 0.1, 0.3, 0.25),   # IoU 0.75 with B1               -> TP up to IoU 0.75, FP above
    ("A", 0, 0.6, 0.8, 0.8, 0.9, 0.9),    # on nothing                     -> FP
    ("A", 0, 0.5, 0.5, 0.5, 0.7, 0.7),    # exact on A2                    -> TP
], ["image", "cls", "conf", *dm.BOX])


def test_iou():
    assert np.isclose(dm.box_iou([[0.1, 0.1, 0.3, 0.3]], [[0.1, 0.1, 0.3, 0.25]])[0, 0], 0.75)
    assert dm.box_iou([[0, 0, 1, 1]], [[2, 2, 3, 3]])[0, 0] == 0


def test_ap_by_hand():
    m = dm.match(GT, DET)
    assert m.tp50.tolist() == [True, False, True, False, True]
    assert m.tp75.tolist() == [True, False, True, False, True]
    assert m.tp80.tolist() == [True, False, False, False, True]
    # IoU 0.5: recall 1/3 1/3 2/3 2/3 1, precision 1 .5 .667 .5 .6 -> envelope 1 .667 .667 .6 .6
    # 101 recall points: 0..0.33 (34 points) -> 1, 0.34..0.66 (33) -> 2/3, 0.67..1 (34) -> 0.6
    ap50, _ = dm.ap_101(m.tp50.to_numpy(), 3)
    assert np.isclose(ap50, (34 * 1 + 33 * 2 / 3 + 34 * 0.6) / 101)
    # IoU 0.8: TP FP FP FP TP -> recall 1/3 .. 2/3, envelope 1 .5 .4 .4 .4 -> 34 points 1, 33 points 0.4, 34 points 0
    ap80, _ = dm.ap_101(m.tp80.to_numpy(), 3)
    assert np.isclose(ap80, (34 + 33 * 0.4) / 101)
    tab = dm.per_class(m, GT, ["c0", "c1"], conf_thr=0.65)
    r = tab.iloc[0]
    # conf >= 0.65 keeps d1 d2 d3: 2 TP of 3 detections, 2 of 3 boxes
    assert np.isclose(r.P, 2 / 3) and np.isclose(r.R, 2 / 3) and np.isclose(r.F1, 2 / 3)
    assert np.isnan(tab.iloc[1].AP50)  # class without ground truth: no AP


def test_highest_iou_and_confidence_order():
    # The higher-confidence detection takes its best box (GT1, IoU 0.905 vs 0.667 with GT2) even though
    # the lower-confidence one is exactly on GT1; that one falls back to GT2 (IoU 0.6): TP at 0.5, FP at 0.65.
    gt = frame([("A", 0, 0.0, 0.0, 0.4, 0.4), ("A", 0, 0.1, 0.0, 0.5, 0.4)], ["image", "cls", *dm.BOX])
    det = frame([("A", 0, 0.5, 0.0, 0.0, 0.4, 0.4), ("A", 0, 0.9, 0.02, 0.0, 0.42, 0.4)],
                ["image", "cls", "conf", *dm.BOX])
    m = dm.match(gt, det)
    assert m.conf.tolist() == [0.9, 0.5]
    assert m.tp50.tolist() == [True, True] and m.tp65.tolist() == [True, False]
    # wrong class never matches
    det2 = det.assign(cls=1)
    assert not dm.match(gt, det2).tp50.any()


def test_conf_curves_match_per_class():
    m = dm.match(GT, DET)
    grid = np.array([0.55, 0.65, 0.95])
    cur = dm.conf_curves(m, GT, 1, grid)
    assert np.allclose(cur["P"][0, :2], [2 / 4, 2 / 3])  # conf >= .55: d1-d4, 2 TP and np.isnan(cur["P"][0, 2])
    assert np.allclose(cur["R"][0], [2 / 3, 2 / 3, 0])
    assert np.isclose(cur["F1"][0, 2], 0)


def test_against_ultralytics():
    """Same tp/conf through Ultralytics' ap_per_class gives the same AP (if Ultralytics is installed)."""
    try:
        from ultralytics.utils.metrics import ap_per_class
    except ImportError:
        return
    rng = np.random.default_rng(0)
    n_det = 200
    tp = np.sort(rng.random((n_det, 10)) < np.linspace(0.6, 0.1, 10), axis=1)[:, ::-1]  # monotone in IoU
    conf = rng.random(n_det)
    pred_cls = rng.integers(0, 3, n_det)
    target_cls = np.repeat([0, 1, 2], [40, 25, 60])
    ap_u = ap_per_class(tp, conf, pred_cls, target_cls)[5]
    for c in range(3):
        k = pred_cls == c
        order = np.argsort(-conf[k], kind="stable")
        ours = [dm.ap_101(tp[k][order, j], int((target_cls == c).sum()))[0] for j in range(10)]
        assert np.allclose(ours, ap_u[c], atol=1e-9), (c, ours, ap_u[c])


def test_auroc():
    assert dm.auroc([0.9, 0.8], [0.8, 0.1]) == 0.875
    assert dm.auroc([1.0], [0.0]) == 1.0
    rng = np.random.default_rng(1)
    pos, neg = rng.integers(0, 10, 50) / 10, rng.integers(0, 8, 30) / 10  # many ties
    brute = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
    assert np.isclose(dm.auroc(pos, neg), brute)


def test_ignore_rule(tmp_path=None):
    import evaluate as ev
    from classes import CLASS_ID
    oi = Path("data/openimages/images/x.jpg")
    o365 = Path("data/objects365/images/y.jpg")
    ign = ev.ignore_pairs([oi, o365])
    pairs = set(zip(ign.image, ign.cls))
    assert ("x", CLASS_ID["key"]) in pairs and ("x", CLASS_ID["glasses"]) not in pairs
    assert ("y", CLASS_ID["scarf"]) in pairs and ("y", CLASS_ID["key"]) not in pairs
    det = frame([("x", CLASS_ID["key"], 0.9, 0, 0, 1, 1), ("x", CLASS_ID["glasses"], 0.9, 0, 0, 1, 1),
                 ("y", CLASS_ID["scarf"], 0.9, 0, 0, 1, 1)], ["image", "cls", "conf", *dm.BOX])
    kept, dropped = ev.apply_ignore(det, ign)
    assert kept.cls.tolist() == [CLASS_ID["glasses"]] and len(dropped) == 2


def test_rotation_matches_oi_build():
    import evaluate as ev
    import oi_build
    b = pd.DataFrame({"cls": ["glasses"] * 3, "XMin": [0.1, 0.2, 0.0], "XMax": [0.3, 0.5, 1.0],
                      "YMin": [0.2, 0.0, 0.4], "YMax": [0.6, 0.1, 0.9]})
    for rot in (0, 90, 180, 270):
        ref = oi_build.rotate_boxes(b, rot)
        got = ev.rotate_norm(b, np.full(len(b), rot))
        assert np.allclose(got[["x1", "y1", "x2", "y2"]].to_numpy(), ref[["x1", "y1", "x2", "y2"]].to_numpy())


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
