"""Experiment 7d: Upgraded Stage-3 Cascade Localization on top of `exp7c` Grand Unified predictions!
Uses:
  - Gentle class-specific `shape_v2` fine+coarse degree-4 polynomial kernel refinement + (iou, hit50)
  - Post-refinement `landmarks_v2` (24x24, 192-word) re-verification (present, exact55, exact70, offsets)
  - Optional active Crowd Split child injection (validated strictly on 5-fold OOF first!)
  - Closed-form Stage-3 Nystrom Kernel Ridge + Residual Box Shift (ZERO gradient descent)."""
import json
import logging
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent / 'helpers', Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[2]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from voc import CLASSES, development_sets, iou, objects
from checkpoints import load, save
from fisher import read_image
from localization import adjust
from workers import map_images
import alignment
import separation
import exp6_landmarks_v2 as landmarks_v2
from exp1_fusion import eval_preds, N_CLS
from exp1b_kernel_relational import fit_nystrom, pred_nystrom, iou_aligned_targets
from exp5_cascade_refine import expand_model_fp32, shape_v2_predict, decode

DATA = "data/VOCdevkit"


def refine_one(item, sh_model, lm2_model, top_k=32, n_split=6):
    path, cls, rects, b1, p1, p2_kr, p2_et = item
    image = read_image(path)
    wh = np.array(image.shape[1::-1])
    tables = {}

    def comb(p, a):
        return (p[:, 0] ** a) * (p[:, 1] ** (1. - a))

    s1 = comb(p1, .35)
    s2 = comb(0.65 * p2_kr + 0.35 * p2_et, .38)
    s_blend = s2

    ids_all = np.arange(len(s_blend))
    higher = (s_blend[:, None] < s_blend) | ((s_blend[:, None] == s_blend) & (ids_all[:, None] > ids_all))
    ov0 = iou(b1[:, None], b1) * higher
    same0 = cls[:, None] == cls
    pre_sc = s_blend * np.exp(-6.0 * np.maximum(0., (ov0 * same0).max(1) - .32) ** 2)
    pick = np.argsort(-pre_sc, kind="stable")[:top_k]

    c_p = cls[pick]
    r_p = rects[pick]
    b1_p = b1[pick]
    p1_p, p2k_p, p2e_p = p1[pick], p2_kr[pick], p2_et[pick]
    sb_p = s_blend[pick]

    # Gentle class-specific refinement starting from b1 (avoid overshooting already-refined b1!)
    e0, o0 = alignment.describe(image, r_p, tables)
    out_r = shape_v2_predict(e0, o0, c_p, sh_model, "c")
    box_rc = alignment.step_boxes(image, r_p, out_r[:, :4], 0.85)

    e1, o1 = alignment.describe(image, b1_p, tables)
    out_c = shape_v2_predict(e1, o1, c_p, sh_model, "c")
    out_f1 = shape_v2_predict(e1, o1, c_p, sh_model, "f")
    box_f1 = alignment.step_boxes(image, b1_p, 0.35 * out_c[:, :4] + 0.65 * out_f1[:, :4], 0.55)

    # Blend gently & evaluate final fine kernel quality at box_mid
    box_mid = np.rint(.50 * box_f1 + .15 * box_rc + .35 * b1_p).astype(int)
    e2, o2 = alignment.describe(image, box_mid, tables)
    out_f2 = shape_v2_predict(e2, o2, c_p, sh_model, "f")
    box_f2 = alignment.step_boxes(image, box_mid, out_f2[:, :4], 0.45)

    # Crowd split hypotheses on top n_split detections
    n_sp = min(n_split, len(pick))
    children = separation.divide(box_f2[:n_sp], wh)
    ch_boxes = children.reshape(-1, 4)
    ch_cls = np.repeat(c_p[:n_sp], 4)
    ec, oc = alignment.describe(image, ch_boxes, tables)
    out_ch1 = shape_v2_predict(ec, oc, ch_cls, sh_model, "c")
    ch_ref1 = alignment.step_boxes(image, ch_boxes, out_ch1[:, :4], 0.90)
    ec2, oc2 = alignment.describe(image, ch_ref1, tables)
    out_ch2 = shape_v2_predict(ec2, oc2, ch_cls, sh_model, "f")
    ch_ref2 = alignment.step_boxes(image, ch_ref1, out_ch2[:, :4], 0.60)

    # Re-verify ALL refined boxes + split children with 24x24 192-word landmarks_v2 in ONE batch!
    all_b = np.vstack((box_f2, ch_ref2))
    uniq_b, inv_b = np.unique(all_b, axis=0, return_inverse=True)
    lm2_all = landmarks_v2.scores(image, uniq_b, lm2_model)[inv_b]  # (M, 7, 20)
    lm2_f = lm2_all[:len(pick)]
    lm2_ch = lm2_all[len(pick):]

    ii = np.arange(len(pick))
    lm_own = lm2_f[ii, :, c_p]  # (K, 7): pres, ex55, ex70, dy, dw, dh, dx
    lm_off = lm_own[:, [6, 3, 4, 5]] / np.maximum(.25, lm_own[:, :1])
    box_lm = adjust(box_f2, 0.45 * lm_off, wh)
    box_final = np.rint(.45 * box_f2 + .20 * box_lm + .35 * b1_p).astype(int)

    # Parent split cues
    ch_ii = np.arange(len(ch_cls))
    ch_lm_own = lm2_ch[ch_ii, :, ch_cls]
    ch_e55 = ch_lm_own[:, 1].reshape(n_sp, 4)
    ch_e70 = ch_lm_own[:, 2].reshape(n_sp, 4)
    ch_sh_q = out_ch2[:, 4].reshape(n_sp, 4)
    ch_sh_h = out_ch2[:, 5].reshape(n_sp, 4)
    ch_b = ch_ref2.reshape(n_sp, 4, 4)

    parent_split = np.zeros((len(pick), 18), np.float32)
    for pi in range(n_sp):
        for axis, (a_i, b_i) in enumerate(((0, 1), (2, 3))):
            ov_ab = float(iou(ch_b[pi, a_i], ch_b[pi, b_i]))
            un = np.r_[np.minimum(ch_b[pi, a_i, :2], ch_b[pi, b_i, :2]),
                       np.maximum(ch_b[pi, a_i, 2:], ch_b[pi, b_i, 2:])]
            ov_un = float(iou(un, box_f2[pi]))
            min_e55 = min(ch_e55[pi, a_i], ch_e55[pi, b_i])
            min_e70 = min(ch_e70[pi, a_i], ch_e70[pi, b_i])
            sum_e55 = ch_e55[pi, a_i] + ch_e55[pi, b_i]
            min_sh = min(ch_sh_q[pi, a_i], ch_sh_q[pi, b_i])
            min_h = min(ch_sh_h[pi, a_i], ch_sh_h[pi, b_i])
            parent_split[pi, 9 * axis:9 * axis + 9] = [
                ov_ab, ov_un, min_e55, min_e70, sum_e55, min_sh, min_h,
                min_e55 - lm_own[pi, 1], min_sh - out_f2[pi, 4],
            ]

    pres_f, ex55_f, ex70_f = lm2_f[:, 0], lm2_f[:, 1], lm2_f[:, 2]
    own_p, max_p = pres_f[ii, c_p], pres_f.max(1)
    own_e55, max_e55 = ex55_f[ii, c_p], ex55_f.max(1)
    own_e70, max_e70 = ex70_f[ii, c_p], ex70_f.max(1)
    other_e55 = np.where(c_p[:, None] == np.arange(N_CLS), -10., ex55_f).max(1)
    other_e70 = np.where(c_p[:, None] == np.arange(N_CLS), -10., ex70_f).max(1)

    sz = box_final[:, 2:] - box_final[:, :2]
    ext = sz / wh
    ctr = (box_final[:, :2] + .5 * sz) / wh

    ov_f = iou(box_final[:, None], box_final)
    area_f = sz.prod(1)
    inter_f = ov_f / (1. + ov_f) * (area_f[:, None] + area_f)
    ins_f = inter_f / area_f[:, None]
    con_f = inter_f / area_f[None, :]
    same_f = c_p[:, None] == c_p
    eye_f = np.eye(len(pick), dtype=bool)
    hi_f = (sb_p[:, None] < sb_p) | ((sb_p[:, None] == sb_p) & (ii[:, None] > ii))
    q_proxy = sb_p * np.clip(0.5 + out_f2[:, 5], .2, 1.5) * np.clip(0.5 + own_e55, .2, 1.5)
    hi_q = (q_proxy[:, None] < q_proxy) | ((q_proxy[:, None] == q_proxy) & (ii[:, None] > ii))

    cues = [
        p1_p, p2k_p, p2e_p, s1[pick], s2[pick], sb_p, pre_sc[pick], q_proxy,
        out_r, out_c, out_f1, out_f2,
        out_f2[:, 4] - out_c[:, 4], out_f2[:, 5] - out_c[:, 5],
        out_f2[:, 4] * sb_p, out_f2[:, 5] * sb_p,
        own_p, max_p, own_p - max_p,
        own_e55, max_e55, own_e55 - max_e55, own_e55 - other_e55,
        own_e70, max_e70, own_e70 - max_e70, own_e70 - other_e70,
        own_e55 - own_e70, own_e55 * sb_p, own_e70 * sb_p, own_e55 * out_f2[:, 5],
        lm_off, np.abs(lm_off), np.linalg.norm(lm_off, axis=1),
        iou(r_p, box_final), iou(b1_p, box_final), iou(box_f1, box_f2), iou(box_f2, box_lm),
        ext, ext.prod(1), np.log(sz[:, 0] / sz[:, 1]), ctr,
        np.eye(N_CLS)[c_p],
        parent_split,
        (ov_f * (same_f & hi_f)).max(1),
        (ov_f * (same_f & hi_f) * sb_p).max(1),
        (ov_f * (same_f & hi_q)).max(1),
        (ov_f * (same_f & hi_q) * q_proxy).max(1),
        ((ov_f > .45) & same_f & hi_f).sum(1),
        ((ov_f > .65) & same_f & hi_f).sum(1),
        (ov_f * (same_f & ~eye_f) * sb_p).max(1),
        (ov_f * (~same_f & hi_f)).max(1),
        (ov_f * (~same_f & hi_f) * sb_p).max(1),
        (((ov_f > .60) & ~same_f) * sb_p).max(1),
        (ins_f * (same_f & hi_f) * sb_p).max(1),
        (con_f * (same_f & hi_f) * sb_p).max(1),
        (((con_f > .65) & (ins_f < .65) & same_f & ~eye_f) * sb_p).sum(1),
        (((con_f > .65) & (ins_f < .65) & same_f & ~eye_f) & (sb_p[None, :] > .15)).sum(1),
        (ov_f * (same_f & ~eye_f) * out_f2[:, 5]).max(1),
        (ov_f * (same_f & ~eye_f) * own_e55).max(1),
    ]
    x = np.column_stack(cues).astype(np.float32)
    assert np.isfinite(x).all()
    return dict(
        stem=path.stem, wh=wh, cls=c_p, b1=b1_p, box_f2=box_f2, box_final=box_final,
        sb=sb_p, x=x,
    )


def load_exp7c(paths, npz_path):
    d = load(npz_path)
    assert d["names"].tolist() == [p.stem for p in paths]
    cuts = np.cumsum(d["sizes"])[:-1]
    fields = [np.split(d[k], cuts) for k in ("cls", "rects", "b1", "p1", "p2_kr", "p2_et")]
    return [(p, *vals) for p, vals in zip(paths, zip(*fields), strict=True)]


def main():
    t0 = perf_counter()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 44
    train07, _, val = development_sets(DATA, None, None)
    truth_tr = {p.stem: list(objects(p)) for p in train07}
    truth_va = {p.stem: list(objects(p)) for p in val}

    lm2_vocab = load(Path("runs/exp/landmarks_v2/vocab.npz"))
    lm2_coef = load(Path("runs/exp/landmarks_v2/coefficients.npz"))
    lm2_held = dict(lm2_vocab, even=lm2_coef["held_even"], odd=lm2_coef["held_odd"])
    lm2_full = dict(lm2_vocab, even=lm2_coef["even"], odd=lm2_coef["odd"])

    sh_held = expand_model_fp32(load(Path("runs/exp/shape_v2/held.npz")))
    sh_full = expand_model_fp32(load(Path("runs/exp/shape_v2/full.npz")))

    tr_in = load_exp7c(train07, Path("runs/exp/exp7c/oof.npz"))
    va_in = load_exp7c(val, Path("runs/exp/exp7c/val.npz"))

    logging.info("Running Grand Stage-3 Cascade refinement (shape_v2 + landmarks_v2) with %d workers...", workers)
    tr_items = list(map_images(refine_one, tr_in, workers, sh_model=sh_held, lm2_model=lm2_held))
    logging.info("Refined train07 in %.1fs", perf_counter() - t0)
    va_items = list(map_images(refine_one, va_in, workers, sh_model=sh_full, lm2_model=lm2_full))
    logging.info("Refined val in %.1fs, feat dim=%d", perf_counter() - t0, tr_items[0]["x"].shape[1])

    eval_preds(truth_va, decode(va_items, [it["sb"] for it in va_items], [it["b1"] for it in va_items]),
               "VAL exp7c baseline (b1)")
    eval_preds(truth_va, decode(va_items, [it["sb"] for it in va_items], [it["box_final"] for it in va_items]),
               "VAL exp7c score + gentle box_final")

    tr_y, tr_v, tr_d = [], [], []
    for it in tr_items:
        y, v, d = iou_aligned_targets(it["box_final"], it["cls"], it["sb"], truth_tr[it["stem"]])
        tr_y.append(y)
        tr_v.append(v)
        tr_d.append(d)

    kf = KFold(5, shuffle=True, random_state=42)
    splits = list(kf.split(tr_items))
    oof_p3, oof_b3 = [None] * len(tr_items), [None] * len(tr_items)
    with threadpool_limits(limits=min(workers, 24), user_api="blas"):
        for tr_i, va_i in splits:
            X = np.concatenate([tr_items[j]["x"][tr_v[j]] for j in tr_i])
            Y = np.concatenate([tr_y[j][tr_v[j]] for j in tr_i])
            D = np.concatenate([tr_d[j][tr_v[j]] for j in tr_i])
            C = np.concatenate([tr_items[j]["cls"][tr_v[j]] for j in tr_i])
            m_sc = fit_nystrom(X, Y, Y[:, 1] >= .5, cls_arr=C, M=2560, alpha=40.0, seed=42)
            keep = Y[:, 2] > .25
            m_sh = fit_nystrom(X[keep], D[keep], Y[keep, 2] >= .5, cls_arr=C[keep], M=1792, alpha=40.0,
                               seed=77, sample_weight=Y[keep, 2])
            Xva = np.vstack([tr_items[j]["x"] for j in va_i])
            p = np.clip(pred_nystrom(Xva, m_sc) + .001, 1e-4, .99999)
            d = pred_nystrom(Xva, m_sh)
            off = 0
            for j in va_i:
                nr = len(tr_items[j]["cls"])
                oof_p3[j] = p[off:off + nr]
                mv = adjust(tr_items[j]["box_final"], d[off:off + nr], tr_items[j]["wh"])
                oof_b3[j] = np.rint(.45 * mv + .55 * tr_items[j]["box_final"]).astype(int)
                off += nr

        X_all = np.concatenate([tr_items[j]["x"][tr_v[j]] for j in range(len(tr_items))])
        Y_all = np.concatenate([tr_y[j][tr_v[j]] for j in range(len(tr_items))])
        D_all = np.concatenate([tr_d[j][tr_v[j]] for j in range(len(tr_items))])
        C_all = np.concatenate([tr_items[j]["cls"][tr_v[j]] for j in range(len(tr_items))])
        m_sc_full = fit_nystrom(X_all, Y_all, Y_all[:, 1] >= .5, cls_arr=C_all, M=2560, alpha=40.0, seed=42)
        keep = Y_all[:, 2] > .25
        m_sh_full = fit_nystrom(X_all[keep], D_all[keep], Y_all[keep, 2] >= .5, cls_arr=C_all[keep], M=1792, alpha=40.0,
                                seed=77, sample_weight=Y_all[keep, 2])
        Xva = np.vstack([it["x"] for it in va_items])
        p_va = np.clip(pred_nystrom(Xva, m_sc_full) + .001, 1e-4, .99999)
        d_va = pred_nystrom(Xva, m_sh_full)

    va_p3, va_b3 = [], []
    off = 0
    for it in va_items:
        nr = len(it["cls"])
        va_p3.append(p_va[off:off + nr])
        mv = adjust(it["box_final"], d_va[off:off + nr], it["wh"])
        va_b3.append(np.rint(.45 * mv + .55 * it["box_final"]).astype(int))
        off += nr

    def c3(p):
        return (p[:, 0] ** .40) * (p[:, 1] ** .60)

    eval_preds(truth_tr, decode(tr_items, [it["sb"] for it in tr_items], [it["b1"] for it in tr_items]), "OOF exp7c baseline")
    eval_preds(truth_tr, decode(tr_items, [0.70 * c3(p) + 0.30 * it["sb"] for p, it in zip(oof_p3, tr_items)], oof_b3), "OOF GRAND Cascade S3 Blend (b3)")

    rep_va = eval_preds(truth_va, decode(va_items, [0.70 * c3(p) + 0.30 * it["sb"] for p, it in zip(va_p3, va_items)], va_b3),
                        "VAL GRAND Cascade S3 Blend (b3, top20)")
    eval_preds(truth_va, decode(va_items, [0.70 * c3(p) + 0.30 * it["sb"] for p, it in zip(va_p3, va_items)], va_b3, top_n=40),
               "VAL GRAND Cascade S3 Blend (b3, top40)")
    logging.info("GRAND S3 Per-class AP (top20): %s", {k: round(v["ap"] * 100, 1) for k, v in rep_va["classes"].items()})
    out = Path("runs/exp/exp7d")
    out.mkdir(parents=True, exist_ok=True)
    preds_out = decode(va_items, [0.70 * c3(p) + 0.30 * it["sb"] for p, it in zip(va_p3, va_items)], va_b3)
    (out / "predictions.json").write_text(json.dumps(preds_out))
    (out / "metrics.json").write_text(json.dumps(rep_va))
    logging.info("Total elapsed %.1fs", perf_counter() - t0)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        main()
