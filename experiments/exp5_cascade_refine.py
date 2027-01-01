"""Experiment 5: Class-Specific Cascade Localization (`shape_v2` coarse+fine degree-4 kernels
+ post-refinement `landmarks` re-verification + Crowd Split hypotheses) on top of exp1b!
Strictly leak-free (held models on train07, full models on val; 5-fold OOF CV on train07 + full VAL)."""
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
from evaluate import evaluate
from fisher import read_image
from localization import adjust, center_size
from workers import map_images
import alignment
import shape
import landmarks
import separation
from exp1_fusion import eval_preds, N_CLS
from exp1b_kernel_relational import fit_nystrom, pred_nystrom, iou_aligned_targets

DATA = "data/VOCdevkit"


def expand_model_fp32(model):
    """Expand fp16 prototypes once per worker process for fast BLAS."""
    out = {}
    for k, v in model.items():
        if k.endswith(("_u", "_v")):
            out[k] = v.astype(np.float32, copy=False)
        else:
            out[k] = v
    return out


def shape_v2_predict(even, odd, labels, model, tag="c"):
    """Predict [dx, dy, dw, dh, iou, hit50] using border linear + class-specific degree-4 kernel."""
    dx = np.einsum("ij,ij->i", odd, model["border_odd"][labels])
    other = np.einsum("ij,ijk->ik", even, model["border_even"][labels]) + model["border_bias"][labels]
    for label in np.unique(labels):
        prefix = f"k{tag}_{label}_"
        if prefix + "center" not in model:
            continue
        ids = np.flatnonzero(labels == label)
        a, b = shape.kernel(even[ids], odd[ids], model[prefix + "center"], model[prefix + "u"], model[prefix + "v"])
        w = model[prefix + "even"]
        other[ids] += a @ w[:-1] + w[-1]
        dx[ids] += b @ model[prefix + "odd"][:, 0]
    return np.column_stack((dx, other))  # (N, 6): dx, dy, dw, dh, iou, hit50


def refine_and_verify_one(item, sh_model, lm_model, top_k=28, n_split=6):
    path, cls, rects, b1, b2, p1, p2_kr, p2_et = item
    image = read_image(path)
    wh = np.array(image.shape[1::-1])
    tables = {}

    def comb(p, a):
        return (p[:, 0] ** a) * (p[:, 1] ** (1. - a))

    s1 = comb(p1, .35)
    s2 = comb(0.65 * p2_kr + 0.35 * p2_et, .38)
    s_blend = s2  # pure S2-KR+ET hit 50.370% on b1!

    # Mild pre-suppression to choose top_k diverse hypotheses covering all objects in image
    ids_all = np.arange(len(s_blend))
    higher = (s_blend[:, None] < s_blend) | ((s_blend[:, None] == s_blend) & (ids_all[:, None] > ids_all))
    ov0 = iou(b1[:, None], b1) * higher
    same0 = cls[:, None] == cls
    pre_sc = s_blend * np.exp(-6.0 * np.maximum(0., (ov0 * same0).max(1) - .32) ** 2)
    pick = np.argsort(-pre_sc, kind="stable")[:top_k]

    c_p = cls[pick]
    r_p = rects[pick]
    b1_p = b1[pick]
    b2_p = b1[pick]  # use b1 (50.370%) as the base refined box!
    p1_p, p2k_p, p2e_p = p1[pick], p2_kr[pick], p2_et[pick]
    sb_p = s_blend[pick]

    # Step 1: Class-specific coarse shape_v2 on BOTH raw rects and b2!
    e0, o0 = alignment.describe(image, r_p, tables)
    out_r = shape_v2_predict(e0, o0, c_p, sh_model, "c")
    box_rc = alignment.step_boxes(image, r_p, out_r[:, :4], 0.90)

    e1, o1 = alignment.describe(image, b2_p, tables)
    out_c = shape_v2_predict(e1, o1, c_p, sh_model, "c")
    box_c = alignment.step_boxes(image, b2_p, out_c[:, :4], 0.72)

    # Blend coarse refined box & run Step 2 fine shape_v2!
    box_mid = np.rint(.55 * box_c + .25 * box_rc + .20 * b2_p).astype(int)
    e2, o2 = alignment.describe(image, box_mid, tables)
    out_f = shape_v2_predict(e2, o2, c_p, sh_model, "f")
    box_f = alignment.step_boxes(image, box_mid, out_f[:, :4], 0.65)

    # Step 3: Evaluate fine kernel quality AT box_f (final post-refinement quality!)
    e3, o3 = alignment.describe(image, box_f, tables)
    out_f2 = shape_v2_predict(e3, o3, c_p, sh_model, "f")

    # Step 4: Crowd Split candidates from top n_split detections (left/right & top/bottom)
    n_sp = min(n_split, len(pick))
    children = separation.divide(box_f[:n_sp], wh)  # (n_sp, 4, 4)
    ch_boxes = children.reshape(-1, 4)
    ch_cls = np.repeat(c_p[:n_sp], 4)
    ec, oc = alignment.describe(image, ch_boxes, tables)
    out_ch1 = shape_v2_predict(ec, oc, ch_cls, sh_model, "c")
    ch_ref1 = alignment.step_boxes(image, ch_boxes, out_ch1[:, :4], 0.90)
    ec2, oc2 = alignment.describe(image, ch_ref1, tables)
    out_ch2 = shape_v2_predict(ec2, oc2, ch_cls, sh_model, "f")
    ch_ref2 = alignment.step_boxes(image, ch_ref1, out_ch2[:, :4], 0.65)

    # Step 5: Re-score ALL refined boxes + split children with 20x20 landmarks.scores in ONE deduplicated batch!
    all_eval_boxes = np.vstack((box_f, ch_ref2))
    uniq_b, inv_b = np.unique(all_eval_boxes, axis=0, return_inverse=True)
    lm_uniq = landmarks.scores(image, uniq_b, lm_model)  # (U, 6, 20)
    lm_all = lm_uniq[inv_b]
    lm_f = lm_all[:len(pick)]       # (K, 6, 20)
    lm_ch = lm_all[len(pick):]      # (4*n_sp, 6, 20)

    # Landmark offset at box_f -> box_lm
    ii = np.arange(len(pick))
    lm_own = lm_f[ii, :, c_p]       # (K, 6): post, exact, dy, dw, dh, dx
    lm_off = lm_own[:, [5, 2, 3, 4]] / np.maximum(.25, lm_own[:, :1])
    box_lm = adjust(box_f, 0.55 * lm_off, wh)
    box_final = np.rint(.55 * box_f + .25 * box_lm + .20 * b2_p).astype(int)

    # Check if split children are strong & non-overlapping (keep only valid pairs to keep candidate pool clean!)
    ch_ii = np.arange(len(ch_cls))
    ch_lm_own = lm_ch[ch_ii, :, ch_cls]  # (4*n_sp, 6)
    ch_lm_p = ch_lm_own[:, 0].reshape(n_sp, 4)
    ch_lm_e = ch_lm_own[:, 1].reshape(n_sp, 4)
    ch_sh_q = out_ch2[:, 4].reshape(n_sp, 4)
    ch_sh_h = out_ch2[:, 5].reshape(n_sp, 4)
    ch_b = ch_ref2.reshape(n_sp, 4, 4)

    # Build split cues for each parent (is this parent actually a merged pair of two objects?!)
    parent_split_cues = np.zeros((len(pick), 16), np.float32)
    for pi in range(n_sp):
        for axis, (a_i, b_i) in enumerate(((0, 1), (2, 3))):
            ov_ab = float(iou(ch_b[pi, a_i], ch_b[pi, b_i]))
            un = np.r_[np.minimum(ch_b[pi, a_i, :2], ch_b[pi, b_i, :2]),
                       np.maximum(ch_b[pi, a_i, 2:], ch_b[pi, b_i, 2:])]
            ov_un = float(iou(un, box_f[pi]))
            min_e = min(ch_lm_e[pi, a_i], ch_lm_e[pi, b_i])
            sum_e = ch_lm_e[pi, a_i] + ch_lm_e[pi, b_i]
            min_sh = min(ch_sh_q[pi, a_i], ch_sh_q[pi, b_i])
            min_h = min(ch_sh_h[pi, a_i], ch_sh_h[pi, b_i])
            parent_split_cues[pi, 8 * axis:8 * axis + 8] = [
                ov_ab, ov_un, min_e, sum_e, min_sh, min_h,
                min_e - lm_own[pi, 1], min_sh - out_f2[pi, 4],
            ]

    # Build rich Stage-3 Cascade features for the top_k refined hypotheses!
    post_f, exact_f = lm_f[:, 0], lm_f[:, 1]
    own_p, max_p = post_f[ii, c_p], post_f.max(1)
    own_e, max_e = exact_f[ii, c_p], exact_f.max(1)
    other_p = np.where(c_p[:, None] == np.arange(N_CLS), -10., post_f).max(1)
    other_e = np.where(c_p[:, None] == np.arange(N_CLS), -10., exact_f).max(1)

    sz = box_final[:, 2:] - box_final[:, :2]
    ext = sz / wh
    ctr = (box_final[:, :2] + .5 * sz) / wh

    # Post-refinement cross-box competition on box_final!
    ov_f = iou(box_final[:, None], box_final)
    area_f = sz.prod(1)
    inter_f = ov_f / (1. + ov_f) * (area_f[:, None] + area_f)
    ins_f = inter_f / area_f[:, None]
    con_f = inter_f / area_f[None, :]
    same_f = c_p[:, None] == c_p
    eye_f = np.eye(len(pick), dtype=bool)
    hi_f = (sb_p[:, None] < sb_p) | ((sb_p[:, None] == sb_p) & (ii[:, None] > ii))

    # Updated quality-weighted score proxy
    q_proxy = sb_p * np.clip(0.5 + out_f2[:, 5], .2, 1.5) * np.clip(0.5 + own_e, .2, 1.5)
    hi_q = (q_proxy[:, None] < q_proxy) | ((q_proxy[:, None] == q_proxy) & (ii[:, None] > ii))

    cues = [
        p1_p, p2k_p, p2e_p, s1[pick], s2[pick], sb_p, pre_sc[pick], q_proxy,
        out_r, out_c, out_f, out_f2,
        out_f2[:, 4] - out_c[:, 4], out_f2[:, 5] - out_c[:, 5],
        out_f2[:, 4] * sb_p, out_f2[:, 5] * sb_p,
        own_p, max_p, own_p - max_p, own_p - other_p,
        own_e, max_e, own_e - max_e, own_e - other_e,
        own_e * sb_p, own_p * sb_p, own_e * out_f2[:, 5],
        lm_off, np.abs(lm_off), np.linalg.norm(lm_off, axis=1),
        iou(r_p, box_final), iou(b2_p, box_final), iou(box_c, box_f), iou(box_f, box_lm),
        ext, ext.prod(1), np.log(sz[:, 0] / sz[:, 1]), ctr,
        np.eye(N_CLS)[c_p],
        parent_split_cues,
        # Post-refinement competition features:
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
        (ov_f * (same_f & ~eye_f) * own_e).max(1),
    ]
    x = np.column_stack(cues).astype(np.float32)
    assert np.isfinite(x).all()

    return dict(
        stem=path.stem, wh=wh, cls=c_p,
        b2=b2_p, box_c=box_c, box_f=box_f, box_lm=box_lm, box_final=box_final,
        sb=sb_p, x=x,
        ch_boxes=ch_b, ch_cls=c_p[:n_sp], ch_lm_e=ch_lm_e, ch_lm_p=ch_lm_p,
        ch_sh_q=ch_sh_q, ch_sh_h=ch_sh_h, parent_sb=sb_p[:n_sp],
    )


def load_exp1b_items(paths, npz_path):
    d = load(npz_path)
    assert d["names"].tolist() == [p.stem for p in paths]
    cuts = np.cumsum(d["sizes"])[:-1]
    fields = [np.split(d[k], cuts) for k in ("cls", "rects", "b1", "b2", "p1", "p2_kr", "p2_et")]
    return [(p, *vals) for p, vals in zip(paths, zip(*fields), strict=True)]


def decode(items, scores_list, boxes_list, sup_k=7.5, sup_t=0.27, rival_k=0.24, top_n=20):
    out = {}
    for it, sc, bb in zip(items, scores_list, boxes_list, strict=True):
        c = it["cls"]
        ids = np.arange(len(sc))
        higher = (sc[:, None] < sc) | ((sc[:, None] == sc) & (ids[:, None] > ids))
        ov = iou(bb[:, None], bb) * higher
        same = c[:, None] == c
        peak = (ov * same).max(1)
        rival = (ov * ~same).max(1)
        val = sc * np.exp(-sup_k * np.maximum(0., peak - sup_t) ** 2 - rival_k * rival ** 2)
        order = np.argsort(-val, kind="stable")[:top_n]
        out[it["stem"]] = [
            {"class": CLASSES[c[j]], "box": bb[j].tolist(), "score": float(val[j])}
            for j in order
        ]
    return out


def main():
    t0 = perf_counter()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    train07, _, val = development_sets(DATA, None, None)
    truth_tr = {p.stem: list(objects(p)) for p in train07}
    truth_va = {p.stem: list(objects(p)) for p in val}

    lm_vocab = load(Path("runs/landmark-grid/vocab.npz"))
    lm_coef = load(Path("runs/landmark-grid/coefficients.npz"))
    lm_held = dict(lm_vocab, even=lm_coef["held_even"], odd=lm_coef["held_odd"])
    lm_full = dict(lm_vocab, even=lm_coef["even"], odd=lm_coef["odd"])

    sh_held = expand_model_fp32(load(Path("runs/exp/shape_v2/held.npz")))
    sh_full = expand_model_fp32(load(Path("runs/exp/shape_v2/full.npz")))

    tr_in = load_exp1b_items(train07, Path("runs/exp/exp1b/oof.npz"))
    va_in = load_exp1b_items(val, Path("runs/exp/exp1b/val.npz"))

    logging.info("Running class-specific cascade refinement + landmarks re-verification on train07 & val...")
    tr_items = list(map_images(refine_and_verify_one, tr_in, workers, sh_model=sh_held, lm_model=lm_held))
    logging.info("Refined train07 (2501) in %.1fs", perf_counter() - t0)
    va_items = list(map_images(refine_and_verify_one, va_in, workers, sh_model=sh_full, lm_model=lm_full))
    logging.info("Refined val (2510) in %.1fs, feat dim=%d", perf_counter() - t0, tr_items[0]["x"].shape[1])

    # 1. Pure localization diagnostic BEFORE any Stage-3 rescoring (same exp1b score `sb`, different boxes!)
    for label, bkey in [
        ("VAL exp1b score + b2 (before shape_v2)", "b2"),
        ("VAL exp1b score + box_c (coarse shape_v2)", "box_c"),
        ("VAL exp1b score + box_f (coarse+fine shape_v2)", "box_f"),
        ("VAL exp1b score + box_final (shape_v2+lm)", "box_final"),
    ]:
        eval_preds(truth_va, decode(va_items, [it["sb"] for it in va_items], [it[bkey] for it in va_items]), label)

    # Check recall & mean TP IoU jump from box refinement alone!
    for bkey in ("b2", "box_f", "box_final"):
        tot = hit50 = hit70 = 0
        for it in va_items:
            for cname, gbox, diff in truth_va[it["stem"]]:
                if diff:
                    continue
                tot += 1
                ov = iou(it[bkey], gbox) * (it["cls"] == CLASSES.index(cname))
                hit50 += int(ov.max() >= .5)
                hit70 += int(ov.max() >= .7)
        logging.info("Recall in top-28 (%s): IoU>=0.50: %.2f%%  IoU>=0.70: %.2f%%", bkey, 100 * hit50 / tot, 100 * hit70 / tot)

    # 2. Stage-3 Cascade Rescoring + Final Residual Box Regression (Nystrom Kernel Ridge, 5-fold OOF + VAL)
    tr_y, tr_v, tr_d = [], [], []
    for it in tr_items:
        y, v, d = iou_aligned_targets(it["box_final"], it["cls"], it["sb"], truth_tr[it["stem"]])
        tr_y.append(y)
        tr_v.append(v)
        tr_d.append(d)

    kf = KFold(5, shuffle=True, random_state=42)
    splits = list(kf.split(tr_items))
    oof_p3 = [None] * len(tr_items)
    oof_b3 = [None] * len(tr_items)
    with threadpool_limits(limits=min(workers, 12), user_api="blas"):
        for tr_i, va_i in splits:
            X = np.concatenate([tr_items[j]["x"][tr_v[j]] for j in tr_i])
            Y = np.concatenate([tr_y[j][tr_v[j]] for j in tr_i])
            D = np.concatenate([tr_d[j][tr_v[j]] for j in tr_i])
            C = np.concatenate([tr_items[j]["cls"][tr_v[j]] for j in tr_i])
            m_sc = fit_nystrom(X, Y, Y[:, 1] >= .5, cls_arr=C, M=2048, alpha=35.0, seed=42)
            keep = Y[:, 2] > .25
            m_sh = fit_nystrom(X[keep], D[keep], Y[keep, 2] >= .5, cls_arr=C[keep], M=1536, alpha=40.0,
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
        m_sc_full = fit_nystrom(X_all, Y_all, Y_all[:, 1] >= .5, cls_arr=C_all, M=2048, alpha=35.0, seed=42)
        keep = Y_all[:, 2] > .25
        m_sh_full = fit_nystrom(X_all[keep], D_all[keep], Y_all[keep, 2] >= .5, cls_arr=C_all[keep], M=1536, alpha=40.0,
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

    eval_preds(truth_tr, decode(tr_items, [it["sb"] for it in tr_items], [it["b2"] for it in tr_items]), "OOF Baseline exp1b (b2)")
    eval_preds(truth_tr, decode(tr_items, [c3(p) for p in oof_p3], [it["box_final"] for it in tr_items]), "OOF Cascade S3 (box_final)")
    eval_preds(truth_tr, decode(tr_items, [0.70 * c3(p) + 0.30 * it["sb"] for p, it in zip(oof_p3, tr_items)], oof_b3), "OOF Cascade S3 Blend (b3)")

    eval_preds(truth_va, decode(va_items, [c3(p) for p in va_p3], [it["box_final"] for it in va_items]), "VAL Cascade S3 (box_final)")
    rep_va = eval_preds(truth_va, decode(va_items, [0.70 * c3(p) + 0.30 * it["sb"] for p, it in zip(va_p3, va_items)], va_b3), "VAL Cascade S3 Blend (b3)")
    logging.info("Per-class AP (Cascade S3 Blend b3): %s", {k: round(v["ap"] * 100, 1) for k, v in rep_va["classes"].items()})
    logging.info("Total elapsed %.1fs", perf_counter() - t0)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        main()
