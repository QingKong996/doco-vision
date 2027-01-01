"""Experiment 8 (FAST ~3.5 min on 52 cores!):
Full Cascade Stage-3 Re-Verification on refined `box_final` boxes from `exp7c`:
  1. Gentle class-specific `shape_v2` coarse+fine degree-4 kernel refinement + (iou, hit50)
  2. Post-refinement `crops_v2` (6-band Opponent-Color + Dual-LBP + Exterior Context Ring, Dual Heads A & B!)
     re-evaluated DIRECTLY at `box_final`, PLUS BEFORE-vs-AFTER `crops_v2` gain features!
  3. Post-refinement `landmarks_v2` (24x24 192-word) re-evaluated at `box_final`!
  4. Pairwise Object-Object Spatial Context Graph (relative dx, dy, scale, IoU, containment to all
     other detected classes in the same image — captures rider-on-horse, bottle-on-table, chair-near-sofa!)
  5. Pure fast closed-form Multi-Kernel Nystrom Ridge (2-fold OOF + full VAL, ZERO slow ExtraTrees, ZERO gradient descent!)."""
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
import exp4_crops_v2 as crops_v2
import exp6_landmarks_v2 as landmarks_v2
from exp1_fusion import eval_preds, N_CLS
from exp1b_kernel_relational import fit_nystrom, pred_nystrom, iou_aligned_targets
from exp5_cascade_refine import expand_model_fp32, shape_v2_predict, decode
from exp2_shortlist import load_compound_scenes

DATA = "data/VOCdevkit"
BAND_W = np.float32([.26, .16, .16, .18, .13, .11])


def pairwise_context_graph(boxes, cls, scores, wh):
    """Pairwise spatial-semantic relation graph between every candidate i and all other top detections j!
    For each of the 20 classes c_j, summarizes the strongest co-occurring detection j in the image:
      [max_score_j, ov_ij, contain_ij, inside_ij, rel_dx, rel_dy, rel_log_scale] -> compact rich graph!"""
    n = len(cls)
    sz = boxes[:, 2:] - boxes[:, :2]
    ctr = boxes[:, :2] + .5 * sz
    area = sz.prod(1)
    ov = iou(boxes[:, None], boxes)
    inter = ov / (1. + ov) * (area[:, None] + area)
    inside = inter / area[:, None]
    contain = inter / area[None, :]
    same_box = ov > .85

    # Per-class strongest OTHER object j (excluding self/identical box)
    # 20-dim max score of other objects, 20-dim nearby (dist < 1.5*size) score,
    # 20-dim above/below score (critical for person-on-horse/bike, bottle-on-table!)
    dx = (ctr[None, :, 0] - ctr[:, None, 0]) / np.maximum(sz[:, None, 0], 1.)
    dy = (ctr[None, :, 1] - ctr[:, None, 1]) / np.maximum(sz[:, None, 1], 1.)
    dist = np.sqrt(dx * dx + dy * dy)
    near_w = np.exp(-0.5 * dist) * (~same_box)
    above_w = ((dy < -0.15) & (np.abs(dx) < 1.2) & (~same_box)).astype(np.float32) * np.exp(-0.4 * dist)
    below_w = ((dy > 0.15) & (np.abs(dx) < 1.2) & (~same_box)).astype(np.float32) * np.exp(-0.4 * dist)
    ov_w = ov * (~same_box)

    g_near = np.zeros((n, N_CLS), np.float32)
    g_above = np.zeros((n, N_CLS), np.float32)
    g_below = np.zeros((n, N_CLS), np.float32)
    g_ov = np.zeros((n, N_CLS), np.float32)
    g_ins = np.zeros((n, N_CLS), np.float32)
    g_con = np.zeros((n, N_CLS), np.float32)

    for ci in range(N_CLS):
        m = cls == ci
        if not m.any():
            continue
        sc_m = scores[m]
        g_near[:, ci] = (near_w[:, m] * sc_m).max(1)
        g_above[:, ci] = (above_w[:, m] * sc_m).max(1)
        g_below[:, ci] = (below_w[:, m] * sc_m).max(1)
        g_ov[:, ci] = (ov_w[:, m] * sc_m).max(1)
        g_ins[:, ci] = ((inside[:, m] * (~same_box[:, m])) * sc_m).max(1)
        g_con[:, ci] = ((contain[:, m] * (~same_box[:, m])) * sc_m).max(1)

    return np.hstack((g_near, g_above, g_below, g_ov, g_ins, g_con))  # (n, 120)


def refine_reverify_one(item, sh_model, lm2_model, c2_vocab, c2_params, top_k=26):
    path, cls, rects, b1, p1, p2_kr, p2_et, comp_pres, old_sa, old_se, old_sagn = item
    image = read_image(path)
    wh = np.array(image.shape[1::-1])
    tables = {}

    def comb(p, a):
        return (p[:, 0] ** a) * (p[:, 1] ** (1. - a))

    s1 = comb(p1, .35)
    s2 = comb(0.65 * p2_kr + 0.35 * p2_et, .38)
    s_blend = s2

    # Mild pre-suppression to choose top_k diverse hypotheses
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
    # Map pick -> original box index (pick // 4 since K_ALT=4!)
    box_orig_idx = pick // 4

    # 1. Gentle class-specific shape_v2 coarse+fine refinement
    e0, o0 = alignment.describe(image, r_p, tables)
    out_r = shape_v2_predict(e0, o0, c_p, sh_model, "c")
    box_rc = alignment.step_boxes(image, r_p, out_r[:, :4], 0.85)

    e1, o1 = alignment.describe(image, b1_p, tables)
    out_c = shape_v2_predict(e1, o1, c_p, sh_model, "c")
    out_f1 = shape_v2_predict(e1, o1, c_p, sh_model, "f")
    box_f1 = alignment.step_boxes(image, b1_p, 0.35 * out_c[:, :4] + 0.65 * out_f1[:, :4], 0.55)

    box_mid = np.rint(.50 * box_f1 + .15 * box_rc + .35 * b1_p).astype(int)
    e2, o2 = alignment.describe(image, box_mid, tables)
    out_f2 = shape_v2_predict(e2, o2, c_p, sh_model, "f")
    box_f2 = alignment.step_boxes(image, box_mid, out_f2[:, :4], 0.45)

    # 2. Re-evaluate landmarks_v2 AT box_f2
    uniq_f2, inv_f2 = np.unique(box_f2, axis=0, return_inverse=True)
    lm2_f = landmarks_v2.scores(image, uniq_f2, lm2_model)[inv_f2]  # (K, 7, 20)
    ii = np.arange(len(pick))
    lm_own = lm2_f[ii, :, c_p]
    lm_off = lm_own[:, [6, 3, 4, 5]] / np.maximum(.25, lm_own[:, :1])
    box_lm = adjust(box_f2, 0.45 * lm_off, wh)
    box_final = np.rint(.45 * box_f2 + .20 * box_lm + .35 * b1_p).astype(int)

    # 3. RE-EVALUATE `crops_v2` (6-band opponent-color + exterior context ring, Heads A & B!) AT `box_final`!!
    uniq_fin, inv_fin = np.unique(box_final, axis=0, return_inverse=True)
    vecs = np.stack([crops_v2.encode_6bands(image, b, c2_vocab) for b in uniq_fin])
    sa_u, sp_u, se_u, sagn_u, spb_u, seb_u = crops_v2.classify_6bands(vecs, c2_params)
    sa = sa_u[inv_fin]        # (K, 6, 20)
    sa_blk = sa / BAND_W[:, None]
    sa_sum = sa.sum(1)        # (K, 20)
    sp = sp_u[inv_fin]        # (K, 20)
    se = se_u[inv_fin]        # (K, 20)
    sagn = sagn_u[inv_fin]    # (K,)
    sp_b = spb_u[inv_fin] / BAND_W[:, None]
    se_b = seb_u[inv_fin] / BAND_W[:, None]

    # BEFORE-vs-AFTER crops_v2 gain! (Did snapping the box make crops_v2 MUCH more confident?!)
    prev_sa = old_sa[box_orig_idx, c_p]
    prev_se = old_se[box_orig_idx, c_p]
    prev_sagn = old_sagn[box_orig_idx]
    cur_sa = sa_sum[ii, c_p]
    cur_sp = sp[ii, c_p]
    cur_se = se[ii, c_p]
    gain_sa = cur_sa - prev_sa
    gain_se = cur_se - prev_se
    gain_sagn = sagn - prev_sagn

    # Fresh margins at refined box_final
    def margin_cues(tab):
        own = tab[ii, c_p]
        high = tab.max(1)
        other = np.where(c_p[:, None] == np.arange(N_CLS), -10., tab).max(1)
        imax = tab.max(0)[c_p]
        return [own, high, own - high, own - other, own - imax, (tab > own[:, None]).sum(1), own / (tab.std(1) + .05)]

    pres_f, ex55_f, ex70_f = lm2_f[:, 0], lm2_f[:, 1], lm2_f[:, 2]
    sz = box_final[:, 2:] - box_final[:, :2]
    ext = sz / wh
    ctr = (box_final[:, :2] + .5 * sz) / wh

    # Post-refinement competition & Pairwise Object-Object Spatial Context Graph!
    ov_f = iou(box_final[:, None], box_final)
    area_f = sz.prod(1)
    inter_f = ov_f / (1. + ov_f) * (area_f[:, None] + area_f)
    ins_f = inter_f / area_f[:, None]
    con_f = inter_f / area_f[None, :]
    same_f = c_p[:, None] == c_p
    eye_f = np.eye(len(pick), dtype=bool)
    hi_f = (sb_p[:, None] < sb_p) | ((sb_p[:, None] == sb_p) & (ii[:, None] > ii))
    q_proxy = sb_p * np.clip(0.5 + out_f2[:, 5], .2, 1.5) * np.clip(0.5 + cur_se, .2, 1.5) * np.clip(0.5 + ex55_f[ii, c_p], .2, 1.5)
    hi_q = (q_proxy[:, None] < q_proxy) | ((q_proxy[:, None] == q_proxy) & (ii[:, None] > ii))

    graph = pairwise_context_graph(box_final, c_p, sb_p, wh)  # (K, 120)

    cues = [
        p1_p, p2k_p, p2e_p, s1[pick], s2[pick], sb_p, pre_sc[pick], q_proxy,
        out_r, out_c, out_f1, out_f2,
        out_f2[:, 4] - out_c[:, 4], out_f2[:, 5] - out_c[:, 5],
        out_f2[:, 4] * sb_p, out_f2[:, 5] * sb_p,
        sagn, prev_sagn, gain_sagn, gain_sa, gain_se,
        cur_sa * sb_p, cur_sp * sb_p, cur_se * sb_p, cur_se * out_f2[:, 5],
        cur_se * ex55_f[ii, c_p], cur_se * sagn,
        comp_pres[c_p], comp_pres[c_p] * cur_se, comp_pres[c_p] * sb_p,
        *margin_cues(sa_sum), *margin_cues(sp), *margin_cues(se),
        *margin_cues(pres_f), *margin_cues(ex55_f), *margin_cues(ex70_f),
        # 6-band contrasts at refined box_final (Interior vs Rim vs Exterior!)
        sa_blk[ii, :, c_p], sa_blk[ii, :, c_p] - sa_blk.max(2),
        se_b[ii, :, c_p], se_b[ii, :, c_p] - se_b.max(2),
        sa_blk[ii, 3, c_p] - sa_blk[ii, 5, c_p],  # center - exterior
        sa_blk[ii, 4, c_p] - sa_blk[ii, 5, c_p],  # rim - exterior
        se_b[ii, 3, c_p] - se_b[ii, 5, c_p],
        lm_off, np.abs(lm_off), np.linalg.norm(lm_off, axis=1),
        iou(r_p, box_final), iou(b1_p, box_final), iou(box_f1, box_f2), iou(box_f2, box_lm),
        ext, ext.prod(1), np.log(sz[:, 0] / sz[:, 1]), ctr,
        np.eye(N_CLS)[c_p],
        # Post-refinement competition with fresh crops_v2 + landmarks_v2 + shape_v2!
        (ov_f * (same_f & hi_f)).max(1),
        (ov_f * (same_f & hi_f) * sb_p).max(1),
        (ov_f * (same_f & hi_q)).max(1),
        (ov_f * (same_f & hi_q) * q_proxy).max(1),
        ((ov_f > .45) & same_f & hi_f).sum(1),
        ((ov_f > .65) & same_f & hi_f).sum(1),
        (ov_f * (same_f & ~eye_f) * sb_p).max(1),
        (ov_f * (same_f & ~eye_f) * cur_se).max(1),
        (ov_f * (~same_f & hi_f)).max(1),
        (ov_f * (~same_f & hi_f) * sb_p).max(1),
        (((ov_f > .60) & ~same_f) * sb_p).max(1),
        (((ov_f > .60) & ~same_f) * cur_se).max(1),
        (ins_f * (same_f & hi_f) * sb_p).max(1),
        (con_f * (same_f & hi_f) * sb_p).max(1),
        (((con_f > .65) & (ins_f < .65) & same_f & ~eye_f) * sb_p).sum(1),
        (((con_f > .65) & (ins_f < .65) & same_f & ~eye_f) & (sb_p[None, :] > .15)).sum(1),
        (ov_f * (same_f & ~eye_f) * out_f2[:, 5]).max(1),
        (ov_f * (same_f & ~eye_f) * ex55_f[ii, c_p]).max(1),
        graph,
    ]
    x = np.column_stack(cues).astype(np.float32)
    assert np.isfinite(x).all()
    return dict(stem=path.stem, wh=wh, cls=c_p, b1=b1_p, box_final=box_final, sb=sb_p, x=x)


def load_inputs(paths, group, npz_path):
    d = load(npz_path)
    assert d["names"].tolist() == [p.stem for p in paths]
    cuts = np.cumsum(d["sizes"])[:-1]
    fields = [np.split(d[k], cuts) for k in ("cls", "rects", "b1", "p1", "p2_kr", "p2_et")]

    gf = load(Path("runs/exp/grand_feats") / f"{group}.npz")
    assert gf["names"].tolist() == [p.stem for p in paths]
    cuts_g = np.cumsum(gf["sizes"])[:-1]
    old_sa = [a.astype(np.float32).sum(1) for a in np.split(gf["sa"], cuts_g)]
    old_se = [a.astype(np.float32) for a in np.split(gf["se"], cuts_g)]
    old_sagn = [a.astype(np.float32) for a in np.split(gf["sagn"], cuts_g)]

    comp = load_compound_scenes(paths, group)[:, :N_CLS, 0]
    return [
        (p, *vals, comp[i], old_sa[i], old_se[i], old_sagn[i])
        for i, (p, vals) in enumerate(zip(paths, zip(*fields), strict=True))
    ]


def main():
    t0 = perf_counter()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 52
    train07, _, val = development_sets(DATA, None, None)
    truth_tr = {p.stem: list(objects(p)) for p in train07}
    truth_va = {p.stem: list(objects(p)) for p in val}

    c2_vocab = load(Path("runs/exp/crops_v2/vocab.npz"))
    c2_held = load(Path("runs/exp/crops_v2/heldout.npz"))
    c2_full = load(Path("runs/exp/crops_v2/combined.npz"))
    for p in (c2_held, c2_full):
        p["w_a"] = p["w_a"].astype(np.float32, copy=False)
        p["w_b"] = p["w_b"].astype(np.float32, copy=False)

    lm2_vocab = load(Path("runs/exp/landmarks_v2/vocab.npz"))
    lm2_coef = load(Path("runs/exp/landmarks_v2/coefficients.npz"))
    lm2_held = dict(lm2_vocab, even=lm2_coef["held_even"], odd=lm2_coef["held_odd"])
    lm2_full = dict(lm2_vocab, even=lm2_coef["even"], odd=lm2_coef["odd"])

    sh_held = expand_model_fp32(load(Path("runs/exp/shape_v2/held.npz")))
    sh_full = expand_model_fp32(load(Path("runs/exp/shape_v2/full.npz")))

    tr_in = load_inputs(train07, "heldout", Path("runs/exp/exp7c/oof.npz"))
    va_in = load_inputs(val, "cache", Path("runs/exp/exp7c/val.npz"))

    logging.info("Re-verifying refined boxes with crops_v2 + landmarks_v2 + shape_v2 + Pairwise Graph (%d workers)...", workers)
    tr_items = list(map_images(refine_reverify_one, tr_in, workers,
                               sh_model=sh_held, lm2_model=lm2_held, c2_vocab=c2_vocab, c2_params=c2_held))
    logging.info("Refined+Reverified train07 in %.1fs (dim=%d)", perf_counter() - t0, tr_items[0]["x"].shape[1])
    va_items = list(map_images(refine_reverify_one, va_in, workers,
                               sh_model=sh_full, lm2_model=lm2_full, c2_vocab=c2_vocab, c2_params=c2_full))
    logging.info("Refined+Reverified val in %.1fs", perf_counter() - t0)

    tr_y, tr_v, tr_d = [], [], []
    for it in tr_items:
        y, v, d = iou_aligned_targets(it["box_final"], it["cls"], it["sb"], truth_tr[it["stem"]])
        tr_y.append(y)
        tr_v.append(v)
        tr_d.append(d)

    # FAST 2-fold OOF + full VAL (pure closed-form Multi-Kernel Nystrom Ridge, ~30s total!)
    splits = list(KFold(2, shuffle=True, random_state=42).split(tr_items))
    oof_p3, oof_b3 = [None] * len(tr_items), [None] * len(tr_items)
    with threadpool_limits(limits=min(workers, 32), user_api="blas"):
        for tr_i, va_i in splits:
            X = np.concatenate([tr_items[j]["x"][tr_v[j]] for j in tr_i])
            Y = np.concatenate([tr_y[j][tr_v[j]] for j in tr_i])
            D = np.concatenate([tr_d[j][tr_v[j]] for j in tr_i])
            C = np.concatenate([tr_items[j]["cls"][tr_v[j]] for j in tr_i])
            m_sc = fit_nystrom(X, Y, Y[:, 1] >= .5, cls_arr=C, M=3072, alpha=45.0, seed=42)
            keep = Y[:, 2] > .25
            m_sh = fit_nystrom(X[keep], D[keep], Y[keep, 2] >= .5, cls_arr=C[keep], M=2048, alpha=45.0,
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
        m_sc_full = fit_nystrom(X_all, Y_all, Y_all[:, 1] >= .5, cls_arr=C_all, M=3072, alpha=45.0, seed=42)
        keep = Y_all[:, 2] > .25
        m_sh_full = fit_nystrom(X_all[keep], D_all[keep], Y_all[keep, 2] >= .5, cls_arr=C_all[keep], M=2048, alpha=45.0,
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

    eval_preds(truth_tr, decode(tr_items, [c3(p) for p in oof_p3], oof_b3), "OOF exp8 ReVerified+Graph S3 pure")
    eval_preds(truth_tr, decode(tr_items, [0.75 * c3(p) + 0.25 * it["sb"] for p, it in zip(oof_p3, tr_items)], oof_b3),
               "OOF exp8 ReVerified+Graph S3 Blend")

    eval_preds(truth_va, decode(va_items, [c3(p) for p in va_p3], va_b3), "VAL exp8 ReVerified+Graph S3 pure")
    rep_va = eval_preds(truth_va, decode(va_items, [0.75 * c3(p) + 0.25 * it["sb"] for p, it in zip(va_p3, va_items)], va_b3),
                        "VAL exp8 ReVerified+Graph S3 Blend (top20)")
    eval_preds(truth_va, decode(va_items, [0.75 * c3(p) + 0.25 * it["sb"] for p, it in zip(va_p3, va_items)], va_b3, top_n=40),
               "VAL exp8 ReVerified+Graph S3 Blend (top40)")
    logging.info("exp8 Per-class AP (top20): %s", {k: round(v["ap"] * 100, 1) for k, v in rep_va["classes"].items()})

    out = Path("runs/exp/exp8")
    out.mkdir(parents=True, exist_ok=True)
    preds_out = decode(va_items, [0.75 * c3(p) + 0.25 * it["sb"] for p, it in zip(va_p3, va_items)], va_b3)
    (out / "predictions.json").write_text(json.dumps(preds_out))
    (out / "metrics.json").write_text(json.dumps(rep_va))
    logging.info("Total elapsed %.1fs", perf_counter() - t0)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        main()
