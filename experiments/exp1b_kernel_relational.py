"""Experiment 1b (fast ~60s): Multi-kernel Nystrom Kernel Ridge + Stage-2 Relational Cross-Box
Reranking + Kernel Box Regression on existing 32-box caches (5-fold OOF on train07 + full VAL).
Strictly closed-form Cholesky + ExtraTrees (ZERO neural nets, ZERO gradient descent)."""
import json
import logging
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg.blas import ssyrk
from scipy.linalg.lapack import sposv
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent / 'helpers', Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[2]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from voc import CLASSES, development_sets, iou, objects
from checkpoints import load, save
from evaluate import evaluate
from localization import adjust
from workers import map_images
import views
from pool_audit import tasks
from viewdetail import source
from exp1_fusion import extract_image_raw, load_compound_scenes, decode_predictions, eval_preds, N_CLS

DATA = "data/VOCdevkit"


def kmat_multi(U, V):
    """Smooth multi-scale cosine-RBF + degree-2 + degree-3 polynomial kernel on unit sphere."""
    dot = U @ V.T
    d = (1.0 - dot).clip(0., 4.)
    return 0.40 * (0.5 + dot) ** 2 + 0.15 * (0.5 + dot) ** 3 + 0.65 * np.exp(-2.2 * d) + 0.55 * np.exp(-5.0 * d)


def transform_features(X, mu, sd):
    z = (X - mu) / sd
    # Smooth arcsinh compression preserves tails without clipping discontinuities
    z = np.arcsinh(z * 0.7) * 1.4
    return z / np.sqrt(np.einsum("ij,ij->i", z, z) + 1e-6)[:, None]


def fit_nystrom(X, Y, pos_mask, cls_arr=None, M=3072, alpha=35.0, seed=42, sample_weight=None):
    mu = X.mean(0)
    sd = X.std(0).clip(.05)
    Xu = transform_features(X, mu, sd)

    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(pos_mask)
    neg_idx = np.flatnonzero(~pos_mask)
    if cls_arr is not None:
        # Stratified prototype selection across all 20 classes (guarantees rare classes get centers!)
        chosen = []
        per_cls_pos = max(20, int(M * 0.58) // N_CLS)
        per_cls_neg = max(15, (M - per_cls_pos * N_CLS) // N_CLS)
        for ci in range(N_CLS):
            pi = np.flatnonzero(pos_mask & (cls_arr == ci))
            ni = np.flatnonzero((~pos_mask) & (cls_arr == ci))
            if len(pi):
                chosen.append(rng.choice(pi, min(per_cls_pos, len(pi)), replace=False))
            if len(ni):
                chosen.append(rng.choice(ni, min(per_cls_neg, len(ni)), replace=False))
        proto_idx = np.unique(np.concatenate(chosen))
        if len(proto_idx) < M:
            rem = np.setdiff1d(np.arange(len(Xu)), proto_idx)
            proto_idx = np.r_[proto_idx, rng.choice(rem, min(M - len(proto_idx), len(rem)), replace=False)]
    else:
        M_pos = min(int(M * 0.58), len(pos_idx))
        M_neg = min(M - M_pos, len(neg_idx))
        proto_idx = np.r_[rng.choice(pos_idx, M_pos, replace=False), rng.choice(neg_idx, M_neg, replace=False)]
    P = Xu[proto_idx].copy()

    K_mm = kmat_multi(P, P)
    K_mm[np.arange(len(P)), np.arange(len(P))] += 1e-3
    evals, evecs = np.linalg.eigh(K_mm)
    keep = evals > 1e-4
    proj = (evecs[:, keep] / np.sqrt(evals[keep])).astype(np.float32)

    r = proj.shape[1]
    Gk = np.zeros((r + 1, r + 1), np.float32, order="F")
    rhsk = np.zeros((r + 1, Y.shape[1]), np.float32)
    buf = np.ones((4096, r + 1), np.float32)
    for start in range(0, len(Xu), 4096):
        sl = slice(start, start + 4096)
        nb = len(Xu[sl])
        b = buf[:nb]
        b[:, :-1] = kmat_multi(Xu[sl], P) @ proj
        b[:, -1] = 1.
        ys = Y[sl]
        if sample_weight is not None:
            sw = np.sqrt(sample_weight[sl])[:, None]
            b = b * sw
            ys = ys * sw
        Gk = ssyrk(1., b.T, beta=1., c=Gk, lower=True, overwrite_c=True)
        rhsk += b.T @ ys
    ik = np.arange(r)
    Gk[ik, ik] += alpha
    _, W, err = sposv(Gk, rhsk, lower=True, overwrite_a=True)
    assert err == 0
    return dict(mu=mu, sd=sd, P=P, proj=proj, W=W)


def pred_nystrom(X, model):
    mu, sd, P, proj, W = (model[k] for k in ("mu", "sd", "P", "proj", "W"))
    out = np.empty((len(X), W.shape[1]), np.float32)
    for start in range(0, len(X), 4096):
        sl = slice(start, start + 4096)
        Xu = transform_features(X[sl], mu, sd)
        phi = kmat_multi(Xu, P) @ proj
        out[sl] = phi @ W[:-1] + W[-1]
    return out


def fit_box_stage0(items):
    X = np.vstack([it["box_vec"] for it in items]).astype(np.float32)
    Y_iou = np.vstack([it["y_box_iou"] for it in items])
    Y_val = np.vstack([it["y_box_valid"] for it in items])
    Y = np.hstack(((Y_iou >= .5).astype(np.float32), Y_iou.astype(np.float32), (Y_iou >= .65).astype(np.float32)))
    Y *= np.tile(Y_val, 3)

    mu = X.mean(0)
    sd = X.std(0).clip(.05)
    Xn = np.arcsinh(((X - mu) / sd) * 0.7) * 1.4
    A = np.ones((len(Xn), Xn.shape[1] + 1), np.float32)
    A[:, :-1] = Xn
    G = ssyrk(1., A.T, lower=True)
    G[np.arange(Xn.shape[1]), np.arange(Xn.shape[1])] += 80.0
    _, W_lin, err = sposv(G, A.T @ Y, lower=True, overwrite_a=True)
    assert err == 0

    ker = fit_nystrom(X, Y, Y_iou.max(1) >= .5, M=2048, alpha=22.0, seed=42)
    return dict(mu=mu, sd=sd, W_lin=W_lin, ker=ker)


def pred_box_stage0(items, model):
    X = np.vstack([it["box_vec"] for it in items]).astype(np.float32)
    Xn = np.arcsinh(((X - model["mu"]) / model["sd"]) * 0.7) * 1.4
    lin_all = (Xn @ model["W_lin"][:-1] + model["W_lin"][-1]).reshape(-1, 3, N_CLS)
    ker_all = pred_nystrom(X, model["ker"]).reshape(-1, 3, N_CLS)
    outs = []
    off = 0
    for it in items:
        k = len(it["box_vec"])
        outs.append((lin_all[off:off + k], ker_all[off:off + k]))
        off += k
    return outs


def add_meta(item, lin, ker):
    row, cls = item["row"], item["cls"]
    feats = [item["x"]]
    for pred in (lin, ker, 0.30 * lin + 0.70 * ker):
        for t in range(3):
            tab = pred[:, t]
            own = tab[row, cls]
            high = tab[row].max(1)
            other = np.where(cls[:, None] == np.arange(N_CLS), -10., tab[row]).max(1)
            img_max = tab.max(0)[cls]
            img_top2 = np.sort(tab, axis=0)[-2:].mean(0)[cls] if len(tab) >= 2 else img_max
            feats.extend([
                own, high, own - high, own - other, own - img_max, img_max, img_top2,
                (tab[row] > own[:, None]).sum(1),
                own / (tab[row].std(1) + .05),
            ])
        p_hit = np.clip(pred[row, 0, cls], 0., 1.)
        p_iou = np.clip(pred[row, 1, cls], 0., 1.)
        p_65 = np.clip(pred[row, 2, cls], 0., 1.)
        feats.extend([p_hit * p_iou, p_hit * p_65, p_hit - p_65])
    return np.column_stack(feats).astype(np.float32)


def relational_features(rects, cls, p_kr, boxes_moved, wh):
    """Cross-box relational competition features from Stage-1 calibrated probabilities & refined boxes."""
    n = len(cls)
    p_u, p_q, p_iou = p_kr[:, 0], p_kr[:, 1], p_kr[:, 2]
    score = (p_u ** .32) * (p_q ** .68)
    feats = [p_kr, score, p_u - p_q, p_u * p_iou, p_q * p_iou, p_u / (p_q + 0.02)]
    same = cls[:, None] == cls
    eye = np.eye(n, dtype=bool)
    ids = np.arange(n)
    higher = (score[:, None] < score) | ((score[:, None] == score) & (ids[:, None] > ids))
    for bb in (rects, boxes_moved):
        ov = iou(bb[:, None], bb)
        area = (bb[:, 2:] - bb[:, :2]).prod(1)
        inter = ov / (1. + ov) * (area[:, None] + area)
        inside = inter / area[:, None]
        contain = inter / area[None, :]

        s_hi = same & higher
        s_oth = same & ~eye
        peak_hi = (ov * s_hi).max(1)
        peak_hi_sc = (ov * s_hi * score).max(1)
        peak_any = (ov * s_oth * score).max(1)
        cnt_hi_45 = ((ov > .45) & s_hi).sum(1)
        cnt_hi_65 = ((ov > .65) & s_hi).sum(1)
        sum_hi_45 = (((ov > .45) & s_hi) * score).sum(1)
        in_hi = (inside * s_hi * score).max(1)
        in_hi_pure = ((inside * s_hi * (contain < .6)) * score).max(1)
        cont_hi = ((contain * s_hi * (inside < .6)) * score).max(1)
        cont_cnt = ((contain > .65) & (inside < .65) & s_oth & (score[None, :] > .15)).sum(1)
        cont_sum = (((contain > .65) & (inside < .65) & s_oth) * score).sum(1)

        d_hi = (~same) & higher
        d_any = ~same
        rival_hi = (ov * d_hi).max(1)
        rival_hi_sc = (ov * d_hi * score).max(1)
        rival_60 = (((ov > .60) & d_any) * score).max(1)
        rival_diff = score - rival_60
        rival_ratio = score / (rival_60 + .02)

        soft_sc = score * np.exp(-7.5 * np.maximum(0., peak_hi - .27) ** 2 - .24 * rival_hi ** 2)

        feats.extend([
            peak_hi, peak_hi_sc, peak_any, cnt_hi_45, cnt_hi_65, sum_hi_45,
            in_hi, in_hi_pure, cont_hi, cont_cnt, cont_sum,
            rival_hi, rival_hi_sc, rival_60, rival_diff, rival_ratio,
            soft_sc, score - soft_sc,
            score / (score.max() + 1e-5),
            score / ((same * score).max(1) + 1e-5),
            (same & higher).sum(1),
            higher.sum(1),
        ])
    # Per-class image-level top-1 & top-2 Stage-1 scores (20-class co-occurrence context!)
    img_cls_max = np.zeros(N_CLS, np.float32)
    img_cls_sum = np.zeros(N_CLS, np.float32)
    for ci in range(N_CLS):
        m = cls == ci
        if m.any():
            img_cls_max[ci] = score[m].max()
            img_cls_sum[ci] = score[m].sum()
    # Also same-box rival class score distribution (20-dim max score on overlapping boxes!)
    ov_m = iou(boxes_moved[:, None], boxes_moved)
    local_cls_max = np.zeros((n, N_CLS), np.float32)
    for ci in range(N_CLS):
        m = cls == ci
        if m.any():
            local_cls_max[:, ci] = (ov_m[:, m] * score[m]).max(1)

    feats.extend([
        img_cls_max[cls], img_cls_sum[cls], score - img_cls_max[cls],
        np.broadcast_to(img_cls_max, (n, N_CLS)),
        local_cls_max,
    ])
    return np.column_stack(feats).astype(np.float32)


def iou_aligned_targets(boxes, labels, scores, annotations):
    """Assign unique=1 to the best IoU-weighted match for each GT object."""
    overlap = np.zeros(len(labels), np.float32)
    matched = np.full(len(labels), -1)
    ignore = np.zeros(len(labels), bool)
    for j, (name, box, difficult) in enumerate(annotations):
        quality = iou(boxes, box)
        update = (labels == CLASSES.index(name)) & (quality > overlap)
        overlap[update] = quality[update]
        matched[update] = j
        ignore[update] = difficult
    good = overlap >= .5
    unique = np.zeros(len(labels), np.float32)
    rank_key = 0.55 * overlap + 0.45 * scores
    for j in np.unique(matched[good]):
        idx = np.flatnonzero(good & (matched == j))
        unique[idx[rank_key[idx].argmax()]] = 1.
    y = np.column_stack((unique, .87 * good + .13 * overlap, overlap))
    # Delta targets
    from localization import targets as loc_targets, center_size
    q, _, truth = loc_targets(boxes, labels, annotations)
    pos = q > .22
    delta = np.zeros((len(boxes), 4), np.float32)
    if pos.any():
        src, sz = center_size(boxes[pos])
        dst, ex = center_size(truth[pos])
        delta[pos] = np.column_stack(((dst - src) / sz, np.log(ex / sz))).clip(-.9, .9)
    return y.astype(np.float32), ~(ignore & good), delta


def main():
    t0 = perf_counter()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    train07, _, val = development_sets(DATA, None, None)
    truth_tr = {p.stem: list(objects(p)) for p in train07}
    truth_va = {p.stem: list(objects(p)) for p in val}

    tr_inputs = list(zip(tasks("heldout", train07), source("heldout", train07), load_compound_scenes(train07, "heldout"), strict=True))
    va_inputs = list(zip(tasks("cache", val), source("cache", val), load_compound_scenes(val, "cache"), strict=True))

    tr_items = list(map_images(extract_image_raw, tr_inputs, workers, group="heldout", n=32, k_alt=4))
    va_items = list(map_images(extract_image_raw, va_inputs, workers, group="cache", n=32, k_alt=4))
    logging.info("Loaded in %.1fs: x=%d, box_vec=%d", perf_counter() - t0, tr_items[0]["x"].shape[1], tr_items[0]["box_vec"].shape[1])

    kf = KFold(5, shuffle=True, random_state=42)
    splits = list(kf.split(tr_items))

    # --- STAGE 0: Multi-class Box Ridge + Multi-Kernel Nystrom ---
    oof_s0 = [None] * len(tr_items)
    with threadpool_limits(limits=min(workers, 12), user_api="blas"):
        for tr_i, va_i in splits:
            m = fit_box_stage0([tr_items[j] for j in tr_i])
            for j, pr in zip(va_i, pred_box_stage0([tr_items[j] for j in va_i], m)):
                oof_s0[j] = pr
        m0_full = fit_box_stage0(tr_items)
        va_s0 = pred_box_stage0(va_items, m0_full)
    logging.info("Stage-0 done in %.1fs", perf_counter() - t0)

    tr_x1 = [add_meta(it, l_p, k_p) for it, (l_p, k_p) in zip(tr_items, oof_s0)]
    va_x1 = [add_meta(it, l_p, k_p) for it, (l_p, k_p) in zip(va_items, va_s0)]
    logging.info("Stage-1 feature dim = %d", tr_x1[0].shape[1])

    # --- STAGE 1: Fast Multi-Kernel Nystrom Ridge (score + box shift!) ---
    def fit_s1_kr(idx_list, M=3072, alpha=35.0):
        X = np.concatenate([tr_x1[j][tr_items[j]["valid"]] for j in idx_list])
        Y = np.concatenate([tr_items[j]["y"][tr_items[j]["valid"]] for j in idx_list])
        D = np.concatenate([tr_items[j]["delta"][tr_items[j]["valid"]] for j in idx_list])
        C = np.concatenate([tr_items[j]["cls"][tr_items[j]["valid"]] for j in idx_list])
        kr = fit_nystrom(X, Y, Y[:, 1] >= .5, cls_arr=C, M=M, alpha=alpha, seed=42)
        keep = Y[:, 2] > .22
        kr_sh = fit_nystrom(X[keep], D[keep], Y[keep, 2] >= .5, cls_arr=C[keep], M=2048, alpha=30.0,
                            seed=77, sample_weight=Y[keep, 2])
        return kr, kr_sh

    def pred_s1_kr(items, xs, kr, kr_sh):
        X = np.vstack(xs)
        p = np.clip(pred_nystrom(X, kr) + .001, 1e-4, .99999)
        d = pred_nystrom(X, kr_sh)
        outs = []
        off = 0
        for it, x in zip(items, xs):
            nr = len(x)
            mv = adjust(it["rects"], d[off:off + nr], it["wh"])
            boxes = np.rint(.72 * mv + .28 * it["rects"]).astype(int)
            outs.append((p[off:off + nr], boxes, mv))
            off += nr
        return outs

    oof_s1 = [None] * len(tr_items)
    with threadpool_limits(limits=min(workers, 12), user_api="blas"):
        for fi, (tr_i, va_i) in enumerate(splits):
            kr, kr_sh = fit_s1_kr(tr_i, M=3072, alpha=35.0)
            for j, pr in zip(va_i, pred_s1_kr([tr_items[j] for j in va_i], [tr_x1[j] for j in va_i], kr, kr_sh)):
                oof_s1[j] = pr
            logging.info("Stage-1 KR fold %d/5 done in %.1fs", fi + 1, perf_counter() - t0)
        kr_full, kr_sh_full = fit_s1_kr(list(range(len(tr_items))), M=3072, alpha=35.0)
        va_s1 = pred_s1_kr(va_items, va_x1, kr_full, kr_sh_full)

    def comb(p, a=0.35):
        return (p[:, 0] ** a) * (p[:, 1] ** (1. - a))

    eval_preds(truth_tr, decode_predictions(tr_items, [comb(p, .35) for p, _, _ in oof_s1], [b for _, b, _ in oof_s1]),
               "OOF Stage1 MultiKernel-KR (M=3072, sh=KR)")
    eval_preds(truth_va, decode_predictions(va_items, [comb(p, .35) for p, _, _ in va_s1], [b for _, b, _ in va_s1]),
               "VAL Stage1 MultiKernel-KR (M=3072, sh=KR)")
    eval_preds(truth_va, decode_predictions(va_items, [comb(p, .35) for p, _, _ in va_s1], [b for _, b, _ in va_s1], wbf=0.3),
               "VAL Stage1 MultiKernel-KR + WBF(0.3)")

    # --- STAGE 2: Relational Cross-Box Context Reranking (KR + ET + IoU-aligned targets!) ---
    tr_x2, tr_y2, tr_v2, tr_d2 = [], [], [], []
    for it, x1, (p1, b1, _) in zip(tr_items, tr_x1, oof_s1):
        rel = relational_features(it["rects"], it["cls"], p1, b1, it["wh"])
        tr_x2.append(np.hstack((rel, x1[:, -90:], x1[:, :50])).astype(np.float32))
        y2, v2, d2 = iou_aligned_targets(b1, it["cls"], comb(p1, .35), it["ann"])
        tr_y2.append(y2)
        tr_v2.append(v2)
        tr_d2.append(d2)

    va_x2 = []
    for it, x1, (p1, b1, _) in zip(va_items, va_x1, va_s1):
        rel = relational_features(it["rects"], it["cls"], p1, b1, it["wh"])
        va_x2.append(np.hstack((rel, x1[:, -90:], x1[:, :50])).astype(np.float32))
    logging.info("Stage-2 dim = %d", tr_x2[0].shape[1])

    oof_s2_kr = [None] * len(tr_items)
    oof_s2_et = [None] * len(tr_items)
    oof_b2 = [None] * len(tr_items)
    for fi, (tr_i, va_i) in enumerate(splits):
        X2 = np.concatenate([tr_x2[j][tr_v2[j]] for j in tr_i])
        Y2 = np.concatenate([tr_y2[j][tr_v2[j]] for j in tr_i])
        D2 = np.concatenate([tr_d2[j][tr_v2[j]] for j in tr_i])
        C2 = np.concatenate([tr_items[j]["cls"][tr_v2[j]] for j in tr_i])
        with threadpool_limits(limits=min(workers, 12), user_api="blas"):
            m2_kr = fit_nystrom(X2, Y2, Y2[:, 1] >= .5, cls_arr=C2, M=2560, alpha=40.0, seed=99)
            keep = Y2[:, 2] > .22
            m2_sh = fit_nystrom(X2[keep], D2[keep], Y2[keep, 2] >= .5, cls_arr=C2[keep], M=1536, alpha=35.0,
                                seed=101, sample_weight=Y2[keep, 2])
        m2_et = ExtraTreesRegressor(n_estimators=192, min_samples_leaf=10, max_features=.28,
                                    max_depth=18, random_state=42, n_jobs=workers).fit(X2, Y2)
        Xva = np.vstack([tr_x2[j] for j in va_i])
        with threadpool_limits(limits=min(workers, 12), user_api="blas"):
            pk = np.clip(pred_nystrom(Xva, m2_kr) + .001, 1e-4, .99999)
            dk = pred_nystrom(Xva, m2_sh)
        pe = np.clip(m2_et.predict(Xva) + .001, 1e-4, .99999)
        off = 0
        for j in va_i:
            nr = len(tr_x2[j])
            oof_s2_kr[j] = pk[off:off + nr]
            oof_s2_et[j] = pe[off:off + nr]
            b1 = oof_s1[j][1]
            mv2 = adjust(b1, dk[off:off + nr], tr_items[j]["wh"])
            oof_b2[j] = np.rint(.45 * mv2 + .55 * b1).astype(int)
            off += nr
        logging.info("Stage-2 fold %d/5 done in %.1fs", fi + 1, perf_counter() - t0)

    # Evaluate OOF combinations (select weights ONLY from OOF!)
    for tag, sc_fn, b_list in [
        ("OOF S2-KR only (b1)", lambda i: comb(oof_s2_kr[i], .38), [x[1] for x in oof_s1]),
        ("OOF S2-ET only (b1)", lambda i: comb(oof_s2_et[i], .38), [x[1] for x in oof_s1]),
        ("OOF S2-KR+ET (b1)", lambda i: comb(0.65 * oof_s2_kr[i] + 0.35 * oof_s2_et[i], .38), [x[1] for x in oof_s1]),
        ("OOF S1+S2-KR+ET (b1)", lambda i: 0.65 * comb(0.65 * oof_s2_kr[i] + 0.35 * oof_s2_et[i], .38) + 0.35 * comb(oof_s1[i][0], .35), [x[1] for x in oof_s1]),
        ("OOF S1+S2-KR+ET (b2)", lambda i: 0.65 * comb(0.65 * oof_s2_kr[i] + 0.35 * oof_s2_et[i], .38) + 0.35 * comb(oof_s1[i][0], .35), oof_b2),
        ("OOF S1+S2-KR+ET (b2, WBF.3)", lambda i: 0.65 * comb(0.65 * oof_s2_kr[i] + 0.35 * oof_s2_et[i], .38) + 0.35 * comb(oof_s1[i][0], .35), oof_b2),
    ]:
        wbf_v = 0.30 if "WBF" in tag else 0.0
        eval_preds(truth_tr, decode_predictions(tr_items, [sc_fn(i) for i in range(len(tr_items))], b_list, wbf=wbf_v), tag)

    # Full Stage-2 fit & VAL evaluation
    X2_all = np.concatenate([tr_x2[j][tr_v2[j]] for j in range(len(tr_items))])
    Y2_all = np.concatenate([tr_y2[j][tr_v2[j]] for j in range(len(tr_items))])
    D2_all = np.concatenate([tr_d2[j][tr_v2[j]] for j in range(len(tr_items))])
    C2_all = np.concatenate([tr_items[j]["cls"][tr_v2[j]] for j in range(len(tr_items))])
    with threadpool_limits(limits=min(workers, 12), user_api="blas"):
        m2_kr_full = fit_nystrom(X2_all, Y2_all, Y2_all[:, 1] >= .5, cls_arr=C2_all, M=2560, alpha=40.0, seed=99)
        keep = Y2_all[:, 2] > .22
        m2_sh_full = fit_nystrom(X2_all[keep], D2_all[keep], Y2_all[keep, 2] >= .5, cls_arr=C2_all[keep], M=1536, alpha=35.0,
                                 seed=101, sample_weight=Y2_all[keep, 2])
    m2_et_full = ExtraTreesRegressor(n_estimators=192, min_samples_leaf=10, max_features=.28,
                                     max_depth=18, random_state=42, n_jobs=workers).fit(X2_all, Y2_all)

    Xva2 = np.vstack(va_x2)
    with threadpool_limits(limits=min(workers, 12), user_api="blas"):
        pk_va = np.clip(pred_nystrom(Xva2, m2_kr_full) + .001, 1e-4, .99999)
        dk_va = pred_nystrom(Xva2, m2_sh_full)
    pe_va = np.clip(m2_et_full.predict(Xva2) + .001, 1e-4, .99999)

    va_s2_kr, va_s2_et, va_b1, va_b2 = [], [], [], []
    off = 0
    for it, (_, b1, _) in zip(va_items, va_s1):
        nr = len(it["cls"])
        va_s2_kr.append(pk_va[off:off + nr])
        va_s2_et.append(pe_va[off:off + nr])
        va_b1.append(b1)
        mv2 = adjust(b1, dk_va[off:off + nr], it["wh"])
        va_b2.append(np.rint(.45 * mv2 + .55 * b1).astype(int))
        off += nr

    eval_preds(truth_va, decode_predictions(va_items, [comb(p, .38) for p in va_s2_kr], va_b1), "VAL S2-KR only (b1)")
    eval_preds(truth_va, decode_predictions(va_items, [comb(p, .38) for p in va_s2_et], va_b1), "VAL S2-ET only (b1)")
    eval_preds(truth_va, decode_predictions(va_items, [comb(0.65 * a + 0.35 * b, .38) for a, b in zip(va_s2_kr, va_s2_et)], va_b1), "VAL S2-KR+ET (b1)")
    sc_va_blend = [0.65 * comb(0.65 * a + 0.35 * b, .38) + 0.35 * comb(s1[0], .35)
                   for a, b, s1 in zip(va_s2_kr, va_s2_et, va_s1)]
    rep_b1 = eval_preds(truth_va, decode_predictions(va_items, sc_va_blend, va_b1), "VAL S1+S2-KR+ET (b1)")
    rep_b2 = eval_preds(truth_va, decode_predictions(va_items, sc_va_blend, va_b2), "VAL S1+S2-KR+ET (b2)")
    rep_wbf = eval_preds(truth_va, decode_predictions(va_items, sc_va_blend, va_b2, wbf=0.30), "VAL S1+S2-KR+ET (b2, WBF.3)")
    eval_preds(truth_va, decode_predictions(va_items, sc_va_blend, va_b2, wbf=0.30, top_n=40), "VAL S1+S2-KR+ET (b2, WBF.3, top40)")
    logging.info("Per-class AP (b2, top20): %s", {k: round(v["ap"] * 100, 1) for k, v in rep_b2["classes"].items()})

    # Save compact Stage-1+2 predictions for Cascade Localization Experiment 5!
    out = Path("runs/exp/exp1b")
    out.mkdir(parents=True, exist_ok=True)
    save(out / "oof.npz", dict(
        names=np.array([it["stem"] for it in tr_items]),
        sizes=np.array([len(it["cls"]) for it in tr_items]),
        cls=np.concatenate([it["cls"] for it in tr_items]),
        rects=np.vstack([it["rects"] for it in tr_items]),
        b1=np.vstack([x[1] for x in oof_s1]),
        b2=np.vstack(oof_b2),
        p1=np.vstack([x[0] for x in oof_s1]),
        p2_kr=np.vstack(oof_s2_kr),
        p2_et=np.vstack(oof_s2_et),
    ))
    save(out / "val.npz", dict(
        names=np.array([it["stem"] for it in va_items]),
        sizes=np.array([len(it["cls"]) for it in va_items]),
        cls=np.concatenate([it["cls"] for it in va_items]),
        rects=np.vstack([it["rects"] for it in va_items]),
        b1=np.vstack(va_b1),
        b2=np.vstack(va_b2),
        p1=np.vstack([x[0] for x in va_s1]),
        p2_kr=np.vstack(va_s2_kr),
        p2_et=np.vstack(va_s2_et),
    ))
    logging.info("Done in %.1fs", perf_counter() - t0)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with threadpool_limits(limits=1, user_api="blas"):
        main()
