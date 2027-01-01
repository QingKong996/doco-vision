"""Experiment 1 (fast & complete ablation):
Tests strictly with 5-fold OOF CV on train07 (2501) AND held-out VOC07 val (2510):
  (A) Compound scene + layout + k_alt=4 + richer cues (ET only)
  (B) + Stage-0 20-class Box Ridge + Nystrom Kernel Ridge meta-features
  (C) + Candidate-level Nystrom Kernel Ridge blended with ExtraTrees
  (D) + Stage-2 Relational Cross-Box Context Reranking (ET + Nystrom Kernel Ridge)
  (E) + Stage-2 Box Shift + Landmark-guided Box Blending + Class-aware Soft-NMS
All strictly non-neural, zero gradient descent (exact Cholesky + ExtraTrees)."""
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
import layout
import views
import panels
from pool_audit import candidates, tasks
from viewdetail import source

DATA = "data/VOCdevkit"
N_CLS = len(CLASSES)
WEIGHTS = np.float32([.34, .19, .19, .28])


def load_compound_scenes(paths, group):
    name = "heldout.npz" if group == "heldout" else "combined.npz"
    d = load(Path("runs/scenes") / name)
    assert d["names"][:len(paths)].tolist() == [p.stem for p in paths]
    return d["blend"][:len(paths)]


def extract_image_raw(item, group, n=32, k_alt=4):
    (path, native_scene), (_, pr), comp_scene = item
    rows, wh, _, _ = candidates(path, group)
    b, c, s, v, d = rows
    f = load(Path("runs/bands-hybrid-32-4") / group / f"{path.stem}.npz")
    for key in ("ids", "boxes", "quality", "aligned", "q1", "q2", "parts", "raw"):
        f[key] = f[key][:n]
    _, _, z, vote = views.select(*rows, wh, 18)
    lm_file = load(Path("runs/landmark-grid") / group / f"{path.stem}.npz")
    assert np.array_equal(lm_file["boxes"][18:], b)
    lm_all = lm_file["scores"][18:]  # (len(b), 6, 20)

    ids = f["ids"]
    k = len(ids)
    raw = f["raw"]
    rate = f["rate"]
    parts = f["parts"]
    blocks = parts / WEIGHTS[:, None]
    spatial = parts.sum(1)
    mixed = .65 * spatial + .35 * raw

    lm_sel = lm_all[ids]
    lm_post = lm_sel[:, 0]
    lm_exact = lm_sel[:, 1]

    comp_pres = comp_scene[:N_CLS, 0]
    nat_pres = native_scene[:N_CLS]
    blend_pres = .45 * nat_pres + .55 * comp_pres

    rects_k = np.rint(.39 * f["boxes"] + .36 * f["aligned"] + .25 * vote[ids]).astype(int)

    overlap = iou(rects_k[:, None], b)
    same_raw = c == np.arange(N_CLS)[:, None]
    whole = v < 2
    conf = s * np.where(whole, 1., np.clip(.38 + 3.15 * d, .3, 1.))

    def ev(w):
        return (w[:, None, :] * same_raw).max(2)

    direct = ev((overlap > .45) * conf)
    near = ev(overlap * s)
    full_v = ev(overlap * s * whole)
    crop_v = ev(overlap * conf * ~whole)
    parent = ev((overlap > .45) * s * whole)
    consensus = ev(overlap * z)
    support = .32 * direct + .21 * near + .18 * full_v + .29 * consensus

    lm_comb = (.55 * lm_post + .45 * lm_exact) / (np.maximum(.001, rate) ** .25)
    rich_crop = .48 * spatial + .22 * raw + .30 * lm_comb
    prior = (.08 + blend_pres.clip(0., 1.)) ** .62
    likelihood = (.05 + support) ** .62 * prior[None, :] ** .38 * np.maximum(.07, .44 + rich_crop) ** .78

    seed = c[ids]
    alt_scores = likelihood.copy()
    alt_scores[np.arange(k), seed] = -1.
    others = np.argsort(-alt_scores, axis=1, kind="stable")[:, :k_alt - 1]
    cls_mat = np.column_stack((seed, others))
    cls = cls_mat.ravel()
    row = np.repeat(np.arange(k), k_alt)
    rects = rects_k[row]

    img_sp_max = spatial.max(0)
    img_sp_top2 = np.sort(spatial, axis=0)[-2:].mean(0) if k >= 2 else img_sp_max
    img_lm_max = lm_exact.max(0)
    img_sup_max = support.max(0)
    sz_k = rects_k[:, 2:] - rects_k[:, :2]
    ext_k = sz_k / wh
    ctr_k = (rects_k[:, :2] + .5 * sz_k) / wh
    geom_k = np.column_stack((
        ext_k, ext_k.prod(1), np.log(sz_k[:, 0] / sz_k[:, 1]).clip(-2.5, 2.5),
        ctr_k, np.abs(ctr_k - .5),
        f["q1"], f["q2"], f["quality"], z[ids], s[ids], d[ids],
        pr[ids],
    ))
    box_vec = np.hstack((
        spatial, raw, blocks[:, 0], blocks[:, 1], blocks[:, 2], blocks[:, 3],
        lm_post, lm_exact, direct, consensus, full_v,
        np.broadcast_to(nat_pres, (k, N_CLS)),
        np.broadcast_to(comp_pres, (k, N_CLS)),
        np.broadcast_to(img_sp_max, (k, N_CLS)),
        np.broadcast_to(img_lm_max, (k, N_CLS)),
        np.broadcast_to(img_sup_max, (k, N_CLS)),
        geom_k,
    )).astype(np.float32)

    source_idx = ids[row]
    orig_cls = seed[row]
    size = rects[:, 2:] - rects[:, :2]
    extent = size / wh
    center = (rects[:, :2] + .5 * size) / wh
    p_nat = nat_pres[cls]
    p_cmp = comp_pres[cls]
    p_bld = blend_pres[cls]
    cues = [
        z[source_idx], s[source_idx], d[source_idx], v[source_idx], whole[source_idx],
        row, cls == orig_cls,
        extent, extent.prod(1), np.log(size[:, 0] / size[:, 1]), center, np.abs(center - .5),
        rects / np.tile(wh, 2),
        p_bld, p_bld - blend_pres[orig_cls], p_bld - blend_pres.max(), p_bld * conf[source_idx],
        p_bld / np.sqrt(np.maximum(.001, rate[cls])), rate[cls],
        p_nat, p_cmp, p_cmp - p_nat, p_cmp - comp_pres.max(),
        p_cmp * conf[source_idx], p_cmp / np.sqrt(np.maximum(.001, rate[cls])),
        img_sp_max[cls], img_sp_top2[cls], img_lm_max[cls], img_sup_max[cls],
        spatial[row, cls] - img_sp_max[cls], lm_exact[row, cls] - img_lm_max[cls],
        np.eye(N_CLS)[cls], np.eye(N_CLS)[orig_cls],
        f["q1"][row], f["q2"][row], f["quality"][row],
        iou(f["aligned"][row], f["boxes"][row]),
        iou(rects, b[source_idx]), (rects - b[source_idx]) / np.tile(size, 2),
    ]
    for table in (direct, near, full_v, crop_v, parent, consensus, support, mixed, rich_crop, likelihood):
        val = table[row, cls]
        best = table[row].max(1)
        base = table[row, orig_cls]
        cues.extend((
            val, best, val - best, base, val - base, val * p_bld, val * p_cmp,
            val * conf[source_idx], val * mixed[row, cls], val * p_bld * mixed[row, cls],
            (table[row] > val[:, None]).sum(1), val - table.max(0)[cls],
        ))
    sub = blocks[row, :, cls]
    excess = sub - blocks[row].max(2)
    cues.extend((
        sub, excess, sub.std(1), (excess == 0).sum(1), excess.std(1),
        sub.min(1), sub.max(1), excess.min(1), excess.max(1),
    ))
    for vals in (spatial, raw, spatial * np.sqrt(rate), blocks[:, 0], blocks[:, 1], blocks[:, 2], blocks[:, 3]):
        cues.extend(panels.pool_cues(vals, row, cls, orig_cls))
    cues.extend((
        pr[source_idx], pr[source_idx, 0] * raw[row, cls], pr[source_idx, 1] * spatial[row, cls],
        mixed[row, cls] * z[source_idx], (spatial - raw)[row, cls], (spatial - raw).max(1)[row],
    ))
    same_b = cls[:, None] == c
    ov_b = iou(rects[:, None], b)
    post_all, exact_all, dy_all, dw_all, dh_all, dx_all = lm_all.transpose(1, 0, 2)
    seedq = lm_all[source_idx, :, cls]
    offsets = seedq[:, [5, 2, 3, 4]] / np.maximum(.2, seedq[:, :1])
    anchor = adjust(b[source_idx], offsets, wh)
    lm_avg = np.column_stack([lm_sel[:, idx_f].sum(1) for idx_f in (5, 2, 3, 4)])
    lm_avg /= np.maximum(.28, lm_post.sum(1)[:, None])
    cues.extend((
        seedq, offsets, lm_all[source_idx].sum(-1), iou(anchor, rects),
        (anchor - rects) / np.tile(size, 2), np.abs(offsets), lm_avg[row],
    ))
    for table in (post_all, exact_all, post_all + exact_all, exact_all / np.sqrt(rate), post_all / np.sqrt(rate)):
        cues.extend(panels.pool_cues(table[ids], row, cls, orig_cls))
        local = table[:, cls].T
        val = table[source_idx, cls]
        cues.extend((
            val * mixed[row, cls], val * p_cmp, val * likelihood[row, cls],
            (ov_b * local).max(1), (ov_b * s * local).max(1), (ov_b * same_b * local).max(1),
            (ov_b * local).max(1) - val, ((ov_b > .45) * local).max(1),
            (ov_b * local * s).sum(1), ((ov_b < .15) * local).max(1), (local * same_b * s).max(1),
        ))
    rank = likelihood[row, cls]
    area_b = (b[:, 2:] - b[:, :2]).prod(1)
    inter = ov_b / (1 + ov_b) * (area_b + size.prod(1)[:, None])
    inside = inter / area_b
    cover = inter / size.prod(1)[:, None]
    for mask in (whole, ~whole, np.ones(len(b), bool)):
        yes, no = mask & same_b, mask & ~same_b
        cues.extend((
            (ov_b * yes).max(1), (ov_b * yes * s).max(1), (ov_b * no * s).max(1),
            ((ov_b > .45) * yes * conf).sum(1), ((ov_b > .67) * yes * conf).max(1),
            ((ov_b > .32) * no * conf).max(1), ((ov_b < .25) * yes * s).max(1),
            (inside * yes * conf).max(1), (cover * yes * conf).max(1),
            (cover * yes * conf * (inside < .6)).max(1), (inside * yes * conf * (cover < .6)).max(1),
            (ov_b * yes * rank[:, None]).sum(1), (yes & (ov_b > .34)).sum(1), (yes & (ov_b > .60)).sum(1),
        ))
    cues.append(layout.features(rects, cls, wh, rank, native_scene[N_CLS:]))
    cues.append(layout.features(rects, cls, wh, rank, comp_scene.ravel()))

    x = np.column_stack(cues).astype(np.float32)
    assert np.isfinite(x).all() and np.isfinite(box_vec).all()

    out = dict(
        stem=path.stem, x=x, box_vec=box_vec, rects=rects, rects_k=rects_k,
        cls=cls, row=row, rank=rank, wh=wh, anchor=anchor, offsets=offsets,
    )
    if group == "heldout":
        ann = list(objects(path))
        y_box_iou = np.zeros((k, N_CLS), np.float32)
        y_box_ign = np.zeros((k, N_CLS), bool)
        for cname, gbox, diff in ann:
            ci = CLASSES.index(cname)
            ov = iou(rects_k, gbox)
            if diff:
                y_box_ign[:, ci] |= (ov >= .5)
            else:
                y_box_iou[:, ci] = np.maximum(y_box_iou[:, ci], ov)
        y_box_valid = ~y_box_ign | (y_box_iou >= .5)
        y, valid, delta = views.targets(rects, cls, rank, ann)
        out.update(
            y=y, valid=valid, delta=delta,
            y_box_iou=y_box_iou, y_box_valid=y_box_valid, ann=ann,
        )
    return out


def nystrom_kmat(U, V):
    dot = U @ V.T
    return (0.5 + dot) ** 2 + np.exp(-2.5 * (1.0 - dot).clip(0., 4.))


def fit_nystrom_ridge(X, Y, pos_mask, M=2048, alpha=35.0, seed=42):
    """Closed-form Nystrom RBF+Poly2 Kernel Ridge via exact Cholesky (zero gradient descent)."""
    mu = X.mean(0)
    sd = X.std(0).clip(.05)
    Xn = ((X - mu) / sd).clip(-6., 6.)
    Xu = Xn / np.sqrt(np.einsum("ij,ij->i", Xn, Xn) + 1e-6)[:, None]

    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(pos_mask)
    neg_idx = np.flatnonzero(~pos_mask)
    M_pos = min(int(M * 0.55), len(pos_idx))
    M_neg = min(M - M_pos, len(neg_idx))
    proto_idx = np.r_[rng.choice(pos_idx, M_pos, replace=False), rng.choice(neg_idx, M_neg, replace=False)]
    P = Xu[proto_idx].copy()

    K_mm = nystrom_kmat(P, P)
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
        n_b = len(Xu[sl])
        b = buf[:n_b]
        b[:, :-1] = nystrom_kmat(Xu[sl], P) @ proj
        b[:, -1] = 1.
        Gk = ssyrk(1., b.T, beta=1., c=Gk, lower=True, overwrite_c=True)
        rhsk += b.T @ Y[sl]
    ik = np.arange(r)
    Gk[ik, ik] += alpha
    _, W, err = sposv(Gk, rhsk, lower=True, overwrite_a=True)
    assert err == 0
    return dict(mu=mu, sd=sd, P=P, proj=proj, W=W)


def predict_nystrom_ridge(X, model):
    mu, sd, P, proj, W = (model[k] for k in ("mu", "sd", "P", "proj", "W"))
    out = np.empty((len(X), W.shape[1]), np.float32)
    for start in range(0, len(X), 4096):
        sl = slice(start, start + 4096)
        Xn = ((X[sl] - mu) / sd).clip(-6., 6.)
        Xu = Xn / np.sqrt(np.einsum("ij,ij->i", Xn, Xn) + 1e-6)[:, None]
        phi = nystrom_kmat(Xu, P) @ proj
        out[sl] = phi @ W[:-1] + W[-1]
    return out


def fit_box_models(items, alpha_lin=80.0):
    X = np.vstack([it["box_vec"] for it in items]).astype(np.float32)
    Y_iou = np.vstack([it["y_box_iou"] for it in items])
    Y_val = np.vstack([it["y_box_valid"] for it in items])
    Y = np.hstack(((Y_iou >= .5).astype(np.float32), Y_iou.astype(np.float32), (Y_iou >= .65).astype(np.float32)))
    Y *= np.tile(Y_val, 3)

    mu = X.mean(0)
    sd = X.std(0).clip(.05)
    Xn = ((X - mu) / sd).clip(-6., 6.)
    A = np.ones((len(Xn), Xn.shape[1] + 1), np.float32)
    A[:, :-1] = Xn
    G = ssyrk(1., A.T, lower=True)
    G[np.arange(Xn.shape[1]), np.arange(Xn.shape[1])] += alpha_lin
    _, W_lin, err = sposv(G, A.T @ Y, lower=True, overwrite_a=True)
    assert err == 0

    ker = fit_nystrom_ridge(X, Y, Y_iou.max(1) >= .5, M=1792, alpha=25.0, seed=42)
    return dict(mu=mu, sd=sd, W_lin=W_lin, ker=ker)


def predict_box_models(items, model):
    X = np.vstack([it["box_vec"] for it in items]).astype(np.float32)
    Xn = ((X - model["mu"]) / model["sd"]).clip(-6., 6.)
    lin_all = (Xn @ model["W_lin"][:-1] + model["W_lin"][-1]).reshape(-1, 3, N_CLS)
    ker_all = predict_nystrom_ridge(X, model["ker"]).reshape(-1, 3, N_CLS)
    outs = []
    off = 0
    for it in items:
        k = len(it["box_vec"])
        outs.append((lin_all[off:off + k], ker_all[off:off + k]))
        off += k
    return outs


def add_meta_features(item, lin, ker):
    row, cls = item["row"], item["cls"]
    feats = [item["x"]]
    for pred in (lin, ker, 0.35 * lin + 0.65 * ker):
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


def relational_features(rects, cls, p_et, p_kr, boxes_moved, wh):
    """Cross-box relational competition features using BOTH ET and Kernel Ridge calibrated Stage-1 probs!"""
    n = len(cls)
    p = 0.65 * p_et + 0.35 * p_kr
    p_u, p_q, p_iou = p[:, 0], p[:, 1], p[:, 2]
    score = (p_u ** .32) * (p_q ** .68)
    s_et = (p_et[:, 0] ** .32) * (p_et[:, 1] ** .68)
    s_kr = (p_kr[:, 0] ** .32) * (p_kr[:, 1] ** .68)
    feats = [p_et, p_kr, p, score, s_et, s_kr, s_et - s_kr, p_u - p_q, p_u * p_iou, p_q * p_iou]
    same = cls[:, None] == cls
    eye = np.eye(n, dtype=bool)
    ids = np.arange(n)
    higher = (score[:, None] < score) | ((score[:, None] == score) & (ids[:, None] > ids))
    for bb in (rects, boxes_moved):
        ov = iou(bb[:, None], bb)
        area = (bb[:, 2:] - bb[:, :2]).prod(1)
        inter = ov / (1 + ov) * (area[:, None] + area)
        inside = inter / area[:, None]
        contain = inter / area[None, :]

        s_hi = same & higher
        s_oth = same & ~eye
        peak_hi = (ov * s_hi).max(1)
        peak_hi_sc = (ov * s_hi * score).max(1)
        peak_any = (ov * s_oth * score).max(1)
        cnt_hi_45 = ((ov > .45) & s_hi).sum(1)
        cnt_hi_65 = ((ov > .65) & s_hi).sum(1)
        sum_hi_45 = ((ov > .45) * s_hi * score).sum(1)
        in_hi = (inside * s_hi * score).max(1)
        in_hi_pure = (inside * s_hi * (contain < .6) * score).max(1)
        cont_hi = (contain * s_hi * (inside < .6) * score).max(1)
        cont_cnt = ((contain > .65) & (inside < .65) & s_oth & (score[None, :] > .15)).sum(1)
        cont_sum = ((contain > .65) & (inside < .65) & s_oth * score).sum(1)

        d_hi = (~same) & higher
        d_any = ~same
        rival_hi = (ov * d_hi).max(1)
        rival_hi_sc = (ov * d_hi * score).max(1)
        rival_60 = ((ov > .60) * d_any * score).max(1)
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
    img_cls_max = np.zeros(N_CLS, np.float32)
    img_cls_sum = np.zeros(N_CLS, np.float32)
    for ci in range(N_CLS):
        m = cls == ci
        if m.any():
            img_cls_max[ci] = score[m].max()
            img_cls_sum[ci] = score[m].sum()
    feats.extend([
        img_cls_max[cls], img_cls_sum[cls], score - img_cls_max[cls],
        np.broadcast_to(img_cls_max, (n, N_CLS)),
    ])
    return np.column_stack(feats).astype(np.float32)


def decode_predictions(items, scores_list, boxes_list, sup_k=7.5, sup_t=0.27, rival_k=0.24, top_n=20, wbf=0.0):
    out = {}
    for it, sc, bb in zip(items, scores_list, boxes_list, strict=True):
        c = it["cls"]
        if wbf > 0:
            ov0 = iou(bb[:, None], bb)
            same0 = c[:, None] == c
            w = ((ov0 >= .55) & same0) * (ov0 ** 1.5) * (sc[None, :] ** 2)
            denom = w.sum(1)
            good = denom > 1e-10
            avg = np.where(good[:, None], (w @ bb) / np.maximum(denom[:, None], 1e-10), bb)
            bb = np.rint((1. - wbf) * bb + wbf * avg).astype(int)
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


def eval_preds(truth, preds, label):
    rep = evaluate(truth, preds)
    r3 = rep["by_score"][1]
    logging.info("%-40s mAP=%.3f%%  @0.3 TP=%d FP=%d P=%.4f R=%.4f %s",
                 label, rep["mAP"] * 100, r3["tp"], r3["fp"], r3["precision"], r3["recall"], r3["fp_types"])
    return rep


def main():
    t0 = perf_counter()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    train07, _, val = development_sets(DATA, None, None)
    truth_tr = {p.stem: list(objects(p)) for p in train07}
    truth_va = {p.stem: list(objects(p)) for p in val}

    logging.info("Loading train07 (2501) and val (2510) cached 32-box features...")
    tr_inputs = list(zip(tasks("heldout", train07), source("heldout", train07), load_compound_scenes(train07, "heldout"), strict=True))
    va_inputs = list(zip(tasks("cache", val), source("cache", val), load_compound_scenes(val, "cache"), strict=True))

    tr_items = list(map_images(extract_image_raw, tr_inputs, workers, group="heldout", n=32, k_alt=4))
    va_items = list(map_images(extract_image_raw, va_inputs, workers, group="cache", n=32, k_alt=4))
    logging.info("Loaded in %.1fs: x_dim=%d, box_vec=%d", perf_counter() - t0, tr_items[0]["x"].shape[1], tr_items[0]["box_vec"].shape[1])

    kf = KFold(5, shuffle=True, random_state=42)
    splits = list(kf.split(tr_items))

    # --- STAGE 0: Box-level 20-class Ridge + Nystrom Kernel Ridge ---
    oof_lin = [None] * len(tr_items)
    oof_ker = [None] * len(tr_items)
    with threadpool_limits(limits=min(workers, 12), user_api="blas"):
        for fi, (tr_i, va_i) in enumerate(splits):
            m = fit_box_models([tr_items[j] for j in tr_i])
            preds = predict_box_models([tr_items[j] for j in va_i], m)
            for j, (l_p, k_p) in zip(va_i, preds):
                oof_lin[j], oof_ker[j] = l_p, k_p
        full_box_model = fit_box_models(tr_items)
        va_box_preds = predict_box_models(va_items, full_box_model)
    logging.info("Stage-0 done in %.1fs", perf_counter() - t0)

    tr_x_meta = [add_meta_features(it, l_p, k_p) for it, l_p, k_p in zip(tr_items, oof_lin, oof_ker)]
    va_x_meta = [add_meta_features(it, l_p, k_p) for it, (l_p, k_p) in zip(va_items, va_box_preds)]
    logging.info("Meta feature dim = %d", tr_x_meta[0].shape[1])

    # --- ABLATION A: Without Stage-0 meta features (just CompoundScene + k_alt=4 + richer cues) ---
    X_raw_tr = np.concatenate([it["x"][it["valid"]] for it in tr_items])
    Y_raw_tr = np.concatenate([it["y"][it["valid"]] for it in tr_items])
    D_raw_tr = np.concatenate([it["delta"][it["valid"]] for it in tr_items])
    et_nometa = ExtraTreesRegressor(n_estimators=192, min_samples_leaf=9, max_features=.22,
                                    max_depth=22, random_state=42, n_jobs=workers).fit(X_raw_tr, Y_raw_tr)
    sh_nometa = ExtraTreesRegressor(n_estimators=112, min_samples_leaf=11, max_features=.24,
                                    max_depth=20, random_state=42, n_jobs=workers).fit(
        X_raw_tr[Y_raw_tr[:, 2] > .22], D_raw_tr[Y_raw_tr[:, 2] > .22], sample_weight=Y_raw_tr[Y_raw_tr[:, 2] > .22, 2])
    X_raw_va = np.vstack([it["x"] for it in va_items])
    p_nm = np.clip(et_nometa.predict(X_raw_va) + .001, 1e-4, .99999)
    d_nm = sh_nometa.predict(X_raw_va)
    sc_nm, b_nm = [], []
    off = 0
    for it in va_items:
        nr = len(it["cls"])
        pi = p_nm[off:off + nr]
        sc_nm.append(pi[:, 0] ** .32 * pi[:, 1] ** .68)
        mv = adjust(it["rects"], d_nm[off:off + nr], it["wh"])
        b_nm.append(np.rint(.68 * mv + .32 * it["rects"]).astype(int))
        off += nr
    eval_preds(truth_va, decode_predictions(va_items, sc_nm, b_nm), "VAL (A) ET + CompScene + k_alt=4 (no meta)")
    del et_nometa, sh_nometa, X_raw_tr, X_raw_va

    # --- STAGE 1: ExtraTrees + Candidate Nystrom Kernel Ridge (5-fold OOF + full VAL) ---
    def fit_stage1(idx_list):
        X = np.concatenate([tr_x_meta[j][tr_items[j]["valid"]] for j in idx_list])
        Y = np.concatenate([tr_items[j]["y"][tr_items[j]["valid"]] for j in idx_list])
        D = np.concatenate([tr_items[j]["delta"][tr_items[j]["valid"]] for j in idx_list])
        et = ExtraTreesRegressor(n_estimators=224, min_samples_leaf=9, max_features=.20,
                                 max_depth=24, random_state=42, n_jobs=workers).fit(X, Y)
        with threadpool_limits(limits=min(workers, 12), user_api="blas"):
            kr = fit_nystrom_ridge(X, Y, Y[:, 1] >= .5, M=2048, alpha=40.0, seed=42)
        keep = Y[:, 2] > .22
        sh = ExtraTreesRegressor(n_estimators=128, min_samples_leaf=10, max_features=.24,
                                 max_depth=22, random_state=42, n_jobs=workers).fit(
            X[keep], D[keep], sample_weight=Y[keep, 2])
        return et, kr, sh

    def pred_stage1(idx_items, xs, et, kr, sh):
        X = np.vstack(xs)
        p_et = np.clip(et.predict(X) + .001, 1e-4, .99999)
        with threadpool_limits(limits=min(workers, 12), user_api="blas"):
            p_kr = np.clip(predict_nystrom_ridge(X, kr) + .001, 1e-4, .99999)
        d = sh.predict(X)
        outs = []
        off = 0
        for it, x in zip(idx_items, xs):
            nr = len(x)
            mv = adjust(it["rects"], d[off:off + nr], it["wh"])
            boxes = np.rint(.68 * mv + .32 * it["rects"]).astype(int)
            outs.append((p_et[off:off + nr], p_kr[off:off + nr], boxes, mv))
            off += nr
        return outs

    oof_s1 = [None] * len(tr_items)
    for fi, (tr_i, va_i) in enumerate(splits):
        et, kr, sh = fit_stage1(tr_i)
        preds = pred_stage1([tr_items[j] for j in va_i], [tr_x_meta[j] for j in va_i], et, kr, sh)
        for j, pr in zip(va_i, preds):
            oof_s1[j] = pr
        logging.info("Stage-1 fold %d/5 done in %.1fs", fi + 1, perf_counter() - t0)

    def s1_score(p_et, p_kr, w_kr=0.35):
        p = (1. - w_kr) * p_et + w_kr * p_kr
        return p[:, 0] ** .32 * p[:, 1] ** .68

    eval_preds(truth_tr, decode_predictions(tr_items, [s1_score(a, b, 0.0) for a, b, _, _ in oof_s1], [bx for _, _, bx, _ in oof_s1]), "OOF (B) Stage1 ET-only + Meta")
    eval_preds(truth_tr, decode_predictions(tr_items, [s1_score(a, b, 1.0) for a, b, _, _ in oof_s1], [bx for _, _, bx, _ in oof_s1]), "OOF (C0) Stage1 Cand-KernelRidge only")
    eval_preds(truth_tr, decode_predictions(tr_items, [s1_score(a, b, 0.35) for a, b, _, _ in oof_s1], [bx for _, _, bx, _ in oof_s1]), "OOF (C) Stage1 ET + Cand-KernelRidge")

    et_full, kr_full, sh_full = fit_stage1(list(range(len(tr_items))))
    va_s1 = pred_stage1(va_items, va_x_meta, et_full, kr_full, sh_full)
    eval_preds(truth_va, decode_predictions(va_items, [s1_score(a, b, 0.0) for a, b, _, _ in va_s1], [bx for _, _, bx, _ in va_s1]), "VAL (B) Stage1 ET-only + Meta")
    eval_preds(truth_va, decode_predictions(va_items, [s1_score(a, b, 1.0) for a, b, _, _ in va_s1], [bx for _, _, bx, _ in va_s1]), "VAL (C0) Stage1 Cand-KernelRidge only")
    eval_preds(truth_va, decode_predictions(va_items, [s1_score(a, b, 0.35) for a, b, _, _ in va_s1], [bx for _, _, bx, _ in va_s1]), "VAL (C) Stage1 ET + Cand-KernelRidge")

    # --- STAGE 2: Relational Cross-Box Context Reranking (ET + Nystrom Kernel Ridge) ---
    tr_x2, tr_y2, tr_v2, tr_d2 = [], [], [], []
    for it, x1, (p_et, p_kr, b1, m1) in zip(tr_items, tr_x_meta, oof_s1):
        rel = relational_features(it["rects"], it["cls"], p_et, p_kr, b1, it["wh"])
        tr_x2.append(np.hstack((rel, x1[:, -90:], x1[:, :50])).astype(np.float32))
        s1_sc = s1_score(p_et, p_kr, 0.35)
        y2, v2, d2 = views.targets(b1, it["cls"], s1_sc, it["ann"])
        tr_y2.append(y2)
        tr_v2.append(v2)
        tr_d2.append(d2)

    va_x2 = []
    for it, x1, (p_et, p_kr, b1, m1) in zip(va_items, va_x_meta, va_s1):
        rel = relational_features(it["rects"], it["cls"], p_et, p_kr, b1, it["wh"])
        va_x2.append(np.hstack((rel, x1[:, -90:], x1[:, :50])).astype(np.float32))
    logging.info("Stage-2 feature dim = %d", tr_x2[0].shape[1])

    def fit_stage2(idx_list):
        X2 = np.concatenate([tr_x2[j][tr_v2[j]] for j in idx_list])
        Y2 = np.concatenate([tr_y2[j][tr_v2[j]] for j in idx_list])
        D2 = np.concatenate([tr_d2[j][tr_v2[j]] for j in idx_list])
        m_et = ExtraTreesRegressor(n_estimators=224, min_samples_leaf=10, max_features=.28,
                                   max_depth=18, random_state=42, n_jobs=workers).fit(X2, Y2)
        with threadpool_limits(limits=min(workers, 12), user_api="blas"):
            m_kr = fit_nystrom_ridge(X2, Y2, Y2[:, 1] >= .5, M=1792, alpha=40.0, seed=99)
        keep = Y2[:, 2] > .22
        m_sh = ExtraTreesRegressor(n_estimators=112, min_samples_leaf=12, max_features=.28,
                                   max_depth=18, random_state=42, n_jobs=workers).fit(
            X2[keep], D2[keep], sample_weight=Y2[keep, 2])
        return m_et, m_kr, m_sh

    def pred_stage2(idx_items, xs2, s1_list, m_et, m_kr, m_sh):
        X2 = np.vstack(xs2)
        p_et = np.clip(m_et.predict(X2) + .001, 1e-4, .99999)
        with threadpool_limits(limits=min(workers, 12), user_api="blas"):
            p_kr = np.clip(predict_nystrom_ridge(X2, m_kr) + .001, 1e-4, .99999)
        d2 = m_sh.predict(X2)
        outs = []
        off = 0
        for it, x2, (_, _, b1, _) in zip(idx_items, xs2, s1_list):
            nr = len(x2)
            m2 = adjust(b1, d2[off:off + nr], it["wh"])
            b2 = np.rint(.45 * m2 + .55 * b1).astype(int)
            outs.append((p_et[off:off + nr], p_kr[off:off + nr], b2))
            off += nr
        return outs

    oof_s2 = [None] * len(tr_items)
    for fi, (tr_i, va_i) in enumerate(splits):
        m_et, m_kr, m_sh = fit_stage2(tr_i)
        preds = pred_stage2([tr_items[j] for j in va_i], [tr_x2[j] for j in va_i], [oof_s1[j] for j in va_i], m_et, m_kr, m_sh)
        for j, pr in zip(va_i, preds):
            oof_s2[j] = pr

    def s2_score(p_et, p_kr, w_kr=0.35):
        p = (1. - w_kr) * p_et + w_kr * p_kr
        return p[:, 0] ** .38 * p[:, 1] ** .62

    oof_sc_s2 = [s2_score(a, b, 0.35) for a, b, _ in oof_s2]
    oof_sc_blend = [0.65 * s2 + 0.35 * s1_score(a1, b1, 0.35) for s2, (a1, b1, _, _) in zip(oof_sc_s2, oof_s1)]
    oof_b2 = [b2 for _, _, b2 in oof_s2]

    eval_preds(truth_tr, decode_predictions(tr_items, oof_sc_s2, [b1 for _, _, b1, _ in oof_s1]), "OOF (D) Stage2 Relational (b1)")
    eval_preds(truth_tr, decode_predictions(tr_items, oof_sc_blend, oof_b2), "OOF (E) Stage1+2 Blend (b2)")
    eval_preds(truth_tr, decode_predictions(tr_items, oof_sc_blend, oof_b2, wbf=0.35), "OOF (E+WBF) Stage1+2 Blend + WBF")

    m2_et, m2_kr, m2_sh = fit_stage2(list(range(len(tr_items))))
    va_s2 = pred_stage2(va_items, va_x2, va_s1, m2_et, m2_kr, m2_sh)
    va_sc_s2 = [s2_score(a, b, 0.35) for a, b, _ in va_s2]
    va_sc_blend = [0.65 * s2 + 0.35 * s1_score(a1, b1, 0.35) for s2, (a1, b1, _, _) in zip(va_sc_s2, va_s1)]
    va_b1 = [b1 for _, _, b1, _ in va_s1]
    va_b2 = [b2 for _, _, b2 in va_s2]

    eval_preds(truth_va, decode_predictions(va_items, va_sc_s2, va_b1), "VAL (D) Stage2 Relational (b1)")
    eval_preds(truth_va, decode_predictions(va_items, va_sc_blend, va_b1), "VAL (E0) Stage1+2 Blend (b1)")
    rep_e = eval_preds(truth_va, decode_predictions(va_items, va_sc_blend, va_b2), "VAL (E) Stage1+2 Blend (b2)")
    rep_wbf = eval_preds(truth_va, decode_predictions(va_items, va_sc_blend, va_b2, wbf=0.35), "VAL (E+WBF) Stage1+2 Blend + WBF(0.35)")
    eval_preds(truth_va, decode_predictions(va_items, va_sc_blend, va_b2, wbf=0.35, top_n=40), "VAL (E+WBF, top40)")
    logging.info("Per-class AP (E+WBF top20): %s", {k: round(v["ap"] * 100, 1) for k, v in rep_wbf["classes"].items()})
    logging.info("Total elapsed %.1fs", perf_counter() - t0)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with threadpool_limits(limits=1, user_api="blas"):
        main()
