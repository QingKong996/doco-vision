"""Experiment 7c: Grand Unified Non-Neural Pipeline on N=40 `pool_v2` (`11-views + verify-oof`
`agn_tight` shortlist) combining ALL 6 orthogonal visual encoders:
  crops_v2 (6-band opponent-color+LBP+exterior Dual Heads A&B) + landmarks_v2 (24x24 192-word)
  + adaptive (9-scale native Fisher) + parts + templates + multi-view/strong consensus + compound scene!
Closed-form Stage-0 (20-class Box KR) -> Stage-1 (Cand MultiKernel KR M=4096) -> Stage-2 (Relational KR+ET).
Strictly 5-fold OOF CV on train07 (2501) + held-out VOC07 val (2510). ZERO gradient descent."""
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
import panels
from pool_audit import candidates, tasks
from exp1_fusion import eval_preds, decode_predictions, N_CLS
from exp1b_kernel_relational import (
    fit_nystrom, pred_nystrom, relational_features, iou_aligned_targets,
)
from exp2_shortlist import load_compound_scenes

DATA = "data/VOCdevkit"
N_BOX = 40
K_ALT = 4
BAND_W = np.float32([.26, .16, .16, .18, .13, .11])


def load_group_arrays(group, paths):
    sl = load(Path("runs/exp/pool_v2") / f"{group}_shortlist.npz")
    gf = load(Path("runs/exp/grand_feats") / f"{group}.npz")
    assert sl["names"].tolist() == [p.stem for p in paths]
    assert gf["names"].tolist() == [p.stem for p in paths]
    cuts_sl = np.cumsum(sl["sizes"])[:-1]
    cuts_gf = np.cumsum(gf["sizes"])[:-1]

    sl_split = {k: np.split(sl[k], cuts_sl) for k in ("boxes", "raw_boxes", "cls", "score", "view", "z", "pr")}
    gf_split = {k: np.split(gf[k], cuts_gf) for k in ("sa", "sp", "se", "sagn", "sp_b", "se_b", "lm2", "adap", "tmpl", "part")}
    nat_tasks = tasks(group, paths)
    comp_scenes = load_compound_scenes(paths, group)

    items = []
    for i, (path, nat_scene) in enumerate(nat_tasks):
        k = int(gf["sizes"][i])
        sl_i = {key: val[i][:k] for key, val in sl_split.items()}
        gf_i = {key: val[i].astype(np.float32) for key, val in gf_split.items()}
        items.append((path, nat_scene, comp_scenes[i], sl_i, gf_i))
    return items


def build_box_data(item, group):
    """Build per-image box_vec (k, D_box) and raw support tables for Stage-0 & Stage-1."""
    path, nat_scene, comp_scene, sl, gf = item
    rows, wh, _, _ = candidates(path, group)
    b_mv, c_mv, s_mv, v_mv, d_mv = rows

    # Also load strong full-image pool from verify-oof
    vo_grp = "heldout" if group == "heldout" else "combined"
    vo = load(Path("runs/verify-oof") / vo_grp / f"{path.stem}.npz")
    v_ord = np.argsort(-vo["score"], kind="stable")[:40]
    vb, vc, vs = vo["boxes"][v_ord], vo["cls"][v_ord], vo["score"][v_ord]

    B_all = np.vstack((b_mv, vb))
    C_all = np.r_[c_mv, vc]
    S_all = np.r_[s_mv, vs]
    V_all = np.r_[v_mv, np.full(len(vb), 11, v_mv.dtype)]
    D_all = np.r_[d_mv, np.ones(len(vb), d_mv.dtype)]
    whole_all = (V_all < 2) | (V_all == 11)
    is_strong_all = V_all == 11
    conf_all = S_all * np.where(whole_all, 1., np.clip(.38 + 3.15 * D_all, .3, 1.))

    rects_k = sl["boxes"].astype(int)
    k = len(rects_k)
    seed_c = sl["cls"].astype(int)

    # Multi-view + strong support tables on rects_k (k, 20)
    ov_all = iou(rects_k[:, None], B_all)
    same_all = C_all == np.arange(N_CLS)[:, None]

    def ev(w):
        return (w[:, None, :] * same_all).max(2)

    direct = ev((ov_all > .45) * conf_all)
    near = ev(ov_all * S_all)
    full_v = ev(ov_all * S_all * (V_all < 2))
    strong_v = ev(ov_all * S_all * is_strong_all)
    strong_dir = ev((ov_all > .45) * S_all * is_strong_all)
    crop_v = ev(ov_all * conf_all * ~whole_all)
    support = .28 * direct + .18 * near + .15 * full_v + .24 * strong_v + .15 * crop_v

    # Unpack all 6 visual encoders!
    sa = gf["sa"]          # (k, 6, 20) Head A pure 20-class per band (already weighted by BAND_W)
    sa_blk = sa / BAND_W[:, None]
    sa_sum = sa.sum(1)     # (k, 20)
    sp = gf["sp"]          # (k, 20) Head B det presence
    se = gf["se"]          # (k, 20) Head B exact55
    sagn = gf["sagn"]      # (k,)
    sp_b = gf["sp_b"] / BAND_W[:, None]  # (k, 6, 20)
    se_b = gf["se_b"] / BAND_W[:, None]  # (k, 6, 20)
    lm2 = gf["lm2"]        # (k, 7, 20): present, exact55, exact70, dy, dw, dh, dx
    lm_p, lm_e55, lm_e70 = lm2[:, 0], lm2[:, 1], lm2[:, 2]
    adap = gf["adap"]      # (k, 20)
    tmpl = gf["tmpl"]      # (k, 20)
    part = gf["part"]      # (k, 20)

    comp_pres = comp_scene[:N_CLS, 0]
    nat_pres = nat_scene[:N_CLS]
    bld_pres = .40 * nat_pres + .60 * comp_pres

    # Image-level max across the 40 boxes (bottom-up object presence prior!)
    img_sa = sa_sum.max(0)
    img_se = se.max(0)
    img_lm = lm_e55.max(0)
    img_ad = adap.max(0)
    img_pt = part.max(0)
    img_sup = support.max(0)

    sz_k = rects_k[:, 2:] - rects_k[:, :2]
    ext_k = sz_k / wh
    ctr_k = (rects_k[:, :2] + .5 * sz_k) / wh
    geom_k = np.column_stack((
        ext_k, ext_k.prod(1), np.log(sz_k[:, 0] / sz_k[:, 1]).clip(-2.5, 2.5),
        ctr_k, np.abs(ctr_k - .5), sagn, sl["z"], sl["score"], (sl["view"] == 11).astype(np.float32),
        sl["pr"],
    ))

    # Rich 20-class box_vec for Stage-0 (22 x 20 + 16 = ~456 dims per box!)
    box_vec = np.hstack((
        sa_sum, sa_blk[:, 0], sa_blk[:, 1], sa_blk[:, 2], sa_blk[:, 3], sa_blk[:, 4], sa_blk[:, 5],
        sp, se, lm_p, lm_e55, lm_e70, adap, part, tmpl,
        direct, strong_v, support,
        np.broadcast_to(nat_pres, (k, N_CLS)),
        np.broadcast_to(comp_pres, (k, N_CLS)),
        np.broadcast_to(img_sa, (k, N_CLS)),
        np.broadcast_to(img_se, (k, N_CLS)),
        np.broadcast_to(img_lm, (k, N_CLS)),
        np.broadcast_to(img_ad, (k, N_CLS)),
        geom_k,
    )).astype(np.float32)
    assert np.isfinite(box_vec).all()

    out = dict(
        stem=path.stem, wh=wh, rects_k=rects_k, seed_c=seed_c, box_vec=box_vec,
        sl=sl, sa_sum=sa_sum, sa_blk=sa_blk, sp=sp, se=se, sagn=sagn, sp_b=sp_b, se_b=se_b,
        lm2=lm2, adap=adap, tmpl=tmpl, part=part,
        direct=direct, near=near, full_v=full_v, strong_v=strong_v, strong_dir=strong_dir,
        crop_v=crop_v, support=support,
        nat_scene=nat_scene, comp_scene=comp_scene, nat_pres=nat_pres, comp_pres=comp_pres, bld_pres=bld_pres,
        B_all=B_all, C_all=C_all, S_all=S_all, V_all=V_all, conf_all=conf_all,
        whole_all=whole_all, is_strong_all=is_strong_all, ov_all=ov_all,
        img_peaks=(img_sa, img_se, img_lm, img_ad, img_pt, img_sup),
    )
    if group == "heldout":
        ann = list(objects(path))
        y_iou = np.zeros((k, N_CLS), np.float32)
        y_ign = np.zeros((k, N_CLS), bool)
        for cname, gbox, diff in ann:
            ci = CLASSES.index(cname)
            ov = iou(rects_k, gbox)
            if diff:
                y_ign[:, ci] |= (ov >= .5)
            else:
                y_iou[:, ci] = np.maximum(y_iou[:, ci], ov)
        out["y_box_iou"] = y_iou
        out["y_box_valid"] = ~y_ign | (y_iou >= .5)
        out["ann"] = ann
    return out


def build_candidate_features(it, lin, ker, k_alt=K_ALT, is_train=False):
    """Use Stage-0 Kernel Ridge to pick top-k_alt classes per box & build rich Stage-1 matrix!"""
    k = len(it["rects_k"])
    seed = it["seed_c"]
    s0_blend = 0.30 * lin[:, 0] + 0.70 * ker[:, 0] + 0.35 * ker[:, 1]
    alt = s0_blend.copy()
    alt[np.arange(k), seed] = -1e9
    others = np.argsort(-alt, axis=1, kind="stable")[:, :k_alt - 1]
    cls = np.column_stack((seed, others)).ravel()
    row = np.repeat(np.arange(k), k_alt)
    rects = it["rects_k"][row]
    orig_cls = seed[row]
    wh = it["wh"]
    ii = np.arange(len(cls))

    size = rects[:, 2:] - rects[:, :2]
    extent = size / wh
    center = (rects[:, :2] + .5 * size) / wh
    sl = it["sl"]
    nat_pres, comp_pres, bld_pres = it["nat_pres"], it["comp_pres"], it["bld_pres"]
    p_nat, p_cmp, p_bld = nat_pres[cls], comp_pres[cls], bld_pres[cls]
    img_sa, img_se, img_lm, img_ad, img_pt, img_sup = it["img_peaks"]

    # Stage-0 meta features (lin, ker, blend across all 4 targets: hit50, iou, hit65, hit75!)
    cues = [
        sl["z"][row], sl["score"][row], sl["view"][row], (sl["view"][row] == 11).astype(np.float32),
        sl["pr"][row], it["sagn"][row], row, (cls == orig_cls).astype(np.float32),
        extent, extent.prod(1), np.log(size[:, 0] / size[:, 1]), center, np.abs(center - .5),
        rects / np.tile(wh, 2),
        p_bld, p_bld - bld_pres[orig_cls], p_bld - bld_pres.max(),
        p_nat, p_cmp, p_cmp - p_nat, p_cmp - comp_pres.max(),
        img_sa[cls], img_se[cls], img_lm[cls], img_ad[cls], img_pt[cls], img_sup[cls],
        np.eye(N_CLS)[cls], np.eye(N_CLS)[orig_cls],
    ]

    for pred in (lin, ker, 0.30 * lin + 0.70 * ker):
        for t in range(4):
            tab = pred[:, t]
            own = tab[row, cls]
            high = tab[row].max(1)
            other = np.where(cls[:, None] == np.arange(N_CLS), -10., tab[row]).max(1)
            imax = tab.max(0)[cls]
            itop2 = np.sort(tab, axis=0)[-2:].mean(0)[cls] if k >= 2 else imax
            cues.extend([
                own, high, own - high, own - other, own - imax, imax, itop2,
                (tab[row] > own[:, None]).sum(1), own / (tab[row].std(1) + .05),
            ])
        p50 = np.clip(pred[row, 0, cls], 0., 1.)
        piou = np.clip(pred[row, 1, cls], 0., 1.)
        p65 = np.clip(pred[row, 2, cls], 0., 1.)
        p75 = np.clip(pred[row, 3, cls], 0., 1.)
        cues.extend([p50 * piou, p50 * p65, p65 * p75, p50 - p65, p65 - p75])

    # Per-encoder class scores & margins across ALL 6 visual encoders!
    lm2 = it["lm2"]
    lm_p, lm_e55, lm_e70 = lm2[:, 0], lm2[:, 1], lm2[:, 2]
    for tab in (
        it["sa_sum"], it["sp"], it["se"], lm_p, lm_e55, lm_e70,
        it["adap"], it["part"], it["tmpl"],
        it["direct"], it["near"], it["full_v"], it["strong_v"], it["strong_dir"], it["crop_v"], it["support"],
    ):
        cues.extend(panels.pool_cues(tab, row, cls, orig_cls))
        val = tab[row, cls]
        cues.extend([val * p_bld, val * sl["z"][row], val * it["sagn"][row]])

    # 6-band spatial + exterior context ring breakdown (Head A, Head B presence, Head B exact)!
    for blk in (it["sa_blk"], it["sp_b"], it["se_b"]):
        sub = blk[row, :, cls]              # (M, 6)
        exc = sub - blk[row].max(2)         # (M, 6)
        # Critical interior-vs-rim-vs-exterior contrasts!
        cues.extend([
            sub, exc, sub.std(1), sub.min(1), sub.max(1), (exc == 0).sum(1),
            sub[:, 3] - sub[:, 4],  # center vs inner rim
            sub[:, 3] - sub[:, 5],  # center vs exterior context ring
            sub[:, 4] - sub[:, 5],  # inner rim vs exterior context ring
            sub[:, 1] - sub[:, 2],  # top vs bottom
        ])

    # landmarks_v2 class-specific offset cues (dy, dw, dh, dx -> indices 3,4,5,6)
    lm_own = lm2[row, :, cls]  # (M, 7)
    lm_off = lm_own[:, [6, 3, 4, 5]] / np.maximum(.20, lm_own[:, :1])
    anchor = adjust(rects, lm_off, wh)
    cues.extend([
        lm_own, lm_off, np.abs(lm_off), np.linalg.norm(lm_off, axis=1),
        iou(anchor, rects), (anchor - rects) / np.tile(size, 2),
        lm_own[:, 1] - lm_own[:, 2],  # exact55 - exact70
        it["se"][row, cls] * lm_own[:, 1],  # crops_v2_exact * landmarks_v2_exact!
        it["se"][row, cls] * it["adap"][row, cls],
    ])

    # Cross-view & strong-branch overlap geometry on unified raw pool
    rank_proxy = np.clip(0.30 * lin[row, 0, cls] + 0.70 * ker[row, 0, cls], 1e-4, 1.0)
    ov_b = it["ov_all"][row]
    C_all, S_all, conf_all = it["C_all"], it["S_all"], it["conf_all"]
    same_b = cls[:, None] == C_all
    area_b = (it["B_all"][:, 2:] - it["B_all"][:, :2]).prod(1)
    inter = ov_b / (1. + ov_b) * (area_b + size.prod(1)[:, None])
    inside = inter / area_b
    cover = inter / size.prod(1)[:, None]
    for mask in (it["whole_all"], it["is_strong_all"], ~it["whole_all"], np.ones(len(C_all), bool)):
        yes, no = mask & same_b, mask & ~same_b
        cues.extend([
            (ov_b * yes).max(1), (ov_b * yes * S_all).max(1), (ov_b * no * S_all).max(1),
            ((ov_b > .45) * yes * conf_all).sum(1), ((ov_b > .67) * yes * conf_all).max(1),
            ((ov_b > .32) * no * conf_all).max(1),
            (inside * yes * conf_all).max(1), (cover * yes * conf_all).max(1),
            (cover * yes * conf_all * (inside < .6)).max(1), (inside * yes * conf_all * (cover < .6)).max(1),
            (yes & (ov_b > .35)).sum(1), (yes & (ov_b > .60)).sum(1),
        ])

    # Spatial layout from BOTH native and compound scenes
    cues.append(layout.features(rects, cls, wh, rank_proxy, it["nat_scene"][N_CLS:]))
    cues.append(layout.features(rects, cls, wh, rank_proxy, it["comp_scene"].ravel()))

    x = np.column_stack(cues).astype(np.float32)
    assert np.isfinite(x).all()
    res = dict(stem=it["stem"], x=x, rects=rects, cls=cls, row=row, wh=wh, s0=rank_proxy)
    if is_train:
        y, valid, delta = iou_aligned_targets(rects, cls, rank_proxy, it["ann"])
        res.update(y=y, valid=valid, delta=delta, ann=it["ann"])
    return res


def fit_stage0(items):
    X = np.vstack([it["box_vec"] for it in items]).astype(np.float32)
    Y_iou = np.vstack([it["y_box_iou"] for it in items])
    Y_val = np.vstack([it["y_box_valid"] for it in items])
    Y = np.hstack((
        (Y_iou >= .50).astype(np.float32),
        Y_iou.astype(np.float32),
        (Y_iou >= .65).astype(np.float32),
        (Y_iou >= .75).astype(np.float32),
    )) * np.tile(Y_val, 4)

    mu = X.mean(0)
    sd = X.std(0).clip(.05)
    Xn = np.arcsinh(((X - mu) / sd) * 0.7) * 1.4
    A = np.ones((len(Xn), Xn.shape[1] + 1), np.float32)
    A[:, :-1] = Xn
    G = ssyrk(1., A.T, lower=True)
    G[np.arange(Xn.shape[1]), np.arange(Xn.shape[1])] += 100.0
    _, W_lin, err = sposv(G, A.T @ Y, lower=True, overwrite_a=True)
    assert err == 0

    ker = fit_nystrom(X, Y, Y_iou.max(1) >= .5, M=2560, alpha=25.0, seed=42)
    return dict(mu=mu, sd=sd, W_lin=W_lin, ker=ker)


def pred_stage0(items, model):
    X = np.vstack([it["box_vec"] for it in items]).astype(np.float32)
    Xn = np.arcsinh(((X - model["mu"]) / model["sd"]) * 0.7) * 1.4
    lin_all = (Xn @ model["W_lin"][:-1] + model["W_lin"][-1]).reshape(-1, 4, N_CLS)
    ker_all = pred_nystrom(X, model["ker"]).reshape(-1, 4, N_CLS)
    outs = []
    off = 0
    for it in items:
        k = len(it["box_vec"])
        outs.append((lin_all[off:off + k], ker_all[off:off + k]))
        off += k
    return outs


def main():
    t0 = perf_counter()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 36
    train07, _, val = development_sets(DATA, None, None)
    truth_tr = {p.stem: list(objects(p)) for p in train07}
    truth_va = {p.stem: list(objects(p)) for p in val}

    logging.info("Loading pool_v2 + grand_feats for train07 & val...")
    tr_raw = load_group_arrays("heldout", train07)
    va_raw = load_group_arrays("cache", val)

    tr_box = list(map_images(build_box_data, tr_raw, min(workers, 24), group="heldout"))
    va_box = list(map_images(build_box_data, va_raw, min(workers, 24), group="cache"))
    del tr_raw, va_raw
    logging.info("Built box_vec in %.1fs: dim=%d, avg boxes=%.1f",
                 perf_counter() - t0, tr_box[0]["box_vec"].shape[1], np.mean([len(it["rects_k"]) for it in va_box]))

    kf = KFold(5, shuffle=True, random_state=42)
    splits = list(kf.split(tr_box))

    # --- STAGE 0: 20-class Box Ridge + Multi-Kernel Nystrom ---
    oof_s0 = [None] * len(tr_box)
    with threadpool_limits(limits=min(workers, 24), user_api="blas"):
        for tr_i, va_i in splits:
            m0 = fit_stage0([tr_box[j] for j in tr_i])
            for j, pr in zip(va_i, pred_stage0([tr_box[j] for j in va_i], m0)):
                oof_s0[j] = pr
        m0_full = fit_stage0(tr_box)
        va_s0 = pred_stage0(va_box, m0_full)
    logging.info("Stage-0 done in %.1fs", perf_counter() - t0)

    # Build Stage-1 candidate features (using Stage-0 to select top K_ALT=4 classes per box!)
    tr_cands = [build_candidate_features(it, l_p, k_p, K_ALT, True) for it, (l_p, k_p) in zip(tr_box, oof_s0)]
    va_cands = [build_candidate_features(it, l_p, k_p, K_ALT, False) for it, (l_p, k_p) in zip(va_box, va_s0)]
    del tr_box, va_box
    logging.info("Built Stage-1 candidates in %.1fs: dim=%d", perf_counter() - t0, tr_cands[0]["x"].shape[1])

    # Check oracle recall on val!
    tot = hit = 0
    for it in va_cands:
        for cname, gbox, diff in truth_va[it["stem"]]:
            if diff:
                continue
            tot += 1
            ci = CLASSES.index(cname)
            hit += int(np.any((iou(it["rects"], gbox) >= .5) & (it["cls"] == ci)))
    logging.info("GRAND ORACLE RECALL (N=40, K_ALT=%d): %.2f%% (%d/%d)!!", 100 * hit / tot, hit, tot)

    # Evaluate Stage-0 alone!
    eval_preds(truth_va, decode_predictions(va_cands, [it["s0"] for it in va_cands], [it["rects"] for it in va_cands]),
               "VAL Stage0 Box-KernelRidge ONLY")

    # --- STAGE 1: Multi-Kernel Nystrom Ridge (M=4096) + Kernel Box Shift ---
    def fit_s1(idx_list):
        X = np.concatenate([tr_cands[j]["x"][tr_cands[j]["valid"]] for j in idx_list])
        Y = np.concatenate([tr_cands[j]["y"][tr_cands[j]["valid"]] for j in idx_list])
        D = np.concatenate([tr_cands[j]["delta"][tr_cands[j]["valid"]] for j in idx_list])
        C = np.concatenate([tr_cands[j]["cls"][tr_cands[j]["valid"]] for j in idx_list])
        kr = fit_nystrom(X, Y, Y[:, 1] >= .5, cls_arr=C, M=3584, alpha=45.0, seed=42)
        keep = Y[:, 2] > .22
        kr_sh = fit_nystrom(X[keep], D[keep], Y[keep, 2] >= .5, cls_arr=C[keep], M=2304, alpha=35.0,
                            seed=77, sample_weight=Y[keep, 2])
        return kr, kr_sh

    def pred_s1(items, kr, kr_sh):
        X = np.vstack([it["x"] for it in items])
        p = np.clip(pred_nystrom(X, kr) + .001, 1e-4, .99999)
        d = pred_nystrom(X, kr_sh)
        outs = []
        off = 0
        for it in items:
            nr = len(it["cls"])
            mv = adjust(it["rects"], d[off:off + nr], it["wh"])
            b1 = np.rint(.72 * mv + .28 * it["rects"]).astype(int)
            outs.append((p[off:off + nr], b1))
            off += nr
        return outs

    oof_s1 = [None] * len(tr_cands)
    with threadpool_limits(limits=min(workers, 24), user_api="blas"):
        for fi, (tr_i, va_i) in enumerate(splits):
            kr, kr_sh = fit_s1(tr_i)
            for j, pr in zip(va_i, pred_s1([tr_cands[j] for j in va_i], kr, kr_sh)):
                oof_s1[j] = pr
            logging.info("Stage-1 fold %d/5 done in %.1fs", fi + 1, perf_counter() - t0)
        kr_full, kr_sh_full = fit_s1(list(range(len(tr_cands))))
        va_s1 = pred_s1(va_cands, kr_full, kr_sh_full)

    def comb(p, a=0.36):
        return (p[:, 0] ** a) * (p[:, 1] ** (1. - a))

    eval_preds(truth_tr, decode_predictions(tr_cands, [comb(p, .35) for p, _ in oof_s1], [b for _, b in oof_s1]),
               "OOF GRAND Stage1 MultiKernel-KR")
    eval_preds(truth_va, decode_predictions(va_cands, [comb(p, .35) for p, _ in va_s1], [b for _, b in va_s1]),
               "VAL GRAND Stage1 MultiKernel-KR")

    # --- STAGE 2: Relational Cross-Box Context Reranking (KR + ET) ---
    tr_x2, tr_y2, tr_v2 = [], [], []
    for it, (p1, b1) in zip(tr_cands, oof_s1):
        rel = relational_features(it["rects"], it["cls"], p1, b1, it["wh"])
        # Keep relational + Stage-0 meta + key appearance features
        tr_x2.append(np.hstack((rel, it["x"][:, :190])).astype(np.float32))
        y2, v2, _ = iou_aligned_targets(b1, it["cls"], comb(p1, .35), it["ann"])
        tr_y2.append(y2)
        tr_v2.append(v2)

    va_x2 = []
    for it, (p1, b1) in zip(va_cands, va_s1):
        rel = relational_features(it["rects"], it["cls"], p1, b1, it["wh"])
        va_x2.append(np.hstack((rel, it["x"][:, :190])).astype(np.float32))
    logging.info("Stage-2 dim = %d", tr_x2[0].shape[1])

    oof_s2_kr = [None] * len(tr_cands)
    oof_s2_et = [None] * len(tr_cands)
    for fi, (tr_i, va_i) in enumerate(splits):
        X2 = np.concatenate([tr_x2[j][tr_v2[j]] for j in tr_i])
        Y2 = np.concatenate([tr_y2[j][tr_v2[j]] for j in tr_i])
        C2 = np.concatenate([tr_cands[j]["cls"][tr_v2[j]] for j in tr_i])
        with threadpool_limits(limits=min(workers, 24), user_api="blas"):
            m2_kr = fit_nystrom(X2, Y2, Y2[:, 1] >= .5, cls_arr=C2, M=3072, alpha=45.0, seed=99)
        m2_et = ExtraTreesRegressor(n_estimators=224, min_samples_leaf=10, max_features=.25,
                                    max_depth=20, random_state=42, n_jobs=workers).fit(X2, Y2)
        Xva = np.vstack([tr_x2[j] for j in va_i])
        with threadpool_limits(limits=min(workers, 24), user_api="blas"):
            pk = np.clip(pred_nystrom(Xva, m2_kr) + .001, 1e-4, .99999)
        pe = np.clip(m2_et.predict(Xva) + .001, 1e-4, .99999)
        off = 0
        for j in va_i:
            nr = len(tr_x2[j])
            oof_s2_kr[j] = pk[off:off + nr]
            oof_s2_et[j] = pe[off:off + nr]
            off += nr
        logging.info("Stage-2 fold %d/5 done in %.1fs", fi + 1, perf_counter() - t0)

    eval_preds(truth_tr, decode_predictions(tr_cands, [comb(p, .38) for p in oof_s2_kr], [b for _, b in oof_s1]), "OOF GRAND S2-KR only")
    eval_preds(truth_tr, decode_predictions(tr_cands, [comb(p, .38) for p in oof_s2_et], [b for _, b in oof_s1]), "OOF GRAND S2-ET only")
    eval_preds(truth_tr, decode_predictions(tr_cands, [comb(0.65 * a + 0.35 * b, .38) for a, b in zip(oof_s2_kr, oof_s2_et)], [b for _, b in oof_s1]), "OOF GRAND S2-KR+ET")

    # Full Stage-2 & VAL
    X2_all = np.concatenate([tr_x2[j][tr_v2[j]] for j in range(len(tr_cands))])
    Y2_all = np.concatenate([tr_y2[j][tr_v2[j]] for j in range(len(tr_cands))])
    C2_all = np.concatenate([tr_cands[j]["cls"][tr_v2[j]] for j in range(len(tr_cands))])
    with threadpool_limits(limits=min(workers, 24), user_api="blas"):
        m2_kr_full = fit_nystrom(X2_all, Y2_all, Y2_all[:, 1] >= .5, cls_arr=C2_all, M=3072, alpha=45.0, seed=99)
    m2_et_full = ExtraTreesRegressor(n_estimators=224, min_samples_leaf=10, max_features=.25,
                                     max_depth=20, random_state=42, n_jobs=workers).fit(X2_all, Y2_all)
    Xva2 = np.vstack(va_x2)
    with threadpool_limits(limits=min(workers, 24), user_api="blas"):
        pk_va = np.clip(pred_nystrom(Xva2, m2_kr_full) + .001, 1e-4, .99999)
    pe_va = np.clip(m2_et_full.predict(Xva2) + .001, 1e-4, .99999)

    va_s2_kr, va_s2_et, va_b1 = [], [], []
    off = 0
    for it, (_, b1) in zip(va_cands, va_s1):
        nr = len(it["cls"])
        va_s2_kr.append(pk_va[off:off + nr])
        va_s2_et.append(pe_va[off:off + nr])
        va_b1.append(b1)
        off += nr

    eval_preds(truth_va, decode_predictions(va_cands, [comb(p, .38) for p in va_s2_kr], va_b1), "VAL GRAND S2-KR only")
    eval_preds(truth_va, decode_predictions(va_cands, [comb(p, .38) for p in va_s2_et], va_b1), "VAL GRAND S2-ET only")
    rep_best = eval_preds(truth_va, decode_predictions(
        va_cands, [comb(0.65 * a + 0.35 * b, .38) for a, b in zip(va_s2_kr, va_s2_et)], va_b1),
        "VAL GRAND S2-KR+ET (top20)")
    eval_preds(truth_va, decode_predictions(
        va_cands, [comb(0.65 * a + 0.35 * b, .38) for a, b in zip(va_s2_kr, va_s2_et)], va_b1, top_n=40),
        "VAL GRAND S2-KR+ET (top40)")
    logging.info("GRAND Per-class AP (top20): %s", {k: round(v["ap"] * 100, 1) for k, v in rep_best["classes"].items()})

    # Save compact Stage-2 output for Stage-3 Cascade `shape_v2 + landmarks_v2` Refinement!
    out = Path("runs/exp/exp7c")
    out.mkdir(parents=True, exist_ok=True)
    save(out / "oof.npz", dict(
        names=np.array([it["stem"] for it in tr_cands]),
        sizes=np.array([len(it["cls"]) for it in tr_cands]),
        cls=np.concatenate([it["cls"] for it in tr_cands]),
        rects=np.vstack([it["rects"] for it in tr_cands]),
        b1=np.vstack([b for _, b in oof_s1]),
        p1=np.vstack([p for p, _ in oof_s1]),
        p2_kr=np.vstack(oof_s2_kr),
        p2_et=np.vstack(oof_s2_et),
    ))
    save(out / "val.npz", dict(
        names=np.array([it["stem"] for it in va_cands]),
        sizes=np.array([len(it["cls"]) for it in va_cands]),
        cls=np.concatenate([it["cls"] for it in va_cands]),
        rects=np.vstack([it["rects"] for it in va_cands]),
        b1=np.vstack(va_b1),
        p1=np.vstack([p for p, _ in va_s1]),
        p2_kr=np.vstack(va_s2_kr),
        p2_et=np.vstack(va_s2_et),
    ))
    logging.info("Total elapsed %.1fs", perf_counter() - t0)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with threadpool_limits(limits=1, user_api="blas"):
        main()
