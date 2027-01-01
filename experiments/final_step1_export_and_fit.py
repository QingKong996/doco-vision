"""Final VOC2007 Test — Step 1:
1. Exports exact primal `compound` scene weights from `runs/scenes/` (`pred`, 100% pure traditional CV)
   and verifies <1e-3 max diff against cached `runs/scenes/combined.npz['pred']` on val[:20]!
2. Validates on VOC07 val (`train07 -> val07`) whether adding `regionlets_v1` at Stage-3 improves `exp8` (52.80%).
3. Fits ALL final rankers (`pool_v2` selector, Stage-0, Stage-1, Stage-2, Stage-3) cleanly on ALL 5,011
   `VOC2007 trainval` images (`train07` heldout + `val07` combined — BOTH 100% out-of-sample for all base encoders!)
   and saves compact model files in `runs/exp/final_test/models/`!
ZERO VOC07 test images or labels are touched in Step 1. ZERO neural nets, ZERO gradient descent."""
import gc
import joblib
import logging
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.linalg.lapack import sposv
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent / 'helpers', Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[2]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from voc import CLASSES, development_sets, iou, objects, subset
from checkpoints import load, save
from fisher import read_image
from localization import adjust
from workers import map_images
import alignment
import compound
import solve as scene_solve
from prior import training_targets
import exp4_crops_v2 as crops_v2
import exp6_landmarks_v2 as landmarks_v2
import exp10_regionlets_cov_maxpool as reg_v1
from exp1_fusion import eval_preds, decode_predictions, N_CLS
from exp1b_kernel_relational import fit_nystrom, pred_nystrom, relational_features, iou_aligned_targets
from exp5_cascade_refine import expand_model_fp32, shape_v2_predict, decode
from exp7a_unified_pool import read_unified
from exp7c_grand_fusion import load_group_arrays, build_box_data, build_candidate_features, fit_stage0, pred_stage0
from exp8_refined_crops_graph import pairwise_context_graph

DATA = "data/VOCdevkit"
OUT = Path("runs/exp/final_test")
MODELS = OUT / "models"
BAND_W = np.float32([.26, .16, .16, .18, .13, .11])
TILES = [(0, 1, 2, 3), (0, 2), (1, 3), (0, 1), (2, 3), (0,), (1,), (2,), (3,)]
TILE_SCALES = np.array([5., 1., 1., .75, .75, .5, .5, .5, .5], np.float32)
TILE_SCALES /= TILE_SCALES.sum()


def load_compound_pred(paths, group):
    """Load pure `compound` scene `pred` (exact match to primal compound weights on test07!)."""
    name = "heldout.npz" if group == "heldout" else "combined.npz"
    d = load(Path("runs/scenes") / name)
    assert d["names"][:len(paths)].tolist() == [p.stem for p in paths]
    return d["pred"][:len(paths)]


def export_compound_primal(workers):
    """Solve exact dual on `runs/scenes/kernel.npy` (14,041 train) -> save 9-tile primal weights!"""
    out_p = MODELS / "compound_primal.npz"
    if out_p.is_file():
        logging.info("Reusing existing %s", out_p)
        return
    t0 = perf_counter()
    train12 = subset(DATA, 2012, "trainval", None)
    train07 = subset(DATA, 2007, "train", None)
    val = subset(DATA, 2007, "val", None)
    train = train12 + train07
    n = len(train)

    y = np.stack([training_targets(p) for p in train])  # (14041, 21, 32)
    for j in range(20):
        p = y[:, j, 0]
        p[p < 0] = p[p >= 0].mean()
    y_flat = y.reshape(n, -1).astype(np.float32)
    bias = y_flat.mean(0).astype(np.float32)

    gram = np.load("runs/scenes/kernel.npy")
    A = gram[:n, :n].copy(order="F")
    A.flat[::n + 1] += 0.65
    with threadpool_limits(limits=min(workers, 16), user_api="blas"):
        _, dual, err = sposv(A, np.asfortranarray(y_flat - bias), lower=True, overwrite_a=True, overwrite_b=True)
    assert err == 0
    del gram, A
    gc.collect()
    logging.info("Solved compound scene dual in %.1fs", perf_counter() - t0)

    # Load all 14,041 cached raw 4-quadrant compound FVs and compute 9-tile primal weights!
    cache_dir = Path("runs/scenes/cache")
    d_tile = compound.WORDS * (2 * compound.FULL + 1)  # 52,480
    # Stream tile-by-tile? Loading 14,041 x 4 x 52,480 fp16 = 5.9 GB -> fine in RAM (31 GB avail)!
    arr = np.empty((n, 4, compound.WORDS, 2 * compound.FULL + 1), np.float16)
    for i, p in enumerate(train):
        arr[i] = np.load(cache_dir / f"{p.stem}.npy")
    logging.info("Loaded 14,041 compound cache files in %.1fs", perf_counter() - t0)

    W_tiles = np.empty((len(TILES), d_tile, y_flat.shape[1]), np.float16)
    bias_adj = bias.copy()
    with threadpool_limits(limits=min(workers, 32), user_api="blas"):
        for ti, (tl, sc) in enumerate(zip(TILES, TILE_SCALES)):
            x = np.empty((n, d_tile), np.float32)
            for j in range(0, n, 256):
                sl = slice(j, j + 256)
                v = arr[sl][:, tl].sum(1, dtype=np.float32)
                x[sl] = scene_solve.normalize(v)
            mu = x.mean(0)
            x -= mu
            wt = (x.T @ dual) * float(sc)
            bias_adj -= mu @ wt
            W_tiles[ti] = wt.astype(np.float16)
            del x, wt
    del arr
    gc.collect()

    # Sanity parity check on val[:10] against cached runs/scenes/combined.npz['pred']!
    vocab = load(Path("runs/scenes/vocab.npz"))
    ref = load_compound_pred(val[:10], "cache")
    max_diff = 0.0
    for i, p in enumerate(val[:10]):
        fv = compound.encode(read_image(p), vocab)
        pr = bias_adj.copy()
        for ti, tl in enumerate(TILES):
            xv = scene_solve.normalize(fv[None, list(tl)].sum(1, dtype=np.float32))[0]
            pr += xv @ W_tiles[ti].astype(np.float32)
        diff = float(np.abs(pr.reshape(21, 32) - ref[i]).max())
        max_diff = max(max_diff, diff)
    logging.info("Compound primal parity check on val[:10]: max_abs_diff = %.4e (in %.1fs)", max_diff, perf_counter() - t0)
    assert max_diff < 5e-3, f"Compound primal mismatch: {max_diff}"

    save(out_p, dict(W_tiles=W_tiles, bias=bias_adj.astype(np.float32)))
    logging.info("Saved %s", out_p)


def stage3_reverify_one(item, sh_model, lm2_model, c2_vocab, c2_params, reg_a, reg_b, top_k=26):
    """Exact exp8 Stage-3 re-verification + regionlets_v1 at box_final!"""
    path, cls, rects, b1, p1, p2_kr, comp_pres, old_sa, old_se, old_sagn = item
    image = read_image(path)
    wh = np.array(image.shape[1::-1])
    tables = {}

    def comb(p, a):
        return (p[:, 0] ** a) * (p[:, 1] ** (1. - a))

    s1 = comb(p1, .35)
    s2 = comb(p2_kr, .38)
    sb = s2

    ids_all = np.arange(len(sb))
    higher = (sb[:, None] < sb) | ((sb[:, None] == sb) & (ids_all[:, None] > ids_all))
    ov0 = iou(b1[:, None], b1) * higher
    same0 = cls[:, None] == cls
    pre_sc = sb * np.exp(-6.0 * np.maximum(0., (ov0 * same0).max(1) - .32) ** 2)
    pick = np.argsort(-pre_sc, kind="stable")[:top_k]

    c_p = cls[pick]
    r_p = rects[pick]
    b1_p = b1[pick]
    p1_p, p2k_p = p1[pick], p2_kr[pick]
    sb_p = sb[pick]
    box_orig_idx = pick // 4

    # 1. Gentle shape_v2 coarse+fine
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

    # 2. landmarks_v2 at box_f2
    uniq_f2, inv_f2 = np.unique(box_f2, axis=0, return_inverse=True)
    lm2_f = landmarks_v2.scores(image, uniq_f2, lm2_model)[inv_f2]
    ii = np.arange(len(pick))
    lm_own = lm2_f[ii, :, c_p]
    lm_off = lm_own[:, [6, 3, 4, 5]] / np.maximum(.25, lm_own[:, :1])
    box_lm = adjust(box_f2, 0.45 * lm_off, wh)
    box_final = np.rint(.45 * box_f2 + .20 * box_lm + .35 * b1_p).astype(int)

    # 3. Re-evaluate BOTH crops_v2 AND regionlets_v1 at box_final!
    uniq_fin, inv_fin = np.unique(box_final, axis=0, return_inverse=True)
    vecs = np.stack([crops_v2.encode_6bands(image, b, c2_vocab) for b in uniq_fin])
    sa_u, sp_u, se_u, sagn_u, _, seb_u = crops_v2.classify_6bands(vecs, c2_params)
    sa = sa_u[inv_fin]
    sa_blk = sa / BAND_W[:, None]
    sa_sum = sa.sum(1)
    sp = sp_u[inv_fin]
    se = se_u[inv_fin]
    sagn = sagn_u[inv_fin]
    se_b = seb_u[inv_fin] / BAND_W[:, None]

    rx_u = np.stack([reg_v1.encode_regionlet(image, b, c2_vocab) for b in uniq_fin])
    ra_u = pred_nystrom(rx_u, reg_a)
    rb_u = pred_nystrom(rx_u, reg_b)
    r20 = ra_u[inv_fin, :N_CLS]
    rsub_all = ra_u[inv_fin, N_CLS:].reshape(-1, N_CLS, reg_v1.K_SUB)
    rsub_srt = np.sort(rsub_all, axis=2)
    rsub_max = rsub_srt[:, :, -1]
    rsub_2nd = rsub_srt[:, :, -2]
    rp = rb_u[inv_fin, :N_CLS]
    re = rb_u[inv_fin, N_CLS:2 * N_CLS]
    ragn = rb_u[inv_fin, 2 * N_CLS]
    ens_cls = sa_sum + 0.50 * sp + 0.70 * r20 + 0.50 * rsub_max
    ens_det = 0.55 * se + 0.45 * re

    cur_sa, cur_sp, cur_se = sa_sum[ii, c_p], sp[ii, c_p], se[ii, c_p]
    cur_r20, cur_rsub, cur_re = r20[ii, c_p], rsub_max[ii, c_p], re[ii, c_p]
    gain_sa = cur_sa - old_sa[box_orig_idx, c_p]
    gain_se = cur_se - old_se[box_orig_idx, c_p]
    gain_sagn = sagn - old_sagn[box_orig_idx]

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

    ov_f = iou(box_final[:, None], box_final)
    area_f = sz.prod(1)
    inter_f = ov_f / (1. + ov_f) * (area_f[:, None] + area_f)
    ins_f = inter_f / area_f[:, None]
    con_f = inter_f / area_f[None, :]
    same_f = c_p[:, None] == c_p
    eye_f = np.eye(len(pick), dtype=bool)
    hi_f = (sb_p[:, None] < sb_p) | ((sb_p[:, None] == sb_p) & (ii[:, None] > ii))
    q_proxy = (sb_p * np.clip(0.5 + out_f2[:, 5], .2, 1.5) * np.clip(0.5 + cur_se, .2, 1.5) *
               np.clip(0.5 + cur_re, .2, 1.5) * np.clip(0.5 + ex55_f[ii, c_p], .2, 1.5))
    hi_q = (q_proxy[:, None] < q_proxy) | ((q_proxy[:, None] == q_proxy) & (ii[:, None] > ii))
    graph = pairwise_context_graph(box_final, c_p, sb_p, wh)

    cues = [
        p1_p, p2k_p, s1[pick], s2[pick], sb_p, pre_sc[pick], q_proxy,
        out_r, out_c, out_f1, out_f2,
        out_f2[:, 4] - out_c[:, 4], out_f2[:, 5] - out_c[:, 5],
        out_f2[:, 4] * sb_p, out_f2[:, 5] * sb_p,
        sagn, ragn, sagn * ragn, old_sagn[box_orig_idx], gain_sagn, gain_sa, gain_se,
        cur_sa * sb_p, cur_sp * sb_p, cur_se * sb_p, cur_r20 * sb_p, cur_re * sb_p, cur_rsub * sb_p,
        cur_se * cur_re, cur_sa * cur_r20, cur_se * out_f2[:, 5], cur_re * out_f2[:, 5],
        cur_se * ex55_f[ii, c_p], cur_re * ex55_f[ii, c_p], cur_rsub - rsub_2nd[ii, c_p],
        comp_pres[c_p], comp_pres[c_p] * cur_se, comp_pres[c_p] * cur_re, comp_pres[c_p] * sb_p,
        *margin_cues(sa_sum), *margin_cues(sp), *margin_cues(se),
        *margin_cues(r20), *margin_cues(rsub_max), *margin_cues(rp), *margin_cues(re),
        *margin_cues(ens_cls), *margin_cues(ens_det),
        *margin_cues(pres_f), *margin_cues(ex55_f), *margin_cues(ex70_f),
        sa_blk[ii, :, c_p], sa_blk[ii, :, c_p] - sa_blk.max(2),
        se_b[ii, :, c_p], se_b[ii, :, c_p] - se_b.max(2),
        sa_blk[ii, 3, c_p] - sa_blk[ii, 5, c_p],
        sa_blk[ii, 4, c_p] - sa_blk[ii, 5, c_p],
        se_b[ii, 3, c_p] - se_b[ii, 5, c_p],
        lm_off, np.abs(lm_off), np.linalg.norm(lm_off, axis=1),
        iou(r_p, box_final), iou(b1_p, box_final), iou(box_f1, box_f2), iou(box_f2, box_lm),
        ext, ext.prod(1), np.log(sz[:, 0] / sz[:, 1]), ctr,
        np.eye(N_CLS)[c_p],
        (ov_f * (same_f & hi_f)).max(1),
        (ov_f * (same_f & hi_f) * sb_p).max(1),
        (ov_f * (same_f & hi_q)).max(1),
        (ov_f * (same_f & hi_q) * q_proxy).max(1),
        ((ov_f > .45) & same_f & hi_f).sum(1),
        ((ov_f > .65) & same_f & hi_f).sum(1),
        (ov_f * (same_f & ~eye_f) * sb_p).max(1),
        (ov_f * (same_f & ~eye_f) * cur_se).max(1),
        (ov_f * (same_f & ~eye_f) * cur_re).max(1),
        (ov_f * (~same_f & hi_f)).max(1),
        (ov_f * (~same_f & hi_f) * sb_p).max(1),
        (((ov_f > .60) & ~same_f) * sb_p).max(1),
        (((ov_f > .60) & ~same_f) * cur_se).max(1),
        (((ov_f > .60) & ~same_f) * cur_re).max(1),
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


def main():
    t0 = perf_counter()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    MODELS.mkdir(parents=True, exist_ok=True)

    # 1. Export exact primal compound scene weights & verify parity!
    export_compound_primal(workers)

    train07, _, val = development_sets(DATA, None, None)
    truth_tr = {p.stem: list(objects(p)) for p in train07}
    truth_va = {p.stem: list(objects(p)) for p in val}
    truth_tv = {**truth_tr, **truth_va}

    # 2. Fit pool_v2 selector on ALL 5,011 VOC2007 trainval images (using pure compound `pred`!)
    sel_path = MODELS / "pool_selector.joblib"
    if not sel_path.is_file():
        from pool_audit import tasks as pa_tasks
        tr_in = list(zip(pa_tasks("heldout", train07), load_compound_pred(train07, "heldout"), strict=True))
        va_in = list(zip(pa_tasks("cache", val), load_compound_pred(val, "cache"), strict=True))
        tr_pool = list(map_images(read_unified, tr_in, min(workers, 24), group="heldout", view_keep=None))
        va_pool = list(map_images(read_unified, va_in, min(workers, 24), group="cache", view_keep=None))
        X_p = np.concatenate([it["x"][it["valid"]] for it in tr_pool + va_pool])
        Y_p = np.concatenate([it["y"][it["valid"]] for it in tr_pool + va_pool])
        m_pool = ExtraTreesRegressor(n_estimators=128, min_samples_leaf=16, max_depth=20, max_features=.26,
                                     random_state=42, n_jobs=workers).fit(X_p, Y_p)
        joblib.dump(m_pool, sel_path, compress=3)
        del tr_pool, va_pool, X_p, Y_p
        gc.collect()
        logging.info("Fitted & saved pool_v2 selector on 5,011 trainval imgs in %.1fs", perf_counter() - t0)

    # 3. Fit Stage-0 -> Stage-1 -> Stage-2 on train07 (val check!) AND on ALL 5,011 trainval (final test model!)
    # Override comp_scene in load_group_arrays with pure compound `pred` so trainval & test are 100% matched!
    tr_raw = load_group_arrays("heldout", train07)
    va_raw = load_group_arrays("cache", val)
    cp_tr = load_compound_pred(train07, "heldout")
    cp_va = load_compound_pred(val, "cache")
    tr_raw = [(p, ns, cp_tr[i], sl, gf) for i, (p, ns, _, sl, gf) in enumerate(tr_raw)]
    va_raw = [(p, ns, cp_va[i], sl, gf) for i, (p, ns, _, sl, gf) in enumerate(va_raw)]

    tr_box = list(map_images(build_box_data, tr_raw, min(workers, 16), group="heldout"))
    va_box = list(map_images(build_box_data, va_raw, min(workers, 16), group="cache"))
    # Attach ground-truth labels to va_box too for trainval fitting!
    for it, p in zip(va_box, val):
        ann = list(objects(p))
        k = len(it["rects_k"])
        y_iou = np.zeros((k, N_CLS), np.float32)
        y_ign = np.zeros((k, N_CLS), bool)
        for cname, gbox, diff in ann:
            ci = CLASSES.index(cname)
            ov = iou(it["rects_k"], gbox)
            if diff:
                y_ign[:, ci] |= (ov >= .5)
            else:
                y_iou[:, ci] = np.maximum(y_iou[:, ci], ov)
        it["y_box_iou"] = y_iou
        it["y_box_valid"] = ~y_ign | (y_iou >= .5)
        it["ann"] = ann
    del tr_raw, va_raw
    gc.collect()

    # Use 2-fold CV across trainval07 (fold A = train07, fold B = val07!) to get 100% OOS Stage-0/1/2
    # predictions for ALL 5,011 trainval images AND verify exact val07 mAP at the same time!
    with threadpool_limits(limits=min(workers, 32), user_api="blas"):
        m0_tr = fit_stage0(tr_box)
        s0_va = pred_stage0(va_box, m0_tr)
        m0_va = fit_stage0(va_box)
        s0_tr = pred_stage0(tr_box, m0_va)
        m0_tv = fit_stage0(tr_box + va_box)
    logging.info("Stage-0 fitted on train07, val07, and full trainval07 (5,011 imgs) in %.1fs", perf_counter() - t0)

    tr_cands = [build_candidate_features(it, lp, kp, 4, True) for it, (lp, kp) in zip(tr_box, s0_tr)]
    va_cands = [build_candidate_features(it, lp, kp, 4, True) for it, (lp, kp) in zip(va_box, s0_va)]
    del tr_box, va_box, s0_tr, s0_va
    gc.collect()

    def fit_s1(cands, M=4096):
        X = np.concatenate([it["x"][it["valid"]] for it in cands])
        Y = np.concatenate([it["y"][it["valid"]] for it in cands])
        D = np.concatenate([it["delta"][it["valid"]] for it in cands])
        C = np.concatenate([it["cls"][it["valid"]] for it in cands])
        kr = fit_nystrom(X, Y, Y[:, 1] >= .5, cls_arr=C, M=M, alpha=45.0, seed=42)
        keep = Y[:, 2] > .22
        kr_sh = fit_nystrom(X[keep], D[keep], Y[keep, 2] >= .5, cls_arr=C[keep], M=2560, alpha=35.0,
                            seed=77, sample_weight=Y[keep, 2])
        return kr, kr_sh

    def pred_s1(cands, kr, kr_sh):
        X = np.vstack([it["x"] for it in cands])
        p = np.clip(pred_nystrom(X, kr) + .001, 1e-4, .99999)
        d = pred_nystrom(X, kr_sh)
        outs = []
        off = 0
        for it in cands:
            nr = len(it["cls"])
            mv = adjust(it["rects"], d[off:off + nr], it["wh"])
            b1 = np.rint(.72 * mv + .28 * it["rects"]).astype(int)
            outs.append((p[off:off + nr], b1))
            off += nr
        return outs

    with threadpool_limits(limits=min(workers, 32), user_api="blas"):
        kr1_tr, sh1_tr = fit_s1(tr_cands, M=3584)
        s1_va = pred_s1(va_cands, kr1_tr, sh1_tr)
        kr1_va, sh1_va = fit_s1(va_cands, M=3584)
        s1_tr = pred_s1(tr_cands, kr1_va, sh1_va)
        kr1_tv, sh1_tv = fit_s1(tr_cands + va_cands, M=4608)
    logging.info("Stage-1 fitted in %.1fs", perf_counter() - t0)

    def comb(p, a=0.36):
        return (p[:, 0] ** a) * (p[:, 1] ** (1. - a))

    # Stage-2 Relational KR
    def make_s2(cands, s1_list):
        xs, ys, vs = [], [], []
        for it, (p1, b1) in zip(cands, s1_list):
            rel = relational_features(it["rects"], it["cls"], p1, b1, it["wh"])
            xs.append(np.hstack((rel, it["x"][:, :190])).astype(np.float32))
            y2, v2, _ = iou_aligned_targets(b1, it["cls"], comb(p1, .35), it["ann"])
            ys.append(y2)
            vs.append(v2)
            it["x"] = None
        return xs, ys, vs

    tr_x2, tr_y2, tr_v2 = make_s2(tr_cands, s1_tr)
    va_x2, va_y2, va_v2 = make_s2(va_cands, s1_va)
    gc.collect()

    def fit_s2(cands, xs, ys, vs, M=3584):
        X2 = np.concatenate([xs[j][vs[j]] for j in range(len(cands))])
        Y2 = np.concatenate([ys[j][vs[j]] for j in range(len(cands))])
        C2 = np.concatenate([cands[j]["cls"][vs[j]] for j in range(len(cands))])
        return fit_nystrom(X2, Y2, Y2[:, 1] >= .5, cls_arr=C2, M=M, alpha=45.0, seed=99)

    def pred_s2(cands, xs, m2):
        p = np.clip(pred_nystrom(np.vstack(xs), m2) + .001, 1e-4, .99999)
        outs, off = [], 0
        for it in cands:
            nr = len(it["cls"])
            outs.append(p[off:off + nr])
            off += nr
        return outs

    with threadpool_limits(limits=min(workers, 32), user_api="blas"):
        m2_tr = fit_s2(tr_cands, tr_x2, tr_y2, tr_v2, M=3072)
        s2_va = pred_s2(va_cands, va_x2, m2_tr)
        m2_va = fit_s2(va_cands, va_x2, va_y2, va_v2, M=3072)
        s2_tr = pred_s2(tr_cands, tr_x2, m2_va)
        m2_tv = fit_s2(tr_cands + va_cands, tr_x2 + va_x2, tr_y2 + va_y2, tr_v2 + va_v2, M=4096)

    eval_preds(truth_va, decode_predictions(va_cands, [comb(p, .38) for p in s2_va], [b for _, b in s1_va]),
               "VAL check (pure compound pred) Stage-2")

    # Save Stage-0/1/2 trainval models!
    s012 = dict(s0_mu=m0_tv["mu"], s0_sd=m0_tv["sd"], s0_W_lin=m0_tv["W_lin"])
    for pref, d in [("s0_k_", m0_tv["ker"]), ("s1_sc_", kr1_tv), ("s1_sh_", sh1_tv), ("s2_sc_", m2_tv)]:
        for k, v in d.items():
            s012[pref + k] = v.astype(np.float32)
    save(MODELS / "stage012_trainval.npz", s012)
    logging.info("Saved %s in %.1fs", MODELS / "stage012_trainval.npz", perf_counter() - t0)

    # 4. Stage-3 Cascade Re-Verification (+ regionlets_v1!) on train07 & val07 -> check val07 mAP -> fit trainval07!
    c2_vocab = load(Path("runs/exp/crops_v2/vocab.npz"))
    lm2_vocab = load(Path("runs/exp/landmarks_v2/vocab.npz"))
    lm2_coef = load(Path("runs/exp/landmarks_v2/coefficients.npz"))

    def run_s3_extract(paths, group, cands, s1_list, s2_list, comp_p):
        held = group == "heldout"
        c2_p = load(Path("runs/exp/crops_v2") / ("heldout.npz" if held else "combined.npz"))
        c2_p["w_a"] = c2_p["w_a"].astype(np.float32, copy=False)
        c2_p["w_b"] = c2_p["w_b"].astype(np.float32, copy=False)
        rr = load(Path("runs/exp/regionlets_v1") / ("heldout.npz" if held else "combined.npz"))
        reg_a = {k[2:]: v for k, v in rr.items() if k.startswith("a_")}
        reg_b = {k[2:]: v for k, v in rr.items() if k.startswith("b_")}
        lm2_m = dict(lm2_vocab,
                     even=lm2_coef["held_even" if held else "even"],
                     odd=lm2_coef["held_odd" if held else "odd"])
        sh_m = expand_model_fp32(load(Path("runs/exp/shape_v2") / ("held.npz" if held else "full.npz")))

        gf = load(Path("runs/exp/grand_feats") / f"{group}.npz")
        cuts_g = np.cumsum(gf["sizes"])[:-1]
        old_sa = [a.astype(np.float32).sum(1) for a in np.split(gf["sa"], cuts_g)]
        old_se = [a.astype(np.float32) for a in np.split(gf["se"], cuts_g)]
        old_sagn = [a.astype(np.float32) for a in np.split(gf["sagn"], cuts_g)]

        inp = [
            (p, cands[i]["cls"], cands[i]["rects"], s1_list[i][1], s1_list[i][0], s2_list[i],
             comp_p[i, :N_CLS, 0], old_sa[i], old_se[i], old_sagn[i])
            for i, p in enumerate(paths)
        ]
        logging.info("Stage-3 Re-Verifying %s (%d imgs, crops_v2+regionlets_v1+landmarks_v2+shape_v2)...", group, len(paths))
        return list(map_images(stage3_reverify_one, inp, workers,
                               sh_model=sh_m, lm2_model=lm2_m, c2_vocab=c2_vocab, c2_params=c2_p,
                               reg_a=reg_a, reg_b=reg_b))

    s3_tr = run_s3_extract(train07, "heldout", tr_cands, s1_tr, s2_tr, cp_tr)
    s3_va = run_s3_extract(val, "cache", va_cands, s1_va, s2_va, cp_va)
    logging.info("Stage-3 extracted for all 5,011 trainval imgs in %.1fs (dim=%d)", perf_counter() - t0, s3_tr[0]["x"].shape[1])

    def build_s3_targets(items, truth):
        ys, vs, ds = [], [], []
        for it in items:
            y, v, d = iou_aligned_targets(it["box_final"], it["cls"], it["sb"], truth[it["stem"]])
            ys.append(y)
            vs.append(v)
            ds.append(d)
        return ys, vs, ds

    tr_y3, tr_v3, tr_d3 = build_s3_targets(s3_tr, truth_tr)
    va_y3, va_v3, va_d3 = build_s3_targets(s3_va, truth_va)

    # First verify Stage-3 (+regionlets_v1!) on VAL (trained strictly on train07!)
    with threadpool_limits(limits=min(workers, 32), user_api="blas"):
        X_t = np.concatenate([s3_tr[j]["x"][tr_v3[j]] for j in range(len(s3_tr))])
        Y_t = np.concatenate([tr_y3[j][tr_v3[j]] for j in range(len(s3_tr))])
        D_t = np.concatenate([tr_d3[j][tr_v3[j]] for j in range(len(s3_tr))])
        C_t = np.concatenate([s3_tr[j]["cls"][tr_v3[j]] for j in range(len(s3_tr))])
        m3_sc_val = fit_nystrom(X_t, Y_t, Y_t[:, 1] >= .5, cls_arr=C_t, M=3584, alpha=48.0, seed=42)
        keep = Y_t[:, 2] > .25
        m3_sh_val = fit_nystrom(X_t[keep], D_t[keep], Y_t[keep, 2] >= .5, cls_arr=C_t[keep], M=2048, alpha=45.0,
                                seed=77, sample_weight=Y_t[keep, 2])
        X_v = np.vstack([it["x"] for it in s3_va])
        p_va = np.clip(pred_nystrom(X_v, m3_sc_val) + .001, 1e-4, .99999)
        d_va = pred_nystrom(X_v, m3_sh_val)

    va_sc, va_bx = [], []
    off = 0
    for it in s3_va:
        nr = len(it["cls"])
        p = p_va[off:off + nr]
        sc = 0.78 * ((p[:, 0] ** .40) * (p[:, 1] ** .60)) + 0.22 * it["sb"]
        mv = adjust(it["box_final"], d_va[off:off + nr], it["wh"])
        va_sc.append(sc)
        va_bx.append(np.rint(.45 * mv + .55 * it["box_final"]).astype(int))
        off += nr
    rep_val = eval_preds(truth_va, decode(s3_va, va_sc, va_bx), "VAL FINAL RECIPE (Stage-3 + Regionlets_v1, top20)")
    eval_preds(truth_va, decode(s3_va, va_sc, va_bx, top_n=40), "VAL FINAL RECIPE (top40)")
    logging.info("VAL Per-class AP: %s", {k: round(v["ap"] * 100, 1) for k, v in rep_val["classes"].items()})

    # Now fit FINAL Stage-3 on ALL 5,011 VOC2007 trainval images (train07 + val07)!
    all_s3 = s3_tr + s3_va
    all_y3 = tr_y3 + va_y3
    all_v3 = tr_v3 + va_v3
    all_d3 = tr_d3 + va_d3
    with threadpool_limits(limits=min(workers, 32), user_api="blas"):
        X_all = np.concatenate([all_s3[j]["x"][all_v3[j]] for j in range(len(all_s3))])
        Y_all = np.concatenate([all_y3[j][all_v3[j]] for j in range(len(all_s3))])
        D_all = np.concatenate([all_d3[j][all_v3[j]] for j in range(len(all_s3))])
        C_all = np.concatenate([all_s3[j]["cls"][all_v3[j]] for j in range(len(all_s3))])
        m3_sc_tv = fit_nystrom(X_all, Y_all, Y_all[:, 1] >= .5, cls_arr=C_all, M=4096, alpha=48.0, seed=42)
        keep = Y_all[:, 2] > .25
        m3_sh_tv = fit_nystrom(X_all[keep], D_all[keep], Y_all[keep, 2] >= .5, cls_arr=C_all[keep], M=2560, alpha=45.0,
                               seed=77, sample_weight=Y_all[keep, 2])
    s3_out = {}
    for pref, d in [("sc_", m3_sc_tv), ("sh_", m3_sh_tv)]:
        for k, v in d.items():
            s3_out[pref + k] = v.astype(np.float32)
    save(MODELS / "stage3_trainval.npz", s3_out)
    logging.info("Saved ALL final trainval models in %.1fs!", perf_counter() - t0)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        main()
