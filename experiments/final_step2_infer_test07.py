"""Final VOC2007 Test — Step 2 (100% Pure Traditional CV, Raw-Image End-to-End Inference on ALL 4,952 VOC2007 Test Images!):
Runs the exact `trainval07`-fitted pure-traditional-CV pipeline (ZERO neural nets, ZERO gradient descent):
  1. Compound Scene primal predictions (pre-pass ~60s on all 4,952 test images)
  2. Per-image raw pixel inference (chunked with 500-image checkpoints):
       11-views fast + 1-view strong (0.9) -> landmarks_v1 -> pool_v2 selector (N=40)
       -> 6 visual encoders (crops_v2 + landmarks_v2 + adaptive + parts + templates + scenes)
       -> Stage-0 -> Stage-1 -> Stage-2 Multi-Kernel Nystrom Ridge
       -> Stage-3 Cascade Re-Verification (shape_v2 + crops_v2 + regionlets_v1 + landmarks_v2 + Pairwise Graph)
  3. ONE single official VOC2007 11-point AP50 evaluation via `evaluate.evaluate` on all 4,952 VOC2007 test images!"""
import gc
import joblib
import json
import logging
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent / 'helpers', Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[2]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from voc import CLASSES, iou, objects
from checkpoints import load, save
from evaluate import evaluate
from fisher import read_image
from localization import adjust
from workers import map_images
import adaptive
import alignment
import compound
import context
import diversity
import landmarks
import layout
import localization
import panels
import parts
import solve as scene_solve
import templates
import views
import exp4_crops_v2 as crops_v2
import exp6_landmarks_v2 as landmarks_v2
import exp10_regionlets_cov_maxpool as reg_v1
from exp1_fusion import N_CLS
from exp1b_kernel_relational import pred_nystrom, relational_features
from exp2_shortlist import choose_diverse
from exp5_cascade_refine import expand_model_fp32, shape_v2_predict, decode
from exp8_refined_crops_graph import pairwise_context_graph
from final_step1_export_and_fit import TILES, BAND_W

TEST_ROOT = Path("data/VOCtest/VOCdevkit/VOC2007")
OUT = Path("runs/exp/final_test")
MODELS = OUT / "models"
CHUNKS = OUT / "chunks"


def encode_compound_one(path, vocab):
    return compound.encode(read_image(path), vocab).astype(np.float16)


def precompute_test_compound_scenes(test_paths, workers):
    cache_p = OUT / "test07_compound.npz"
    if cache_p.is_file():
        d = load(cache_p)
        if d["names"].tolist() == [p.stem for p in test_paths]:
            logging.info("Reusing existing %s (%d imgs)", cache_p, len(test_paths))
            return d["pred"]

    t0 = perf_counter()
    vocab = load(Path("runs/scenes/vocab.npz"))
    primal = load(MODELS / "compound_primal.npz")
    W_tiles = primal["W_tiles"]  # (9, 52480, 672) fp16
    bias = primal["bias"]        # (672,) fp32

    preds = np.empty((len(test_paths), 21, 32), np.float32)
    buf = []
    off = 0

    def flush(b_list, start):
        if not b_list:
            return
        arr = np.stack(b_list)  # (B, 4, 256, 205) fp16
        nb = len(arr)
        out = np.broadcast_to(bias, (nb, len(bias))).copy()
        with threadpool_limits(limits=min(workers, 32), user_api="blas"):
            for ti, tl in enumerate(TILES):
                v = arr[:, tl].sum(1, dtype=np.float32)
                xv = scene_solve.normalize(v)
                out += xv @ W_tiles[ti].astype(np.float32)
        preds[start:start + nb] = out.reshape(nb, 21, 32)
        b_list.clear()

    logging.info("Pre-pass: Computing exact primal compound scenes for %d test images (%d workers)...",
                 len(test_paths), workers)
    for i, fv in enumerate(map_images(encode_compound_one, test_paths, workers, vocab=vocab), 1):
        buf.append(fv)
        if len(buf) >= 256:
            flush(buf, off)
            off += 256
        if i % 1000 == 0 or i == len(test_paths):
            logging.info("  compound scenes %d/%d in %.1fs", i, len(test_paths), perf_counter() - t0)
    flush(buf, off)
    save(cache_p, dict(names=np.array([p.stem for p in test_paths]), pred=preds))
    logging.info("Saved %s in %.1fs", cache_p, perf_counter() - t0)
    return preds


def load_worker_bundle():
    """Load ONLY the exact needed keys into a lean worker bundle (~520 MB/worker)."""
    vm_raw = load(Path("runs/views-full/model.npz"))
    views_model = {k: v for k, v in vm_raw.items() if not k.startswith(("crop_", "view_"))}
    del vm_raw

    sp_raw = load(Path("runs/separate-parts/model.npz"))
    sp_model = {k: v for k, v in sp_raw.items()
                if not k.startswith(("crop_", "final_", "curve_", "pair_"))}
    del sp_raw

    sp_cache, = [p for p in Path("runs/separate-parts/.cache").glob("*") if (p / "adaptive.npz").is_file()]
    ad = load(sp_cache / "adaptive.npz")
    ad_model = {k: v for k, v in ad.items() if k.startswith("adaptive_")}
    tm = load(sp_cache / "templates.npz")
    tm_model = dict(template_weights=tm["template_weights"], template_bias=tm["template_bias"])
    pt = load(sp_cache / "parts.npz")
    pt_model = {k: v for k, v in pt.items() if k.startswith("part_vocab_") or k in ("part_weights", "part_bias")}

    lm1_vocab = load(Path("runs/landmark-grid/vocab.npz"))
    lm1_coef = load(Path("runs/landmark-grid/coefficients.npz"))
    lm1_model = dict(lm1_vocab, even=lm1_coef["even"], odd=lm1_coef["odd"])

    lm2_vocab = load(Path("runs/exp/landmarks_v2/vocab.npz"))
    lm2_coef = load(Path("runs/exp/landmarks_v2/coefficients.npz"))
    lm2_model = dict(lm2_vocab, even=lm2_coef["even"], odd=lm2_coef["odd"])

    c2_vocab = load(Path("runs/exp/crops_v2/vocab.npz"))
    c2_params = load(Path("runs/exp/crops_v2/combined.npz"))
    c2_params["w_a"] = c2_params["w_a"].astype(np.float32, copy=False)
    c2_params["w_b"] = c2_params["w_b"].astype(np.float32, copy=False)

    rr = load(Path("runs/exp/regionlets_v1/combined.npz"))
    reg_a = {k[2:]: v for k, v in rr.items() if k.startswith("a_")}
    reg_b = {k[2:]: v for k, v in rr.items() if k.startswith("b_")}

    sh_model = expand_model_fp32(load(Path("runs/exp/shape_v2/full.npz")))
    pool_sel = joblib.load(MODELS / "pool_selector.joblib")
    pool_sel.n_jobs = 1

    s012_raw = load(MODELS / "stage012_trainval.npz")
    s0 = dict(mu=s012_raw["s0_mu"], sd=s012_raw["s0_sd"], W_lin=s012_raw["s0_W_lin"],
              ker={k[5:]: v for k, v in s012_raw.items() if k.startswith("s0_k_")})
    s1_sc = {k[6:]: v for k, v in s012_raw.items() if k.startswith("s1_sc_")}
    s1_sh = {k[6:]: v for k, v in s012_raw.items() if k.startswith("s1_sh_")}
    s2_sc = {k[6:]: v for k, v in s012_raw.items() if k.startswith("s2_sc_")}

    s3_raw = load(MODELS / "stage3_trainval.npz")
    s3_sc = {k[3:]: v for k, v in s3_raw.items() if k.startswith("sc_")}
    s3_sh = {k[3:]: v for k, v in s3_raw.items() if k.startswith("sh_")}

    return dict(
        views=views_model, sp=sp_model, ad=ad_model, tm=tm_model, pt=pt_model,
        lm1=lm1_model, lm2=lm2_model, c2_vocab=c2_vocab, c2_params=c2_params,
        reg_a=reg_a, reg_b=reg_b, sh=sh_model, pool_sel=pool_sel,
        s0=s0, s1_sc=s1_sc, s1_sh=s1_sh, s2_sc=s2_sc, s3_sc=s3_sc, s3_sh=s3_sh,
    )


def infer_one_image(item, bundle):
    """Complete raw-image end-to-end pure-traditional-CV inference on ONE image!"""
    t0 = perf_counter()
    path, comp_scene = item
    image = read_image(path)
    wh = np.array(image.shape[1::-1])
    tables = {}

    # --- 1. Native Scene + 11-Views Fast + 1-View Strong (0.9) Proposals ---
    nat_scene = context.predict(image, bundle["views"])
    b_mv, c_mv, s_mv, v_mv, d_mv = views.collect(image, bundle["views"], nat_scene, 11, tables)

    sp_scene = context.predict(image, bundle["sp"])
    moved, s_lbl, s_pr, _, _ = localization.windows(image, bundle["sp"], tables, sp_scene, rerank=True)
    sb_all, ss_all, *_ = alignment.align(image, moved, s_lbl, s_pr, bundle["sp"], tables)
    v_ord = np.argsort(-ss_all, kind="stable")[:40]
    vb, vc, vs = sb_all[v_ord], s_lbl[v_ord], ss_all[v_ord]
    vv = np.full(len(vb), 11, v_mv.dtype)
    vd = np.ones(len(vb), d_mv.dtype)

    # --- 2. Unified Pool v2 Shortlist Selection (exact exp7a features!) ---
    B = np.vstack((b_mv, vb))
    C = np.r_[c_mv, vc]
    S = np.r_[s_mv, vs]
    V = np.r_[v_mv, vv]
    D = np.r_[d_mv, vd]
    is_strong = V == 11

    ov = iou(B[:, None], B)
    same = C[:, None] == C
    whole = (V < 2) | is_strong
    weight = S * np.where(whole, 1., np.clip(.4 + 3. * D, .25, 1.))
    near = (ov > .42) & same
    supp_views = np.column_stack([((V == i) * near * weight).max(1) for i in range(12)])
    primary = supp_views[:, :2].mean(1)
    strong_sup = supp_views[:, 11]
    crop_top2 = np.sort(supp_views[:, 2:11], axis=1)[:, -2:].T[::-1]
    first, second = crop_top2[0], crop_top2[1]
    rel_area = (B[:, 2:] - B[:, :2]).prod(1) / np.prod(wh)
    trust = np.where(whole, 1., np.minimum(1., .76 + .5 * np.sqrt(.02 / np.maximum(rel_area, 1e-5))))
    z = .38 * weight * trust + .20 * primary + .22 * strong_sup + .13 * first + .07 * second + .001 * S
    agree = ov * ((ov > .46) & same) * (weight ** 1.6) * np.where(is_strong, 1.4, 1.0)[None, :]
    vote = agree @ B / np.maximum(1e-9, agree.sum(1)[:, None])
    coords = np.rint(np.where(is_strong[:, None], .70 * B + .30 * vote, .58 * B + .42 * vote)).astype(int)

    x_base = diversity.cues(B, C, S, V, D, wh, z, vote, nat_scene)

    # landmarks_v1 on raw multi-view boxes b_mv -> mapped onto B (exact match to exp7a!)
    uniq_mv, inv_mv = np.unique(b_mv, axis=0, return_inverse=True)
    lm1_sc = landmarks.scores(image, uniq_mv, bundle["lm1"])[inv_mv]
    post0, exact0 = lm1_sc[:, 0], lm1_sc[:, 1]
    ov_lm = iou(B[:, None], b_mv)
    best_lm_idx = ov_lm.argmax(1)
    best_lm_ov = ov_lm[np.arange(len(B)), best_lm_idx]
    post = post0[best_lm_idx] * np.clip(best_lm_ov / .6, 0., 1.)[:, None]
    exact = exact0[best_lm_idx] * np.clip(best_lm_ov / .6, 0., 1.)[:, None]

    ii_b = np.arange(len(B))
    comp_pres = comp_scene[:N_CLS, 0]
    nat_pres = nat_scene[:N_CLS]
    bld_pres = .45 * nat_pres + .55 * comp_pres
    own_p, max_p = post[ii_b, C], post.max(1)
    own_e, max_e = exact[ii_b, C], exact.max(1)
    lm_sc = np.maximum(0., post) * np.maximum(.05, bld_pres[None, :])
    ex_sc = np.maximum(0., exact) * np.maximum(.05, bld_pres[None, :])

    ov_c = iou(coords[:, None], coords)
    other_v = V[:, None] != V
    strong_agree = (ov_c[:, is_strong] * (C[:, None] == C[is_strong]) * S[is_strong]).max(1)
    strong_agn = (ov_c[:, is_strong] * S[is_strong]).max(1)
    mv_agree = (ov_c[:, ~is_strong] * (C[:, None] == C[~is_strong]) * S[~is_strong]).max(1)
    mv_agn = (ov_c[:, ~is_strong] * S[~is_strong]).max(1)

    extra_p = np.column_stack((
        is_strong.astype(np.float32), strong_sup, primary, first, second,
        strong_agree, strong_agn, mv_agree, mv_agn,
        strong_agree * mv_agree, strong_agn * mv_agn,
        best_lm_ov, own_p, max_p, own_p - max_p, own_e, max_e, own_e - max_e,
        lm_sc[ii_b, C], lm_sc.max(1), ex_sc[ii_b, C], ex_sc.max(1),
        comp_pres[C], comp_pres[C] - nat_pres[C],
        own_e * z, max_e * z, S * strong_sup,
        (ov_c * other_v * max_e[None, :]).max(1),
        (ov_c * other_v * own_e[None, :]).max(1),
    )).astype(np.float32)
    x_pool = np.hstack((x_base, extra_p))
    pr_pool = bundle["pool_sel"].predict(x_pool)
    a_p, h_p, q_p, r_p_p = pr_pool.T
    blended_p = (.23 * h_p + .65 * a_p + .12 * q_p + .001) ** .82 * z ** .18
    area_p = (coords[:, 2:] - coords[:, :2]).prod(1)
    order = choose_diverse(coords, C, blended_p, area_p, wh, 40, mode="agn_tight", small_boost=0.10)

    rects_k = coords[order]
    k = len(rects_k)
    seed_c = C[order].astype(int)
    sl_score = S[order].astype(np.float32)
    sl_view = V[order].astype(np.int16)
    sl_z = z[order].astype(np.float32)
    sl_pr = pr_pool[order].astype(np.float32)

    # --- 3. 6 Visual Encoders on all N=40 shortlisted boxes ---
    uniq_k, inv_k = np.unique(rects_k, axis=0, return_inverse=True)
    vecs_k = np.stack([crops_v2.encode_6bands(image, bx, bundle["c2_vocab"]) for bx in uniq_k])
    sa_u, sp_u, se_u, sagn_u, spb_u, seb_u = crops_v2.classify_6bands(vecs_k, bundle["c2_params"])
    sa, sp, se, sagn, sp_b_raw, se_b_raw = (
        sa_u[inv_k], sp_u[inv_k], se_u[inv_k], sagn_u[inv_k], spb_u[inv_k], seb_u[inv_k]
    )
    sa_blk = sa / BAND_W[:, None]
    sa_sum = sa.sum(1)
    sp_b = sp_b_raw / BAND_W[:, None]
    se_b = se_b_raw / BAND_W[:, None]

    lm2 = landmarks_v2.scores(image, uniq_k, bundle["lm2"])[inv_k]
    lm_p, lm_e55, lm_e70 = lm2[:, 0], lm2[:, 1], lm2[:, 2]
    adap = adaptive.score(image, uniq_k, bundle["ad"])[inv_k]
    tmpl = templates.score_regions(image, uniq_k, bundle["tm"], tables)[inv_k]
    grid_k = templates.grids(image, uniq_k, tables=tables)
    part = parts.scores(grid_k, uniq_k, bundle["pt"])[inv_k]

    # --- 4. Stage-0 -> Stage-1 -> Stage-2 (EXACT match to exp7c_grand_fusion.py!) ---
    conf_all = S * np.where(whole, 1., np.clip(.38 + 3.15 * D, .3, 1.))
    ov_all = iou(rects_k[:, None], B)
    same_all = C == np.arange(N_CLS)[:, None]

    def ev(w):
        return (w[:, None, :] * same_all).max(2)

    direct = ev((ov_all > .45) * conf_all)
    near_t = ev(ov_all * S)
    full_v = ev(ov_all * S * (V < 2))
    strong_v = ev(ov_all * S * is_strong)
    strong_dir = ev((ov_all > .45) * S * is_strong)
    crop_v = ev(ov_all * conf_all * ~whole)
    support = .28 * direct + .18 * near_t + .15 * full_v + .24 * strong_v + .15 * crop_v

    bld_p7c = .40 * nat_pres + .60 * comp_pres
    img_sa, img_se, img_lm, img_ad, img_pt, img_sup = (
        sa_sum.max(0), se.max(0), lm_e55.max(0), adap.max(0), part.max(0), support.max(0)
    )
    sz_k = rects_k[:, 2:] - rects_k[:, :2]
    ext_k = sz_k / wh
    ctr_k = (rects_k[:, :2] + .5 * sz_k) / wh
    geom_k = np.column_stack((
        ext_k, ext_k.prod(1), np.log(sz_k[:, 0] / sz_k[:, 1]).clip(-2.5, 2.5),
        ctr_k, np.abs(ctr_k - .5), sagn, sl_z, sl_score, (sl_view == 11).astype(np.float32), sl_pr,
    ))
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

    s0_m = bundle["s0"]
    Xn0 = np.arcsinh(((box_vec - s0_m["mu"]) / s0_m["sd"]) * 0.7) * 1.4
    lin0 = (Xn0 @ s0_m["W_lin"][:-1] + s0_m["W_lin"][-1]).reshape(-1, 4, N_CLS)
    ker0 = pred_nystrom(box_vec, s0_m["ker"]).reshape(-1, 4, N_CLS)

    # Candidate features (exact copy of exp7c build_candidate_features!)
    s0_blend = 0.30 * lin0[:, 0] + 0.70 * ker0[:, 0] + 0.35 * ker0[:, 1]
    alt = s0_blend.copy()
    alt[np.arange(k), seed_c] = -1e9
    others = np.argsort(-alt, axis=1, kind="stable")[:, :3]
    cls = np.column_stack((seed_c, others)).ravel()
    row = np.repeat(np.arange(k), 4)
    rects = rects_k[row]
    orig_cls = seed_c[row]
    size = rects[:, 2:] - rects[:, :2]
    extent = size / wh
    center = (rects[:, :2] + .5 * size) / wh
    p_nat, p_cmp, p_bld = nat_pres[cls], comp_pres[cls], bld_p7c[cls]

    cues1 = [
        sl_z[row], sl_score[row], sl_view[row], (sl_view[row] == 11).astype(np.float32),
        sl_pr[row], sagn[row], row, (cls == orig_cls).astype(np.float32),
        extent, extent.prod(1), np.log(size[:, 0] / size[:, 1]), center, np.abs(center - .5),
        rects / np.tile(wh, 2),
        p_bld, p_bld - bld_p7c[orig_cls], p_bld - bld_p7c.max(),
        p_nat, p_cmp, p_cmp - p_nat, p_cmp - comp_pres.max(),
        img_sa[cls], img_se[cls], img_lm[cls], img_ad[cls], img_pt[cls], img_sup[cls],
        np.eye(N_CLS)[cls], np.eye(N_CLS)[orig_cls],
    ]
    for pred in (lin0, ker0, 0.30 * lin0 + 0.70 * ker0):
        for t in range(4):
            tab = pred[:, t]
            own = tab[row, cls]
            high = tab[row].max(1)
            other = np.where(cls[:, None] == np.arange(N_CLS), -10., tab[row]).max(1)
            imax = tab.max(0)[cls]
            itop2 = np.sort(tab, axis=0)[-2:].mean(0)[cls] if k >= 2 else imax
            cues1.extend([
                own, high, own - high, own - other, own - imax, imax, itop2,
                (tab[row] > own[:, None]).sum(1), own / (tab[row].std(1) + .05),
            ])
        p50 = np.clip(pred[row, 0, cls], 0., 1.)
        piou = np.clip(pred[row, 1, cls], 0., 1.)
        p65 = np.clip(pred[row, 2, cls], 0., 1.)
        p75 = np.clip(pred[row, 3, cls], 0., 1.)
        cues1.extend([p50 * piou, p50 * p65, p65 * p75, p50 - p65, p65 - p75])

    for tab in (sa_sum, sp, se, lm_p, lm_e55, lm_e70, adap, part, tmpl,
                direct, near_t, full_v, strong_v, strong_dir, crop_v, support):
        cues1.extend(panels.pool_cues(tab, row, cls, orig_cls))
        val = tab[row, cls]
        cues1.extend([val * p_bld, val * sl_z[row], val * sagn[row]])

    for blk in (sa_blk, sp_b, se_b):
        sub = blk[row, :, cls]
        exc = sub - blk[row].max(2)
        cues1.extend([
            sub, exc, sub.std(1), sub.min(1), sub.max(1), (exc == 0).sum(1),
            sub[:, 3] - sub[:, 4], sub[:, 3] - sub[:, 5], sub[:, 4] - sub[:, 5], sub[:, 1] - sub[:, 2],
        ])

    lm_own1 = lm2[row, :, cls]
    lm_off1 = lm_own1[:, [6, 3, 4, 5]] / np.maximum(.20, lm_own1[:, :1])
    anchor = adjust(rects, lm_off1, wh)
    cues1.extend([
        lm_own1, lm_off1, np.abs(lm_off1), np.linalg.norm(lm_off1, axis=1),
        iou(anchor, rects), (anchor - rects) / np.tile(size, 2),
        lm_own1[:, 1] - lm_own1[:, 2], se[row, cls] * lm_own1[:, 1], se[row, cls] * adap[row, cls],
    ])

    rank_proxy = np.clip(0.30 * lin0[row, 0, cls] + 0.70 * ker0[row, 0, cls], 1e-4, 1.0)
    ov_b = ov_all[row]
    same_b = cls[:, None] == C
    area_b = (B[:, 2:] - B[:, :2]).prod(1)
    inter = ov_b / (1. + ov_b) * (area_b + size.prod(1)[:, None])
    inside = inter / area_b
    cover = inter / size.prod(1)[:, None]
    for mask in (whole, is_strong, ~whole, np.ones(len(C), bool)):
        yes, no = mask & same_b, mask & ~same_b
        cues1.extend([
            (ov_b * yes).max(1), (ov_b * yes * S).max(1), (ov_b * no * S).max(1),
            ((ov_b > .45) * yes * conf_all).sum(1), ((ov_b > .67) * yes * conf_all).max(1),
            ((ov_b > .32) * no * conf_all).max(1),
            (inside * yes * conf_all).max(1), (cover * yes * conf_all).max(1),
            (cover * yes * conf_all * (inside < .6)).max(1), (inside * yes * conf_all * (cover < .6)).max(1),
            (yes & (ov_b > .35)).sum(1), (yes & (ov_b > .60)).sum(1),
        ])
    cues1.append(layout.features(rects, cls, wh, rank_proxy, nat_scene[N_CLS:]))
    cues1.append(layout.features(rects, cls, wh, rank_proxy, comp_scene.ravel()))
    x1 = np.column_stack(cues1).astype(np.float32)

    p1 = np.clip(pred_nystrom(x1, bundle["s1_sc"]) + .001, 1e-4, .99999)
    d1 = pred_nystrom(x1, bundle["s1_sh"])
    b1 = np.rint(.72 * adjust(rects, d1, wh) + .28 * rects).astype(int)

    rel2 = relational_features(rects, cls, p1, b1, wh)
    x2 = np.hstack((rel2, x1[:, :190])).astype(np.float32)
    p2_kr = np.clip(pred_nystrom(x2, bundle["s2_sc"]) + .001, 1e-4, .99999)

    # --- 5. Stage-3 Cascade Re-Verification (+ regionlets_v1 + Pairwise Graph at box_final!) ---
    s1_sc = (p1[:, 0] ** .35) * (p1[:, 1] ** .65)
    s2_sc = (p2_kr[:, 0] ** .38) * (p2_kr[:, 1] ** .62)
    sb = s2_sc
    ids_all = np.arange(len(sb))
    higher = (sb[:, None] < sb) | ((sb[:, None] == sb) & (ids_all[:, None] > ids_all))
    ov0 = iou(b1[:, None], b1) * higher
    same0 = cls[:, None] == cls
    pre_sc = sb * np.exp(-6.0 * np.maximum(0., (ov0 * same0).max(1) - .32) ** 2)
    pick = np.argsort(-pre_sc, kind="stable")[:26]

    c_p, r_p, b1_p = cls[pick], rects[pick], b1[pick]
    p1_p, p2k_p, sb_p = p1[pick], p2_kr[pick], sb[pick]
    box_orig_idx = pick // 4

    e0, o0 = alignment.describe(image, r_p, tables)
    out_r = shape_v2_predict(e0, o0, c_p, bundle["sh"], "c")
    box_rc = alignment.step_boxes(image, r_p, out_r[:, :4], 0.85)

    e1, o1 = alignment.describe(image, b1_p, tables)
    out_c = shape_v2_predict(e1, o1, c_p, bundle["sh"], "c")
    out_f1 = shape_v2_predict(e1, o1, c_p, bundle["sh"], "f")
    box_f1 = alignment.step_boxes(image, b1_p, 0.35 * out_c[:, :4] + 0.65 * out_f1[:, :4], 0.55)

    box_mid = np.rint(.50 * box_f1 + .15 * box_rc + .35 * b1_p).astype(int)
    e2, o2 = alignment.describe(image, box_mid, tables)
    out_f2 = shape_v2_predict(e2, o2, c_p, bundle["sh"], "f")
    box_f2 = alignment.step_boxes(image, box_mid, out_f2[:, :4], 0.45)

    uniq_f2, inv_f2 = np.unique(box_f2, axis=0, return_inverse=True)
    lm2_f = landmarks_v2.scores(image, uniq_f2, bundle["lm2"])[inv_f2]
    ii = np.arange(len(pick))
    lm_own = lm2_f[ii, :, c_p]
    lm_off = lm_own[:, [6, 3, 4, 5]] / np.maximum(.25, lm_own[:, :1])
    box_lm = adjust(box_f2, 0.45 * lm_off, wh)
    box_final = np.rint(.45 * box_f2 + .20 * box_lm + .35 * b1_p).astype(int)

    uniq_fin, inv_fin = np.unique(box_final, axis=0, return_inverse=True)
    vecs_f = np.stack([crops_v2.encode_6bands(image, bx, bundle["c2_vocab"]) for bx in uniq_fin])
    sa_u, sp_u, se_u, sagn_u, _, seb_u = crops_v2.classify_6bands(vecs_f, bundle["c2_params"])
    sa_f = sa_u[inv_fin]
    sa_blk_f = sa_f / BAND_W[:, None]
    sa_sum_f = sa_f.sum(1)
    sp_f = sp_u[inv_fin]
    se_f = se_u[inv_fin]
    sagn_f = sagn_u[inv_fin]
    se_b_f = seb_u[inv_fin] / BAND_W[:, None]

    rx_u = np.stack([reg_v1.encode_regionlet(image, bx, bundle["c2_vocab"]) for bx in uniq_fin])
    ra_u = pred_nystrom(rx_u, bundle["reg_a"])
    rb_u = pred_nystrom(rx_u, bundle["reg_b"])
    r20 = ra_u[inv_fin, :N_CLS]
    rsub_srt = np.sort(ra_u[inv_fin, N_CLS:].reshape(-1, N_CLS, reg_v1.K_SUB), axis=2)
    rsub_max, rsub_2nd = rsub_srt[:, :, -1], rsub_srt[:, :, -2]
    rp = rb_u[inv_fin, :N_CLS]
    re = rb_u[inv_fin, N_CLS:2 * N_CLS]
    ragn = rb_u[inv_fin, 2 * N_CLS]
    ens_cls = sa_sum_f + 0.50 * sp_f + 0.70 * r20 + 0.50 * rsub_max
    ens_det = 0.55 * se_f + 0.45 * re

    cur_sa, cur_sp, cur_se = sa_sum_f[ii, c_p], sp_f[ii, c_p], se_f[ii, c_p]
    cur_r20, cur_rsub, cur_re = r20[ii, c_p], rsub_max[ii, c_p], re[ii, c_p]
    gain_sa = cur_sa - sa_sum[box_orig_idx, c_p]
    gain_se = cur_se - se[box_orig_idx, c_p]
    gain_sagn = sagn_f - sagn[box_orig_idx]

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

    cues3 = [
        p1_p, p2k_p, s1_sc[pick], s2_sc[pick], sb_p, pre_sc[pick], q_proxy,
        out_r, out_c, out_f1, out_f2,
        out_f2[:, 4] - out_c[:, 4], out_f2[:, 5] - out_c[:, 5],
        out_f2[:, 4] * sb_p, out_f2[:, 5] * sb_p,
        sagn_f, ragn, sagn_f * ragn, sagn[box_orig_idx], gain_sagn, gain_sa, gain_se,
        cur_sa * sb_p, cur_sp * sb_p, cur_se * sb_p, cur_r20 * sb_p, cur_re * sb_p, cur_rsub * sb_p,
        cur_se * cur_re, cur_sa * cur_r20, cur_se * out_f2[:, 5], cur_re * out_f2[:, 5],
        cur_se * ex55_f[ii, c_p], cur_re * ex55_f[ii, c_p], cur_rsub - rsub_2nd[ii, c_p],
        comp_pres[c_p], comp_pres[c_p] * cur_se, comp_pres[c_p] * cur_re, comp_pres[c_p] * sb_p,
        *margin_cues(sa_sum_f), *margin_cues(sp_f), *margin_cues(se_f),
        *margin_cues(r20), *margin_cues(rsub_max), *margin_cues(rp), *margin_cues(re),
        *margin_cues(ens_cls), *margin_cues(ens_det),
        *margin_cues(pres_f), *margin_cues(ex55_f), *margin_cues(ex70_f),
        sa_blk_f[ii, :, c_p], sa_blk_f[ii, :, c_p] - sa_blk_f.max(2),
        se_b_f[ii, :, c_p], se_b_f[ii, :, c_p] - se_b_f.max(2),
        sa_blk_f[ii, 3, c_p] - sa_blk_f[ii, 5, c_p],
        sa_blk_f[ii, 4, c_p] - sa_blk_f[ii, 5, c_p],
        se_b_f[ii, 3, c_p] - se_b_f[ii, 5, c_p],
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
    x3 = np.column_stack(cues3).astype(np.float32)
    p3 = np.clip(pred_nystrom(x3, bundle["s3_sc"]) + .001, 1e-4, .99999)
    d3 = pred_nystrom(x3, bundle["s3_sh"])
    sc3 = 0.78 * ((p3[:, 0] ** .40) * (p3[:, 1] ** .60)) + 0.22 * sb_p
    bx3 = np.rint(.45 * adjust(box_final, d3, wh) + .55 * box_final).astype(int)

    item_dec = [dict(stem=path.stem, cls=c_p)]
    dets20 = decode(item_dec, [sc3], [bx3], top_n=20)[path.stem]
    dets40 = decode(item_dec, [sc3], [bx3], top_n=40)[path.stem]
    return path.stem, dets20, dets40, perf_counter() - t0


_BUNDLE = None


def _init_worker(bundle_path):
    global _BUNDLE
    cv2.setNumThreads(1)
    time.sleep((os.getpid() % 12) * 0.08)
    _BUNDLE = joblib.load(bundle_path)


def _pool_worker(item):
    with threadpool_limits(limits=1, user_api="blas"):
        return infer_one_image(item, _BUNDLE)


def main():
    t0 = perf_counter()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 36
    ids = (TEST_ROOT / "ImageSets/Main/test.txt").read_text().split()
    test_paths = [TEST_ROOT / "JPEGImages" / f"{i}.jpg" for i in ids]
    assert len(test_paths) == 4952, f"Expected 4952 VOC2007 test images, got {len(test_paths)}"
    logging.info("VOC2007 official test split verified: %d images!", len(test_paths))

    # 1. Exact primal compound scenes for all 4,952 test images
    comp_test = precompute_test_compound_scenes(test_paths, workers)

    # 2. Load any already-saved checkpoints (resume cleanly with zero wasted work!)
    CHUNKS.mkdir(parents=True, exist_ok=True)
    preds20, preds40, times = {}, {}, []
    for ck_path in sorted(CHUNKS.glob("chunk_*.json")):
        ck = json.loads(ck_path.read_text())
        preds20.update(ck["p20"])
        preds40.update(ck["p40"])
        times.extend(ck["dt"])
    if preds20:
        logging.info("Resumed %d/%d already-completed test images from checkpoints!", len(preds20), len(test_paths))

    remaining = [(test_paths[i], comp_test[i]) for i in range(len(test_paths)) if test_paths[i].stem not in preds20]

    if remaining:
        # Pre-strip once in main and dump uncompressed so workers load in ~0.2s with ZERO decompression spike!
        bpath = MODELS / "_stripped_bundle.pkl"
        if not bpath.is_file():
            b = load_worker_bundle()
            joblib.dump(b, bpath, compress=0)
            del b
            gc.collect()
            logging.info("Dumped pre-stripped bundle (%s, %.0f MB)", bpath, bpath.stat().st_size / 1e6)

        logging.info("Starting single persistent forkserver pool (%d workers) for %d remaining test images...",
                     workers, len(remaining))
        t_inf = perf_counter()
        buf20, buf40, buf_dt = {}, {}, []
        with mp.get_context("forkserver").Pool(workers, initializer=_init_worker, initargs=(str(bpath),)) as pool:
            for k, (stem, d20, d40, dt) in enumerate(pool.imap_unordered(_pool_worker, remaining, chunksize=1), 1):
                preds20[stem] = d20
                preds40[stem] = d40
                times.append(float(dt))
                buf20[stem] = d20
                buf40[stem] = d40
                buf_dt.append(float(dt))
                if len(buf20) >= 500 or k == len(remaining):
                    ck_id = len(preds20)
                    (CHUNKS / f"chunk_stream_{ck_id:04d}.json").write_text(
                        json.dumps(dict(p20=buf20, p40=buf40, dt=buf_dt))
                    )
                    buf20, buf40, buf_dt = {}, {}, []
                if k % 100 == 0 or k == len(remaining):
                    rate = k / max(1e-3, perf_counter() - t_inf)
                    eta = (len(remaining) - k) / max(1e-3, rate)
                    logging.info("Completed %d/%d test images (%.2f img/s, median %.2fs/img, ETA %.0fs)",
                                 len(preds20), len(test_paths), rate, np.median(times), eta)
        if bpath.is_file():
            bpath.unlink()

    # 3. ONE SINGLE OFFICIAL VOC2007 TEST EVALUATION!
    truth_test = {p.stem: list(objects(p)) for p in test_paths}
    rep20 = evaluate(truth_test, preds20, thresholds=(.2, .3, .4, .5))
    rep40 = evaluate(truth_test, preds40, thresholds=(.2, .3, .4, .5))

    logging.info("=" * 72)
    logging.info("FINAL VOC2007 TEST (4,952 images, 100%% Pure Traditional CV, ZERO NN, ZERO GD):")
    logging.info("  Top-20 mAP@50 = %.4f%%", rep20["mAP"] * 100)
    logging.info("  Top-40 mAP@50 = %.4f%%", rep40["mAP"] * 100)
    for row in rep20["by_score"]:
        logging.info("  @%.1f: TP=%d FP=%d Prec=%.2f%% Rec=%.2f%% %s",
                     row["score"], row["tp"], row["fp"], row["precision"] * 100, row["recall"] * 100, row["fp_types"])
    logging.info("  Per-class AP@50 (Top-20): %s",
                 {k: round(v["ap"] * 100, 2) for k, v in rep20["classes"].items()})
    logging.info("  Total wall time: %.1fs | median single-thread worker time: %.2fs/img",
                 perf_counter() - t0, float(np.median(times)))
    logging.info("=" * 72)

    (OUT / "predictions_test07_top20.json").write_text(json.dumps(preds20))
    (OUT / "predictions_test07_top40.json").write_text(json.dumps(preds40))
    (OUT / "metrics_test07_top20.json").write_text(json.dumps(rep20, indent=2))
    (OUT / "metrics_test07_top40.json").write_text(json.dumps(rep40, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        main()
