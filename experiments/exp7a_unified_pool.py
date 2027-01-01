"""Experiment 7a: Unified Multi-View (`views-fast-full`) + Full-Image Strong (`verify-oof`)
Candidate Pool & Shortlist Recall Audit (OOF on train07 + VAL on 2510).
Also compares 6-view + strong vs 11-view + strong Pareto trade-off and saves the
leak-free unified 40-box shortlist for exp7b Grand Fusion."""
import logging
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent / 'helpers', Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[2]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from voc import CLASSES, development_sets, iou, objects
from checkpoints import load, save
from localization import adjust
from workers import map_images
import views
import diversity
from pool_audit import candidates, tasks
from exp2_shortlist import load_compound_scenes, choose_diverse

DATA = "data/VOCdevkit"
N_CLS = len(CLASSES)


def read_unified(item, group, view_keep=None):
    (path, nat_scene), comp_scene = item
    rows, wh, _, _ = candidates(path, group)
    b, c, s, v, d = rows
    if view_keep is not None:
        m = np.isin(v, view_keep)
        b, c, s, v, d = b[m], c[m], s[m], v[m], d[m]

    # Load leak-free strong full-image branch from runs/verify-oof/{heldout,combined}
    vo_grp = "heldout" if group == "heldout" else "combined"
    vo = load(Path("runs/verify-oof") / vo_grp / f"{path.stem}.npz")
    assert np.array_equal(vo["wh"], wh)
    vb, vc, vs = vo["boxes"], vo["cls"], vo["score"]
    # Keep top-40 strong full-image detections (aligned boxes from detector+dense+adaptive+parts+templates!)
    v_ord = np.argsort(-vs, kind="stable")[:40]
    vb, vc, vs = vb[v_ord], vc[v_ord], vs[v_ord]
    # Tag strong full-image detections as view = 11 (distinct from 0..10!), depth = 1.0
    vv = np.full(len(vb), 11, v.dtype)
    vd = np.ones(len(vb), d.dtype)

    # Combine pools!
    B = np.vstack((b, vb))
    C = np.r_[c, vc]
    S = np.r_[s, vs]
    V = np.r_[v, vv]
    D = np.r_[d, vd]
    is_strong = V == 11

    # Compute consensus & weighted vote across ALL views (including strong view 11!)
    ov = iou(B[:, None], B)
    same = C[:, None] == C
    whole = (V < 2) | is_strong
    weight = S * np.where(whole, 1., np.clip(.4 + 3. * D, .25, 1.))
    near = (ov > .42) & same
    # Strong view gets high trust just like whole views!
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
    # Strong view boxes are already aligned; multi-view boxes blend with vote
    coords = np.rint(np.where(is_strong[:, None], .70 * B + .30 * vote, .58 * B + .42 * vote)).astype(int)

    # Rich cues for unified pool selection (uses landmarks on views-fast-full + strong-branch cues + compound scene!)
    x_base = diversity.cues(B, C, S, V, D, wh, z, vote, nat_scene)

    # Landmark scores on views-fast-full boxes (and max-overlapping landmark score for strong boxes!)
    lm = load(Path("runs/landmark-grid") / group / f"{path.stem}.npz")
    lm_raw_b = lm["boxes"][18:]
    lm_raw_sc = lm["scores"][18:]  # (M0, 6, 20)
    post0, exact0 = lm_raw_sc[:, 0], lm_raw_sc[:, 1]
    # Map landmark scores to B: exact for views-fast-full, nearest high-IoU for strong boxes
    ov_lm = iou(B[:, None], lm_raw_b)
    best_lm_idx = ov_lm.argmax(1)
    best_lm_ov = ov_lm[np.arange(len(B)), best_lm_idx]
    post = post0[best_lm_idx] * np.clip(best_lm_ov / .6, 0., 1.)[:, None]
    exact = exact0[best_lm_idx] * np.clip(best_lm_ov / .6, 0., 1.)[:, None]

    ii = np.arange(len(B))
    comp_pres = comp_scene[:N_CLS, 0]
    nat_pres = nat_scene[:N_CLS]
    bld_pres = .45 * nat_pres + .55 * comp_pres
    own_p, max_p = post[ii, C], post.max(1)
    own_e, max_e = exact[ii, C], exact.max(1)
    lm_sc = np.maximum(0., post) * np.maximum(.05, bld_pres[None, :])
    ex_sc = np.maximum(0., exact) * np.maximum(.05, bld_pres[None, :])

    # Cross-branch agreement (huge signal: strong full-image agrees with multi-view!)
    ov_c = iou(coords[:, None], coords)
    other_v = V[:, None] != V
    strong_agree = (ov_c[:, is_strong] * (C[:, None] == C[is_strong]) * S[is_strong]).max(1)
    strong_agn = (ov_c[:, is_strong] * S[is_strong]).max(1)
    mv_agree = (ov_c[:, ~is_strong] * (C[:, None] == C[~is_strong]) * S[~is_strong]).max(1)
    mv_agn = (ov_c[:, ~is_strong] * S[~is_strong]).max(1)

    extra = np.column_stack((
        is_strong.astype(np.float32), strong_sup, primary, first, second,
        strong_agree, strong_agn, mv_agree, mv_agn,
        strong_agree * mv_agree, strong_agn * mv_agn,
        best_lm_ov, own_p, max_p, own_p - max_p, own_e, max_e, own_e - max_e,
        lm_sc[ii, C], lm_sc.max(1), ex_sc[ii, C], ex_sc.max(1),
        comp_pres[C], comp_pres[C] - nat_pres[C],
        own_e * z, max_e * z, S * strong_sup,
        (ov_c * other_v * max_e[None, :]).max(1),
        (ov_c * other_v * own_e[None, :]).max(1),
    )).astype(np.float32)

    x = np.hstack((x_base, extra))
    assert np.isfinite(x).all()
    area = (coords[:, 2:] - coords[:, :2]).prod(1)

    ann = [(CLASSES.index(n), box, bool(dif)) for n, box, dif in objects(path)]
    if ann:
        labels, gt, diff = map(np.array, zip(*ann))
        same_gt = C[:, None] == labels
        ov_gt = iou(coords[:, None], gt)
        valid = (~diff[ov_gt.argmax(1)]) | (ov_gt.max(1) < .5)
        gt_nd = gt[~diff]
        gt_c_nd = labels[~diff]
        ov_nd = ov_gt[:, ~diff]
        match_nd = ov_nd * same_gt[:, ~diff]
        good = ov_nd.max(1, initial=0)
        yes = match_nd.max(1, initial=0)
        y = np.column_stack((good >= .5, yes >= .5, good, yes)).astype(np.float32)
        gt_area = (gt_nd[:, 2:] - gt_nd[:, :2]).prod(1) if len(gt_nd) else np.zeros(0)
    else:
        valid = np.ones(len(B), bool)
        y = np.zeros((len(B), 4), np.float32)
        ov_nd = np.zeros((len(B), 0), np.float32)
        match_nd = np.zeros((len(B), 0), np.float32)
        gt_area = np.zeros(0)
        gt_c_nd = np.zeros(0, int)

    return dict(
        stem=path.stem, x=x, B=B, coords=coords, C=C, S=S, V=V, D=D, z=z, vote=vote,
        area=area, wh=wh, y=y, valid=valid, ov=ov_nd, match=match_nd, gt_area=gt_area, gt_c=gt_c_nd,
    )


def audit_recall(items, preds, tag):
    tot = np.zeros(4)
    raw_hit = np.zeros(4)
    stats = {n: np.zeros(5) for n in (24, 32, 40, 48)}
    orders = []
    for it, pr in zip(items, preds, strict=True):
        ga = it["gt_area"]
        sm, md, lg = ga < 1024, (ga >= 1024) & (ga < 9216), ga >= 9216
        tot += [len(ga), sm.sum(), md.sum(), lg.sum()]
        if len(ga):
            rh = it["ov"].max(0) >= .5
            raw_hit += [rh.sum(), rh[sm].sum(), rh[md].sum(), rh[lg].sum()]
        a, h, q, r = pr.T
        blended = (.23 * h + .65 * a + .12 * q + .001) ** .82 * it["z"] ** .18
        order = choose_diverse(it["coords"], it["C"], blended, it["area"], it["wh"], 48, mode="agn_tight", small_boost=0.10)
        orders.append(order)
        for n in (24, 32, 40, 48):
            sel = order[:n]
            if not len(ga):
                continue
            hit = it["ov"][sel].max(0) >= .5
            same = it["match"][sel].max(0) >= .5
            stats[n] += [hit.sum(), same.sum(), hit[sm].sum(), hit[md].sum(), hit[lg].sum()]
    logging.info("[%s] RAW POOL: agn=%.2f%% (sm=%.1f%% md=%.1f%% lg=%.1f%%)",
                 tag, 100 * raw_hit[0] / tot[0], 100 * raw_hit[1] / tot[1], 100 * raw_hit[2] / tot[2], 100 * raw_hit[3] / tot[3])
    line = []
    for n in (24, 32, 40, 48):
        v = stats[n]
        line.append(f"@{n}: agn={100*v[0]/tot[0]:.2f}% (sm={100*v[2]/tot[1]:.1f}% md={100*v[3]/tot[2]:.1f}%)")
    logging.info("[%s] agn_tight | %s", tag, " | ".join(line))
    return orders


def main():
    t0 = perf_counter()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    train07, _, val = development_sets(DATA, None, None)

    tr_in = list(zip(tasks("heldout", train07), load_compound_scenes(train07, "heldout"), strict=True))
    va_in = list(zip(tasks("cache", val), load_compound_scenes(val, "cache"), strict=True))

    # 1. Compare 6-view + strong vs 11-view + strong!
    for label, vkeep in [("6b-views+strong", [0, 2, 3, 4, 5, 6]), ("11-views+strong", None)]:
        tr_items = list(map_images(read_unified, tr_in, workers, group="heldout", view_keep=vkeep))
        va_items = list(map_images(read_unified, va_in, workers, group="cache", view_keep=vkeep))
        logging.info("%s loaded in %.1fs (dim=%d, avg pool=%.1f)",
                     label, perf_counter() - t0, tr_items[0]["x"].shape[1], np.mean([len(it["C"]) for it in va_items]))
        oof = [None] * len(tr_items)
        for tr_i, va_i in KFold(2, shuffle=True, random_state=42).split(tr_items):
            X = np.concatenate([tr_items[j]["x"][tr_items[j]["valid"]] for j in tr_i])
            Y = np.concatenate([tr_items[j]["y"][tr_items[j]["valid"]] for j in tr_i])
            m = ExtraTreesRegressor(n_estimators=112, min_samples_leaf=16, max_depth=20, max_features=.26,
                                    random_state=42, n_jobs=workers).fit(X, Y)
            p = m.predict(np.vstack([tr_items[j]["x"] for j in va_i]))
            off = 0
            for j in va_i:
                nr = len(tr_items[j]["x"])
                oof[j] = p[off:off + nr]
                off += nr
        tr_orders = audit_recall(tr_items, oof, f"OOF {label}")

        X_all = np.concatenate([it["x"][it["valid"]] for it in tr_items])
        Y_all = np.concatenate([it["y"][it["valid"]] for it in tr_items])
        m_full = ExtraTreesRegressor(n_estimators=112, min_samples_leaf=16, max_depth=20, max_features=.26,
                                     random_state=42, n_jobs=workers).fit(X_all, Y_all)
        p_va = m_full.predict(np.vstack([it["x"] for it in va_items]))
        va_preds = np.split(p_va, np.cumsum([len(it["x"]) for it in va_items])[:-1])
        va_orders = audit_recall(va_items, va_preds, f"VAL {label}")

        if vkeep is None:
            out = Path("runs/exp/pool_v2")
            out.mkdir(parents=True, exist_ok=True)
            for grp, items, preds, orders in [("heldout", tr_items, oof, tr_orders), ("cache", va_items, va_preds, va_orders)]:
                # Save compact shortlist + full unified pool for exp7b!
                save(out / f"{grp}_shortlist.npz", dict(
                    names=np.array([it["stem"] for it in items]),
                    sizes=np.array([len(o) for o in orders]),
                    ids=np.concatenate(orders).astype(np.int32),
                    boxes=np.vstack([it["coords"][o] for it, o in zip(items, orders)]).astype(np.int32),
                    raw_boxes=np.vstack([it["B"][o] for it, o in zip(items, orders)]).astype(np.int32),
                    cls=np.concatenate([it["C"][o] for it, o in zip(items, orders)]).astype(np.int16),
                    score=np.concatenate([it["S"][o] for it, o in zip(items, orders)]).astype(np.float32),
                    view=np.concatenate([it["V"][o] for it, o in zip(items, orders)]).astype(np.int16),
                    z=np.concatenate([it["z"][o] for it, o in zip(items, orders)]).astype(np.float32),
                    pr=np.vstack([p[o] for p, o in zip(preds, orders)]).astype(np.float32),
                ))
            logging.info("Saved unified pool_v2 shortlists in %.1fs", perf_counter() - t0)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with threadpool_limits(limits=1, user_api="blas"):
        main()
