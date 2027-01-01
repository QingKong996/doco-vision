"""Experiment 2: Landmark + CompoundScene + Scale-Aware Shortlist Selection Audit.
Measures exact OOF (train07) and VAL (2510) recall funnel across N=18, 24, 32, 40, 48 boxes
and across view subsets (5, 6b, 7, 11), using strictly cross-fitted models."""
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

DATA = "data/VOCdevkit"
N_CLS = len(CLASSES)


def load_compound_scenes(paths, group):
    name = "heldout.npz" if group == "heldout" else "combined.npz"
    d = load(Path("runs/scenes") / name)
    assert d["names"][:len(paths)].tolist() == [p.stem for p in paths]
    return d["blend"][:len(paths)]


def read_proposal_features(item, group):
    (path, nat_scene), comp_scene = item
    rows, wh, _, _ = candidates(path, group)
    b, c, s, v, d = rows
    _, idx_ref, z, vote = views.select(*rows, wh, 36)
    coords = np.rint(.58 * b + .42 * vote).astype(int)

    # Base diversity cues (100% leak-free)
    x_base = diversity.cues(*rows, wh, z, vote, nat_scene)

    # Add landmark-grid scores on ALL raw boxes b!
    lm = load(Path("runs/landmark-grid") / group / f"{path.stem}.npz")
    assert np.array_equal(lm["boxes"][18:], b)
    sc = lm["scores"][18:]  # (M, 6, 20): post, exact, dy, dw, dh, dx
    post, exact = sc[:, 0], sc[:, 1]
    ii = np.arange(len(b))
    comp_pres = comp_scene[:N_CLS, 0]
    nat_pres = nat_scene[:N_CLS]
    bld_pres = .45 * nat_pres + .55 * comp_pres

    own_p, max_p = post[ii, c], post.max(1)
    own_e, max_e = exact[ii, c], exact.max(1)
    p_comp = comp_pres[c]
    # Best class according to landmark * compound scene
    lm_scene = np.maximum(0., post) * np.maximum(.05, bld_pres[None, :])
    ex_scene = np.maximum(0., exact) * np.maximum(.05, bld_pres[None, :])
    best_cls = (0.5 * lm_scene + 0.5 * ex_scene).argmax(1)

    # Landmark offset magnitude & shift consistency
    own_off = sc[ii, :, c][:, [5, 2, 3, 4]] / np.maximum(.2, own_p[:, None])
    best_off = sc[ii, :, best_cls][:, [5, 2, 3, 4]] / np.maximum(.2, post[ii, best_cls][:, None])
    lm_box = adjust(b, best_off, wh)
    lm_iou = iou(b, lm_box)

    # Spatial overlap of landmark evidence across views
    ov = iou(coords[:, None], coords)
    other_v = v[:, None] != v
    extra = np.column_stack((
        own_p, max_p, own_p - max_p, post.sum(1),
        own_e, max_e, own_e - max_e, exact.sum(1),
        lm_scene[ii, c], lm_scene.max(1),
        ex_scene[ii, c], ex_scene.max(1),
        p_comp, p_comp - nat_pres[c], bld_pres[best_cls],
        own_p * z, own_e * z, max_e * z,
        np.abs(own_off), np.linalg.norm(own_off, axis=1),
        np.abs(best_off), np.linalg.norm(best_off, axis=1),
        lm_iou,
        (ov * other_v * max_e[None, :]).max(1),
        (ov * other_v * own_e[None, :]).max(1),
        ((ov > .45) * other_v * max_e[None, :]).sum(1),
        max_e - max_e.max(), own_e - exact.max(0)[c],
        best_cls == c,
    )).astype(np.float32)

    x = np.hstack((x_base, extra))
    assert np.isfinite(x).all()
    size = coords[:, 2:] - coords[:, :2]
    area = size.prod(1)

    ann = [(CLASSES.index(n), box, bool(dif)) for n, box, dif in objects(path)]
    if ann:
        labels, gt, diff = map(np.array, zip(*ann))
        same = c[:, None] == labels
        ov_gt = iou(coords[:, None], gt)
        valid = (~diff[ov_gt.argmax(1)]) | (ov_gt.max(1) < .5)
        gt_nd = gt[~diff]
        gt_c_nd = labels[~diff]
        ov_nd = ov_gt[:, ~diff]
        match_nd = ov_nd * same[:, ~diff]
        good = ov_nd.max(1, initial=0)
        yes = match_nd.max(1, initial=0)
        y = np.column_stack((good >= .5, yes >= .5, good, yes)).astype(np.float32)
        gt_area = (gt_nd[:, 2:] - gt_nd[:, :2]).prod(1) if len(gt_nd) else np.zeros(0)
    else:
        valid = np.ones(len(b), bool)
        y = np.zeros((len(b), 4), np.float32)
        ov_nd = np.zeros((len(b), 0), np.float32)
        match_nd = np.zeros((len(b), 0), np.float32)
        gt_area = np.zeros(0)
        gt_c_nd = np.zeros(0, int)

    return dict(
        stem=path.stem, x=x, coords=coords, c=c, z=z, v=v, area=area, wh=wh,
        y=y, valid=valid, ov=ov_nd, match=match_nd, gt_area=gt_area, gt_c=gt_c_nd,
    )


def choose_diverse(b, c, score, area, wh, limit, mode="hybrid", small_boost=0.0):
    overlap = iou(b[:, None], b)
    rel_area = area / np.prod(wh)
    s_eff = score.copy()
    if small_boost > 0:
        # Gently counter large-box bias so small/medium objects get fair representation
        s_eff = s_eff * np.clip((.06 / np.maximum(rel_area, .003)) ** small_boost, .85, 1.45)

    if mode == "hybrid":
        adj = np.maximum(0., overlap - .15) ** 2 * np.where(c[:, None] == c, 8., 4.)
    elif mode == "tight":
        # Tighter suppression threshold (0.25) so nearby objects (crowds, bottle-on-table) aren't suppressed!
        adj = np.maximum(0., overlap - .25) ** 2 * np.where(c[:, None] == c, 10., 2.5)
    elif mode == "agn_tight":
        adj = np.maximum(0., overlap - .25) ** 2 * 9.0
    elif mode == "cls_aware":
        # Strong suppression for same-class overlap > 0.30, mild for cross-class overlap > 0.45
        same = c[:, None] == c
        adj = np.where(same, 12. * np.maximum(0., overlap - .28) ** 2,
                       5. * np.maximum(0., overlap - .40) ** 2)
    penalty = np.exp(-adj)
    idx = []
    weight = np.ones(len(s_eff))
    for _ in range(min(limit, len(b))):
        j = int(np.argmax(s_eff * weight))
        idx.append(j)
        np.minimum(weight, penalty[j], out=weight)
        weight[j] = 0.
    return np.array(idx, dtype=int)


def eval_shortlist(items, preds, tag, old_preds=None):
    methods = {}
    for name, mode, sb, alpha_a in [
        ("new-hybrid", "hybrid", 0.0, 0.48),
        ("new-tight", "tight", 0.0, 0.52),
        ("new-tight-sb12", "tight", 0.12, 0.52),
        ("new-cls_aware", "cls_aware", 0.08, 0.55),
        ("new-agn_tight", "agn_tight", 0.10, 0.65),
    ]:
        methods[name] = (mode, sb, alpha_a, False)
    if old_preds is not None:
        methods["old-selection-regular"] = ("hybrid", 0.0, 0.36, True)

    totals = np.zeros(4)  # total, small, med, large
    cls_tot = np.zeros(N_CLS)
    for it in items:
        ga = it["gt_area"]
        totals += [len(ga), (ga < 1024).sum(), ((ga >= 1024) & (ga < 9216)).sum(), (ga >= 9216).sum()]
        for ci in it["gt_c"]:
            cls_tot[ci] += 1

    for name, (mode, sb, alpha_a, use_old) in methods.items():
        stats = {n: np.zeros(5) for n in (24, 32, 40, 48)}  # agn, cls, small, med, large
        cls_hits_32 = np.zeros(N_CLS)
        for idx_i, it in enumerate(items):
            pr = old_preds[idx_i] if use_old else preds[idx_i]
            a, h, q, r = pr.T
            if use_old:
                blended = (.53 * h + .36 * a + .11 * q + .001) ** .76 * it["z"] ** .24
            else:
                blended = ((1. - alpha_a - .12) * h + alpha_a * a + .12 * q + .001) ** .82 * it["z"] ** .18
            order = choose_diverse(it["coords"], it["c"], blended, it["area"], it["wh"], 48, mode=mode, small_boost=sb)
            ga = it["gt_area"]
            sm, md, lg = ga < 1024, (ga >= 1024) & (ga < 9216), ga >= 9216
            for n in (24, 32, 40, 48):
                sel = order[:n]
                if not len(ga):
                    continue
                hit = it["ov"][sel].max(0) >= .5
                same = it["match"][sel].max(0) >= .5
                stats[n] += [hit.sum(), same.sum(), hit[sm].sum(), hit[md].sum(), hit[lg].sum()]
                if n == 32:
                    for ci, h_i in zip(it["gt_c"], hit):
                        cls_hits_32[ci] += int(h_i)
        line = []
        for n in (24, 32, 40, 48):
            v = stats[n]
            line.append(f"@{n}: agn={100*v[0]/totals[0]:.2f}% (sm={100*v[2]/totals[1]:.1f}% md={100*v[3]/totals[2]:.1f}%)")
        logging.info("[%s] %-22s | %s", tag, name, " | ".join(line))
        if name in ("old-selection-regular", "new-tight-sb12", "new-agn_tight"):
            focus = {c: round(100 * cls_hits_32[CLASSES.index(c)] / cls_tot[CLASSES.index(c)], 1)
                     for c in ("bottle", "pottedplant", "chair", "bird", "diningtable", "person", "tvmonitor")}
            logging.info("   @32 key classes (%s): %s", name, focus)


def main():
    t0 = perf_counter()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    train07, _, val = development_sets(DATA, None, None)

    tr_in = list(zip(tasks("heldout", train07), load_compound_scenes(train07, "heldout"), strict=True))
    va_in = list(zip(tasks("cache", val), load_compound_scenes(val, "cache"), strict=True))

    tr_items = list(map_images(read_proposal_features, tr_in, workers, group="heldout"))
    va_items = list(map_images(read_proposal_features, va_in, workers, group="cache"))
    logging.info("Loaded proposal features in %.1fs: dim=%d", perf_counter() - t0, tr_items[0]["x"].shape[1])

    # Load old selection-regular predictions for direct apples-to-apples comparison
    def load_old(group, paths):
        d = load(Path("runs/selection-regular") / f"{group}.npz")
        assert d["names"][:len(paths)].tolist() == [p.stem for p in paths]
        return np.split(d["values"], np.cumsum(d["sizes"])[:-1])

    old_tr = load_old("heldout", train07)
    old_va = load_old("cache", val)

    # 2-fold OOF on train07 (matches selection-regular protocol)
    oof = [None] * len(tr_items)
    for fi, (tr_i, va_i) in enumerate(KFold(2, shuffle=True, random_state=42).split(tr_items)):
        X = np.concatenate([tr_items[j]["x"][tr_items[j]["valid"]] for j in tr_i])
        Y = np.concatenate([tr_items[j]["y"][tr_items[j]["valid"]] for j in tr_i])
        m = ExtraTreesRegressor(n_estimators=96, min_samples_leaf=18, max_depth=20, max_features=.26,
                                random_state=42, n_jobs=workers).fit(X, Y)
        Xva = np.vstack([tr_items[j]["x"] for j in va_i])
        p = m.predict(Xva)
        off = 0
        for j in va_i:
            nr = len(tr_items[j]["x"])
            oof[j] = p[off:off + nr]
            off += nr
    eval_shortlist(tr_items, oof, "OOF", old_tr)

    # Fit full model on train07 and eval on val
    X_all = np.concatenate([it["x"][it["valid"]] for it in tr_items])
    Y_all = np.concatenate([it["y"][it["valid"]] for it in tr_items])
    m_full = ExtraTreesRegressor(n_estimators=96, min_samples_leaf=18, max_depth=20, max_features=.26,
                                 random_state=42, n_jobs=workers).fit(X_all, Y_all)
    p_va = m_full.predict(np.vstack([it["x"] for it in va_items]))
    va_preds = np.split(p_va, np.cumsum([len(it["x"]) for it in va_items])[:-1])
    eval_shortlist(va_items, va_preds, "VAL", old_va)

    # Save predictions cleanly in runs/exp/selection-lm/ (compact ~25MB total)
    out = Path("runs/exp/selection-lm")
    out.mkdir(parents=True, exist_ok=True)
    for group, paths, preds in [("heldout", train07, oof), ("cache", val, va_preds)]:
        save(out / f"{group}.npz", dict(
            names=np.array([p.stem for p in paths]),
            sizes=np.array([len(p) for p in preds]),
            values=np.vstack(preds).astype(np.float32),
        ))
    logging.info("Done in %.1fs", perf_counter() - t0)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with threadpool_limits(limits=1, user_api="blas"):
        main()
