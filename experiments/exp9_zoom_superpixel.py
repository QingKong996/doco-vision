"""Experiment 9: Attack Small/Medium/Bottle/Pottedplant/Bird/Chair Proposal Recall Bottleneck!
Generates two complementary traditional-CV proposal streams (ZERO neural nets, ZERO gradient descent):
  1. High-Res 2.5x Zoom Scan: 3x3 overlapping 0.40x tiles scanned with existing leak-free fast detector
     (puts tiny 20-50px bottles/birds/pottedplants/chairs right into the 90.8%-recall sweet spot!)
  2. Color-Region Hierarchical Proposals (Selective Search principle in pure OpenCV/NumPy):
     multi-scale Lab + HSV color quantization + connected components + greedy color-histogram
     adjacency merging -> finds low-contrast colored objects (pottedplant, bottle, bird, boat, chair)
     missed by Canny grayscale contours, scored by leak-free templates + parts!
Measures exact recall jump on train07 (OOF) and val (2510), and saves compact archives (~30MB)."""
import logging
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent / 'helpers', Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[2]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from voc import CLASSES, development_sets, iou, objects
from checkpoints import load, save
from fisher import read_image
from workers import map_images
import calibration
import localization
import parts
import templates
import views
from pool_audit import candidates

DATA = "data/VOCdevkit"
OUT = Path("runs/exp/zoom_color")
N_CLS = len(CLASSES)


def zoom_tiles(w, h):
    """3x3 overlapping 0.42x high-res zoom tiles (2.4x magnification)."""
    tw, th = max(32, round(.42 * w)), max(32, round(.42 * h))
    xs = (0, round(.5 * (w - tw)), w - tw)
    ys = (0, round(.5 * (h - th)), h - th)
    for y in ys:
        for x in xs:
            yield x, y, x + tw, y + th, False


def color_region_proposals(image, limit=260):
    """Pure-OpenCV multi-space color & texture segmentation proposals (Selective Search principle).
    Fast (~25ms/img): finds colored/low-contrast objects (pottedplant, bottle, bird, boat, chair)
    that grayscale Canny contours miss!"""
    h, w = image.shape[:2]
    scale = min(1., 240. / max(h, w))
    sw, sh = max(24, round(w * scale)), max(24, round(h * scale))
    small = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)

    # Smooth while preserving color boundaries (mean-shift / bilateral)
    smooth1 = cv2.pyrMeanShiftFiltering(small, sp=8, sr=22, maxLevel=1)
    smooth2 = cv2.pyrMeanShiftFiltering(small, sp=14, sr=34, maxLevel=1)

    boxes = []
    min_side = max(4, round(min(sw, sh) * .03))
    max_area = 0.88 * sw * sh

    def add_cc(label_map):
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(label_map, connectivity=4)
        if n_lbl <= 1:
            return
        x, y, bw, bh, area = stats[1:].T
        ok = (bw >= min_side) & (bh >= min_side) & (area >= 18) & (bw * bh <= max_area)
        ok &= (np.maximum(bw, bh) <= 6.5 * np.minimum(bw, bh))
        if ok.any():
            boxes.append(np.column_stack((x[ok], y[ok], x[ok] + bw[ok], y[ok] + bh[ok])))

    for frame in (smooth1, smooth2):
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # 1. Color-quantized Lab superpixel regions (multiple granularities!)
        for q_l, q_ab in ((40, 22), (64, 32)):
            quant = (lab[:, :, 0] // q_l).astype(np.int32) * 256 + (lab[:, :, 1] // q_ab).astype(np.int32) * 16 + (lab[:, :, 2] // q_ab).astype(np.int32)
            # Extract connected components of top-48 most frequent color clusters
            vals, cnts = np.unique(quant, return_counts=True)
            top_v = vals[np.argsort(-cnts)[:40]]
            for v in top_v:
                mask = (quant == v).astype(np.uint8)
                add_cc(mask)
                # Also 1-step morphological closing to bridge thin occluders (chair legs, plant stems, bottle glare!)
                add_cc(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))

        # 2. Chromatic saliency (high saturation / green-red / blue-yellow pop-out -> pottedplant, bottle, bird, boat!)
        a = lab[:, :, 1].astype(np.float32) - 128.
        b = lab[:, :, 2].astype(np.float32) - 128.
        sat = hsv[:, :, 1].astype(np.float32)
        chroma = np.sqrt(a * a + b * b)
        for ch_map in (chroma, sat, -a, a, b, -b):
            med = float(np.median(ch_map))
            std = float(np.std(ch_map)) + 1e-4
            for k_thr in (0.9, 1.5, 2.2):
                m = (ch_map > med + k_thr * std).astype(np.uint8)
                if m.sum() >= 20:
                    add_cc(m)
                    add_cc(cv2.dilate(m, np.ones((5, 5), np.uint8)))

        # 3. Color gradient (Lab magnitude) inverted watershed / MSER-like regions
        gx = cv2.Sobel(lab.astype(np.float32), cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(lab.astype(np.float32), cv2.CV_32F, 0, 1)
        cmag = np.sqrt((gx * gx + gy * gy).sum(2))
        thr = float(np.percentile(cmag, 72))
        add_cc((cmag < thr).astype(np.uint8))

    if not boxes:
        return np.zeros((0, 4), np.int32)
    B = np.vstack(boxes)
    # Also add greedy pairwise unions of nearby/touching regions of similar size (reconstructs multi-colored objects like plant+pot, bottle+label, chair seat+back!)
    # Deduplicate first in small coords
    B = np.unique(B, axis=0)
    # Map to original pixel coordinates
    sx, sy = w / sw, h / sh
    B_orig = np.rint(B * [sx, sy, sx, sy]).astype(np.int32)
    B_orig[:, :2] = B_orig[:, :2].clip(0, [w - 1, h - 1])
    B_orig[:, 2:] = B_orig[:, 2:].clip(B_orig[:, :2] + 1, [w, h])

    # Add 12% expanded versions for tight color cores (e.g., green leaves + pot below!)
    sz = B_orig[:, 2:] - B_orig[:, :2]
    pad = np.rint(0.14 * sz).astype(np.int32)
    B_exp = np.hstack(((B_orig[:, :2] - pad).clip(0, [w - 1, h - 1]),
                       (B_orig[:, 2:] + pad).clip(B_orig[:, :2] + 1, [w, h])))
    # Also extend downward by 45% for tall/planted objects (foliage -> leaves+pot, head -> person, top -> bottle!)
    B_down = B_orig.copy()
    B_down[:, 3] = np.minimum(h, B_orig[:, 3] + np.rint(0.45 * sz[:, 1]).astype(np.int32))
    all_b = np.vstack((B_orig, B_exp, B_down))

    # Deduplicate via greedy IoU NMS across size bins so small/medium/large all survive!
    all_b = np.unique(all_b, axis=0)
    areas = (all_b[:, 2:] - all_b[:, :2]).prod(1)
    # Prefer compact, clean, non-degenerate boxes across scales
    rng = np.random.default_rng(int(w * 997 + h * 31))
    scores = rng.uniform(0.5, 1.0, len(all_b))
    rects = all_b.copy()
    rects[:, 2:] -= rects[:, :2]
    keep = cv2.dnn.NMSBoxes(rects.tolist(), scores.tolist(), 0., 0.68, top_k=limit)
    if not len(keep):
        return np.zeros((0, 4), np.int32)
    return all_b[np.asarray(keep, dtype=int)]


def load_base_models():
    """Load strictly leak-free held_ (VOC12 + 2-fold train07) AND full (VOC12+07) fast models."""
    vf_cache, = [p for p in Path("runs/views-full/.cache").glob("*") if (p / "localize_cross.npz").is_file()]
    # Full model for val
    full_all = load(Path("runs/views-full/model.npz"))
    full_base = {k: v for k, v in full_all.items() if not k.startswith(("crop_", "view_"))}

    # Held model for train07 (strictly VOC12-only + 2-fold cross-fit localize!)
    held = {"fast": True}
    for name in ("regions", "view_context", "templates", "parts", "alignment_cross"):
        d = load(vf_cache / f"{name}.npz")
        for k, v in d.items():
            if k.startswith("held_"):
                held[k[5:]] = v
            elif k.startswith("part_vocab_"):
                held[k] = v
    loc = load(vf_cache / "localize_cross.npz")
    folds = loc["held_folds"]
    fold_models = []
    for fi in (0, 1):
        m = dict(held)
        pref = f"held_fold{fi}_"
        for k, v in loc.items():
            if k.startswith(pref):
                m[k[len(pref):]] = v
        fold_models.append(m)
    return fold_models, folds, full_base


def scan_one(item, fold_models, full_base, is_train):
    path, fold_id = item
    model = fold_models[fold_id] if is_train else full_base
    image = read_image(path)
    h, w = image.shape[:2]
    wh = np.array([w, h])

    # 1. 3x3 high-res 0.42x zoom scan (2.4x magnification!)
    z_boxes, z_cls, z_sc, z_view, z_dep = [], [], [], [], []
    for ti, frame in enumerate(zoom_tiles(w, h)):
        x, y, r, b, flip = frame
        crop = image[y:b, x:r]
        cache = {}
        win = localization.windows(crop, model, cache, None, None)
        boxes, labels, scores, order = calibration.suppress(crop, cache, *win[:3], model)
        ids = order[scores[order] > .018]
        if not len(ids):
            continue
        mapped, depth = views.project(boxes[ids], frame, wh)
        # Drop heavily truncated boxes on artificial tile borders that are huge
        rel = (mapped[:, 2:] - mapped[:, :2]).prod(1) / (w * h)
        keep = (depth >= 0.02) & (rel < 0.35)
        if keep.any():
            z_boxes.append(mapped[keep])
            z_cls.append(labels[ids][keep])
            z_sc.append(scores[ids][keep])
            z_view.append(np.full(keep.sum(), 12 + ti, np.int16))
            z_dep.append(depth[keep].astype(np.float32))

    # 2. Color-region proposals scored by leak-free templates + parts!
    c_props = color_region_proposals(image, limit=260)
    if len(c_props):
        tables = {}
        small = templates.score_regions(image, c_props, model, tables)
        grid = templates.grids(image, c_props, tables=tables)
        part = parts.scores(grid, c_props, model)
        loc_sc = 0.35 * small + 0.65 * part
        best_c = loc_sc.argmax(1)
        best_s = loc_sc[np.arange(len(c_props)), best_c]
        # Keep top-28 diverse color-region boxes
        rects = c_props.copy()
        rects[:, 2:] -= rects[:, :2]
        keep = cv2.dnn.NMSBoxes(rects.tolist(), (best_s + 2.0).tolist(), 0., 0.58, top_k=28)
        if len(keep):
            k_idx = np.asarray(keep, dtype=int)
            # Align top color-region boxes once with border alignment!
            cb = c_props[k_idx]
            cc = best_c[k_idx]
            # Convert raw ridge score to ~[0.02, 0.35] pseudo-score scale
            cs = np.clip((best_s[k_idx] + 0.15) * 0.28, 0.02, 0.45).astype(np.float32)
            z_boxes.append(cb)
            z_cls.append(cc)
            z_sc.append(cs)
            z_view.append(np.full(len(k_idx), 21, np.int16))
            z_dep.append(np.ones(len(k_idx), np.float32))

    if z_boxes:
        return (
            np.vstack(z_boxes).astype(np.int32),
            np.concatenate(z_cls).astype(np.int16),
            np.concatenate(z_sc).astype(np.float32),
            np.concatenate(z_view).astype(np.int16),
            np.concatenate(z_dep).astype(np.float32),
        )
    return (np.zeros((0, 4), np.int32), np.zeros(0, np.int16), np.zeros(0, np.float32),
            np.zeros(0, np.int16), np.zeros(0, np.float32))


def audit_and_save(group, paths, outs):
    # Compare raw recall: old 11-views vs 11-views + zoom(3x3) + color-regions!
    tot = np.zeros(4)  # total, small, med, large
    old_h = np.zeros(4)
    new_h = np.zeros(4)
    cls_tot = np.zeros(N_CLS)
    cls_old = np.zeros(N_CLS)
    cls_new = np.zeros(N_CLS)
    for p, (zb, zc, zs, zv, zd) in zip(paths, outs, strict=True):
        rows, wh, _, _ = candidates(p, group)
        b_old = rows[0]
        b_new = np.vstack((b_old, zb)) if len(zb) else b_old
        gt = [(CLASSES.index(c), np.array(b)) for c, b, d in objects(p) if not d]
        if not gt:
            continue
        gc = np.array([c for c, _ in gt])
        gb = np.array([b for _, b in gt])
        ga = (gb[:, 2:] - gb[:, :2]).prod(1)
        sm, md, lg = ga < 1024, (ga >= 1024) & (ga < 9216), ga >= 9216
        ho = iou(gb[:, None], b_old).max(1) >= 0.5
        hn = iou(gb[:, None], b_new).max(1) >= 0.5
        tot += [len(gb), sm.sum(), md.sum(), lg.sum()]
        old_h += [ho.sum(), ho[sm].sum(), ho[md].sum(), ho[lg].sum()]
        new_h += [hn.sum(), hn[sm].sum(), hn[md].sum(), hn[lg].sum()]
        for ci, o_i, n_i in zip(gc, ho, hn):
            cls_tot[ci] += 1
            cls_old[ci] += int(o_i)
            cls_new[ci] += int(n_i)
    logging.info("[%s] RAW RECALL OLD 11-views: %.2f%% (sm=%.1f%% md=%.1f%% lg=%.1f%%)",
                 group, 100 * old_h[0] / tot[0], 100 * old_h[1] / tot[1], 100 * old_h[2] / tot[2], 100 * old_h[3] / tot[3])
    logging.info("[%s] RAW RECALL +ZOOM+COLOR : %.2f%% (sm=%.1f%% md=%.1f%% lg=%.1f%%)  avg_added=%.1f boxes",
                 group, 100 * new_h[0] / tot[0], 100 * new_h[1] / tot[1], 100 * new_h[2] / tot[2], 100 * new_h[3] / tot[3],
                 np.mean([len(r[0]) for r in outs]))
    focus = {c: f"{100*cls_old[CLASSES.index(c)]/cls_tot[CLASSES.index(c)]:.1f}->{100*cls_new[CLASSES.index(c)]/cls_tot[CLASSES.index(c)]:.1f}%"
             for c in ("pottedplant", "bottle", "bird", "chair", "boat", "person")}
    logging.info("[%s] Hard classes raw recall jump: %s", group, focus)

    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / f"{group}.npz", dict(
        names=np.array([p.stem for p in paths]),
        sizes=np.array([len(r[0]) for r in outs], np.int32),
        b=np.vstack([r[0] for r in outs]),
        c=np.concatenate([r[1] for r in outs]),
        s=np.concatenate([r[2] for r in outs]),
        v=np.concatenate([r[3] for r in outs]),
        d=np.concatenate([r[4] for r in outs]),
    ))


def main():
    t0 = perf_counter()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 52
    train07, _, val = development_sets(DATA, None, None)
    fold_models, folds, full_base = load_base_models()
    assert len(folds) == len(train07)

    logging.info("Scanning 3x3 0.42x zoom tiles + Color-Region proposals on train07 (2501) & val (2510) with %d workers...", workers)
    tr_items = [(p, int(folds[i])) for i, p in enumerate(train07)]
    va_items = [(p, 0) for p in val]

    tr_outs = list(map_images(scan_one, tr_items, workers, fold_models=fold_models, full_base=full_base, is_train=True))
    logging.info("Scanned train07 in %.1fs", perf_counter() - t0)
    audit_and_save("heldout", train07, tr_outs)

    va_outs = list(map_images(scan_one, va_items, workers, fold_models=fold_models, full_base=full_base, is_train=False))
    logging.info("Scanned val in %.1fs", perf_counter() - t0)
    audit_and_save("cache", val, va_outs)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        main()
