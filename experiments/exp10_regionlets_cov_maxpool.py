"""Experiment 10 (FAST ~2.5 min on 52 cores!):
Orthogonal Non-Neural Regionlets-Style Crop Classifier combining TWO classic CV representations
that average-pooled Fisher vectors completely lack:
  1. Spatial Pyramid MAX-POOLING (ScSPM/LLC/Regionlets principle): max posterior response of 224
     opponent-color+LBP+RootSIFT visual words across 1x1 + 2x2(sym) + 3x1 + center + exterior cells
     -> ignores 60% background clutter inside chair, pottedplant, bird, bottle, bicycle boxes!
  2. Log-Euclidean Region Covariance (Tuzel-Porikli-Meer TPAMI 2008 / Regionlets): exact matrix
     logarithm `logm(Cov + eps*I)` via symmetric `eigh` of 10-channel pixel features
     [|u|, v, L, a, b, Sat, |Ix|, |Iy|, |Ixx|, |Iyy|] across 10 spatial+context sub-regions!
  3. 120-Subclass Viewpoint/Pose Mixture (K=6 K-means clusters per class on aspect+size+appearance)
     + Pure 20-class + Detection Presence + Tight-IoU Exact55, ALL solved via exact closed-form
     Multi-Kernel Nystrom Ridge (M=3584, ZERO neural nets, ZERO gradient descent)!"""
import logging
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits

for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent / 'helpers', Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[2]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from voc import CLASSES, development_sets, iou, objects
from checkpoints import load, save
from fisher import read_image
from regions import proposals
from workers import map_images
import exp4_crops_v2 as crops_v2
from exp1b_kernel_relational import fit_nystrom, pred_nystrom

DATA = "data/VOCdevkit"
OUT = Path("runs/exp/regionlets_v1")
N_CLS = len(CLASSES)
K_SUB = 6  # 20 x 6 = 120 viewpoint/pose sub-classes!
COV_SIDE = 64
COV_D = 10
TRI_I, TRI_J = np.triu_indices(COV_D)


def log_cov_block(feat_flat):
    """Exact Log-Euclidean Covariance descriptor (mean + upper-tri of logm(Cov + eps*I)): 10 + 55 = 65 dims."""
    n = len(feat_flat)
    if n < 4:
        return np.zeros(COV_D + len(TRI_I), np.float32)
    mu = feat_flat.mean(0)
    xc = feat_flat - mu
    cov = (xc.T @ xc) / max(1, n - 1)
    cov.flat[::COV_D + 1] += 1e-2
    evals, evecs = np.linalg.eigh(cov)
    log_e = np.log(np.maximum(evals, 1e-4))
    log_c = (evecs * log_e) @ evecs.T
    # Scale off-diagonals by sqrt(2) for exact Frobenius inner product
    tri = log_c[TRI_I, TRI_J].astype(np.float32)
    tri[TRI_I != TRI_J] *= 1.41421356
    return np.concatenate((mu.astype(np.float32), tri))


def region_covariance_descriptor(image, box):
    """Extract 10-region Log-Euclidean Region Covariance (650 dims) on a +24% context crop."""
    H, W = image.shape[:2]
    x, y, r, b = map(int, box)
    bw, bh = max(1, r - x), max(1, b - y)
    dx, dy = round(.24 * bw), round(.24 * bh)
    x0, y0 = max(0, x - dx), max(0, y - dy)
    x1, y1 = min(W, r + dx), min(H, b + dy)
    crop = image[y0:y1, x0:x1]
    cw, ch = max(1, x1 - x0), max(1, y1 - y0)
    interp = cv2.INTER_AREA if max(cw, ch) > COV_SIDE else cv2.INTER_LINEAR
    patch = cv2.resize(crop, (COV_SIDE, COV_SIDE), interpolation=interp)

    lab = (cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32) - 128.) / np.float32([64., 32., 32.])
    sat = (cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32) - 80.) / 64.
    gray = cv2.GaussianBlur(lab[:, :, 0], (3, 3), .6)
    ix = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0))
    iy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    ixx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 2, 0))
    iyy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 2))

    # Exact box-relative coordinates (u, v) on COV_SIDE x COV_SIDE grid
    gx = (np.arange(COV_SIDE, dtype=np.float32) + .5) / COV_SIDE
    gy = (np.arange(COV_SIDE, dtype=np.float32) + .5) / COV_SIDE
    cx, cy = .5 * (x + r), .5 * (y + b)
    u = ((x0 + gx * cw) - cx) / (.5 * bw)
    v = ((y0 + gy * ch) - cy) / (.5 * bh)
    uu, vv = np.meshgrid(u, v)
    au = np.abs(uu).clip(0., 1.8)
    vc = vv.clip(-1.8, 1.8)

    # 10 pixel feature channels (reflection-even in u!)
    F = np.stack((au, vc, lab[:, :, 0], lab[:, :, 1], lab[:, :, 2], sat, ix, iy, ixx, iyy), axis=-1).reshape(-1, COV_D)
    uf, vf = au.ravel(), vc.ravel()
    rmax = np.maximum(uf, np.abs(vf))
    inside = rmax <= 1.05

    # 10 spatial+context sub-regions (all horizontally symmetric -> 100% reflection invariant!):
    # 0: Whole inside, 1: Top-1/3, 2: Mid-1/3, 3: Bot-1/3, 4: Center core,
    # 5: Inner Rim, 6: Exterior Context Ring, 7: Upper-Outer, 8: Lower-Outer, 9: Medial vertical strip
    masks = (
        inside,
        inside & (vf <= -0.30),
        inside & (np.abs(vf) <= 0.38),
        inside & (vf >= 0.30),
        inside & (rmax <= 0.58),
        inside & (rmax >= 0.55),
        rmax >= 0.90,
        inside & (vf <= 0.05) & (uf >= 0.40),
        inside & (vf >= -0.05) & (uf >= 0.40),
        inside & (uf <= 0.45),
    )
    out = np.concatenate([log_cov_block(F[m]) for m in masks])
    return out


def maxpool_gmm_descriptor(image, box, vocab, scales=(10, 18, 32)):
    """Spatial Pyramid MAX-POOLING over 224 opponent-color+LBP+RootSIFT GMM posteriors.
    7 horizontally-symmetric spatial cells x 224 words = 1568 dims (ignores 60% background clutter!)."""
    data = crops_v2.patches(image, box, scales)
    x = np.vstack((crops_v2.project(data, vocab, False), crops_v2.project(data, vocab, True)))
    uv = data[5]
    u = np.r_[uv[:, 0], -uv[:, 0]]
    v = np.r_[uv[:, 1], uv[:, 1]]

    core = np.ascontiguousarray(x[:, :crops_v2.CORE_D])
    centers, sigma = vocab["centers"][:, :crops_v2.CORE_D], vocab["sigma"][:, :crops_v2.CORE_D]
    prec = 1. / np.square(sigma)
    logp = core @ (centers * prec).T - .5 * (core * core) @ prec.T + vocab["bias"]
    # Soft normalized response relative to best word at each patch: exp((logp - max)/2.2) in (0, 1]
    mx = logp.max(1, keepdims=True)
    resp = np.exp(((logp - mx) / 2.2).clip(-8., 0.))  # (P, 224)

    au = np.abs(u)
    rmax = np.maximum(au, np.abs(v))
    inside = rmax <= 1.06

    # 7 spatial+context max-pooled cells:
    # 0: Global inside, 1: Top-1/3, 2: Mid-1/3, 3: Bot-1/3, 4: Center, 5: Inner Rim, 6: Exterior Ring
    cells = (
        inside,
        inside & (v <= -0.25),
        inside & (np.abs(v) <= 0.38),
        inside & (v >= 0.25),
        inside & (rmax <= 0.58),
        inside & (rmax >= 0.55),
        rmax >= 0.90,
    )
    pooled = []
    for m in cells:
        if m.any():
            # Soft-max / max + top-3 mean blend for noise-resistant max pooling!
            sub = resp[m]
            p_max = sub.max(0)
            p_mean = sub.mean(0)
            vec = 0.75 * p_max + 0.25 * np.sqrt(p_mean + 1e-6)
        else:
            vec = np.zeros(resp.shape[1], np.float32)
        vec /= np.sqrt((vec * vec).sum() + 1e-6)
        pooled.append(vec)
    return np.concatenate(pooled).astype(np.float32)  # 7 * 224 = 1568 dims


def encode_regionlet(image, box, vocab):
    """Combined Max-Pooled Spatial GMM (1568d) + Log-Euclidean Region Covariance (650d) + Geometry (4d) = 2222d."""
    h, w = image.shape[:2]
    bw, bh = max(1, box[2] - box[0]), max(1, box[3] - box[1])
    geom = np.float32([
        np.log(bw / bh), np.log(np.sqrt(bw * bh) / 90.),
        (bw * bh) / (w * h), np.log(bw / w) - np.log(bh / h),
    ])
    mp = maxpool_gmm_descriptor(image, box, vocab)
    rc = region_covariance_descriptor(image, box)
    return np.concatenate((mp, rc, geom)).astype(np.float32)


def extract_image_train(path, vocab):
    ann = list(objects(path))
    gt_items = [(b, CLASSES.index(c)) for c, b, d in ann if not d]
    diff_boxes = [b for _, b, d in ann if d]
    if not gt_items:
        return None
    image = read_image(path)
    h, w = image.shape[:2]
    rng = np.random.default_rng(int(path.stem.replace("_", "")) + 7)
    gt_b = np.array([b for b, _ in gt_items], np.int32)
    gt_c = np.array([c for _, c in gt_items], np.int32)

    boxes = [b for b in gt_b]
    cls = [c for c in gt_c]
    ious = [1.0] * len(gt_b)
    is_gt = [True] * len(gt_b)

    # 1 hard partial/shifted (65%) or 1 background (35%) per image
    if rng.random() < 0.65:
        gi = int(rng.integers(len(gt_b)))
        b0 = gt_b[gi]
        sz = b0[2:] - b0[:2]
        mid = b0[:2] + .5 * sz
        for _ in range(6):
            span = sz * np.exp(rng.normal(0, .38, 2) + rng.normal(0, .25))
            c_new = mid + sz * rng.normal(0, .28, 2)
            jb = np.rint(np.hstack((c_new - .5 * span, c_new + .5 * span))).clip(0, [w, h, w, h]).astype(np.int32)
            if (jb[2:] - jb[:2] < 8).any():
                continue
            ov_all = iou(gt_b, jb)
            bi = int(ov_all.argmax())
            q = float(ov_all[bi])
            if diff_boxes and iou(diff_boxes, jb).max() >= max(.35, q):
                continue
            if .16 <= q <= .82:
                boxes.append(jb)
                cls.append(int(gt_c[bi]))
                ious.append(q)
                is_gt.append(False)
                break
    else:
        raw = proposals(image)
        all_gt = np.array([b for _, b, _ in ann], np.int32)
        bg_ids = np.flatnonzero(iou(raw[:, None], all_gt).max(1) < .20)
        if len(bg_ids):
            jb = raw[rng.choice(bg_ids)]
            if (jb[2:] - jb[:2] >= 8).all():
                boxes.append(jb)
                cls.append(N_CLS)
                ious.append(0.0)
                is_gt.append(False)

    feats = np.stack([encode_regionlet(image, b, vocab) for b in boxes]).astype(np.float16)
    return feats, np.array(cls, np.int16), np.array(ious, np.float32), np.array(is_gt, bool)


def assign_subclasses(X_gt, cls_gt, n12_gt):
    """Unsupervised per-class K-means (K=6) fitted strictly on VOC12 GT -> 120 viewpoint/pose sub-classes!"""
    # Cluster on [3*aspect, 1*log_size, top-24 SVD of appearance] for crisp viewpoint+pose clusters
    sub_all = np.zeros(len(cls_gt), np.int32)
    for ci in range(N_CLS):
        m12 = (np.arange(len(cls_gt)) < n12_gt) & (cls_gt == ci)
        mall = cls_gt == ci
        x12 = X_gt[m12].astype(np.float32)
        xall = X_gt[mall].astype(np.float32)
        mu = x12.mean(0)
        sd = x12.std(0).clip(.05)
        z12 = (x12 - mu) / sd
        zall = (xall - mu) / sd
        # Emphasize aspect ratio & size (last 4 columns) alongside appearance!
        z12[:, -4:-2] *= 14.0
        zall[:, -4:-2] *= 14.0
        km = MiniBatchKMeans(n_clusters=K_SUB, random_state=42 + ci, batch_size=512, n_init=5).fit(z12)
        sub_all[mall] = ci * K_SUB + km.predict(zall)
    return sub_all


def main():
    t0 = perf_counter()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 52
    OUT.mkdir(parents=True, exist_ok=True)
    train07, train12, val = development_sets(DATA, None, None)
    vocab = load(Path("runs/exp/crops_v2/vocab.npz"))

    paths = train12 + train07
    n12_imgs = len(train12)
    logging.info("Extracting Max-Pooled GMM + Log-Euclidean Covariance on %d images (%d workers)...", len(paths), workers)
    X_l, C_l, Q_l, G_l = [], [], [], []
    n12_samples = 0
    for i, row in enumerate(map_images(extract_image_train, paths, workers, vocab=vocab), 1):
        if row is not None:
            X_l.append(row[0])
            C_l.append(row[1])
            Q_l.append(row[2])
            G_l.append(row[3])
        if i == n12_imgs:
            n12_samples = sum(len(c) for c in C_l)
        if i % 3000 == 0 or i == len(paths):
            logging.info("  Encoded %d/%d images in %.1fs", i, len(paths), perf_counter() - t0)

    X = np.vstack(X_l).astype(np.float32)
    C = np.concatenate(C_l)
    Q = np.concatenate(Q_l)
    G = np.concatenate(G_l)
    del X_l, C_l, Q_l, G_l
    logging.info("Total samples=%d (n12=%d), dim=%d in %.1fs", len(C), n12_samples, X.shape[1], perf_counter() - t0)

    # Pure GT subset for Head A (20-class + 120 viewpoint sub-classes!)
    gt_idx = np.flatnonzero(G)
    n12_gt = int((gt_idx < n12_samples).sum())
    X_gt = X[gt_idx]
    C_gt = C[gt_idx]
    sub_gt = assign_subclasses(X_gt, C_gt, n12_gt)
    Y_gt = np.hstack((
        np.eye(N_CLS, dtype=np.float32)[C_gt],
        np.eye(N_CLS * K_SUB, dtype=np.float32)[sub_gt],
    ))  # (N_gt, 140)

    # Detection targets for Head B (GT + partials + bg): [present(20), exact55(20), agn_iou(1)]
    eye = np.eye(N_CLS + 1, dtype=np.float32)[:, :-1]
    Y_cls = eye[C]
    conf = np.clip((Q - .15) / .35, 0., 1.)[:, None]
    Y_det = np.hstack((
        Y_cls * conf,
        Y_cls * (.45 * Q + .55 * (Q >= .55))[:, None],
        Q[:, None],
    )).astype(np.float32)

    with threadpool_limits(limits=min(workers, 32), user_api="blas"):
        for name, n_g, n_d in [("heldout", n12_gt, n12_samples), ("combined", len(gt_idx), len(C))]:
            m_a = fit_nystrom(X_gt[:n_g], Y_gt[:n_g], np.ones(n_g, bool), cls_arr=C_gt[:n_g],
                              M=3584, alpha=12.0, seed=42)
            m_b = fit_nystrom(X[:n_d], Y_det[:n_d], Q[:n_d] >= .5, cls_arr=np.minimum(C[:n_d], N_CLS - 1),
                              M=3584, alpha=18.0, seed=99)
            out_d = {f"a_{k}": v for k, v in m_a.items()}
            out_d.update({f"b_{k}": v for k, v in m_b.items()})
            save(OUT / f"{name}.npz", out_d)
            logging.info("Solved & saved regionlets_v1 %s (gt=%d det=%d) in %.1fs", name, n_g, n_d, perf_counter() - t0)

    # Sanity check Top-1 GT 20-class accuracy on val[:200] (compare vs crops_v2 76.07% + ENSEMBLE!)
    m_comb = load(OUT / "combined.npz")
    ma = {k[2:]: v for k, v in m_comb.items() if k.startswith("a_")}
    c2_p = load(Path("runs/exp/crops_v2/combined.npz"))
    c2_p["w_a"] = c2_p["w_a"].astype(np.float32, copy=False)
    c2_p["w_b"] = c2_p["w_b"].astype(np.float32, copy=False)

    ok_reg = ok_sub = ok_c2 = ok_ens = tot = 0
    for p in val[:200]:
        img = read_image(p)
        gt = [(b, CLASSES.index(c)) for c, b, d in objects(p) if not d]
        if not gt:
            continue
        xr = np.stack([encode_regionlet(img, b, vocab) for b, _ in gt])
        pr = pred_nystrom(xr, ma)
        s20 = pr[:, :N_CLS]
        s120 = pr[:, N_CLS:].reshape(-1, N_CLS, K_SUB).max(2)
        vc2 = np.stack([crops_v2.encode_6bands(img, b, vocab) for b, _ in gt])
        sc2 = crops_v2.classify_6bands(vc2, c2_p)[0].sum(1)
        # Normalize scales for ensemble check
        s_ens = sc2 / (sc2.std(1, keepdims=True) + .1) + 0.65 * s20 / (s20.std(1, keepdims=True) + .1) + 0.55 * s120 / (s120.std(1, keepdims=True) + .1)
        y = np.array([c for _, c in gt])
        ok_reg += int((s20.argmax(1) == y).sum())
        ok_sub += int((s120.argmax(1) == y).sum())
        ok_c2 += int((sc2.argmax(1) == y).sum())
        ok_ens += int((s_ens.argmax(1) == y).sum())
        tot += len(y)
    logging.info("Val[:200] Top-1 GT acc: crops_v2=%.2f%% | reg20=%.2f%% | reg120_sub=%.2f%% | ENSEMBLE=%.2f%% (%d/%d)!!",
                 100 * ok_c2 / tot, 100 * ok_reg / tot, 100 * ok_sub / tot, 100 * ok_ens / tot, ok_ens, tot)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        main()
