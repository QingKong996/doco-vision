"""Experiment 4: Unified 6-Band Detection-Aware Opponent-Color + Dual-LBP Spatial Fisher Crop Model.
- Single-pass GMM encoding across 6 non-redundant spatial+context bands:
    0: Global Inside, 1: Top Inside, 2: Bottom Inside,
    3: Center Core, 4: Inner Boundary Rim, 5: Exterior Context Ring (+24% margin)
- Richer descriptors: RootSIFT + Surround RootSIFT + Opponent Lab (a,b) Gradients + Lab Color + Dual-LBP
- Dual multi-task exact Cholesky heads from ONE shared Gram matrix (ZERO gradient descent):
    Head A: Pure 20-class category discriminator (GT-only, per-band + combined)
    Head B: Detection + Tight-IoU + Background rejection (GT + partials + background)
- Fits BOTH leak-free `held` (VOC12-only) AND `full` (VOC12+07), zero huge disk cache (~70MB total)."""
from functools import lru_cache
import logging
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.linalg.blas import ssyrk
from scipy.linalg.lapack import sposv
from scipy.sparse import csr_matrix
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent / 'helpers', Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[2]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from voc import CLASSES, development_sets, iou, objects
from checkpoints import load, save
from fisher import read_image
from regions import gradient_map, proposals
from templates import LBP
from workers import map_images

DATA = "data/VOCdevkit"
OUT = Path("runs/exp/crops_v2")
N_CLS = len(CLASSES)
SCALES = (10, 16, 26, 44)
WORDS = 224
CORE_D = 62
FULL_D = 96
BANDS = 6
SCALE_Q = 3800.
BAND_WEIGHTS = np.float32([.26, .16, .16, .18, .13, .11])

MIRROR_SIFT = np.arange(128).reshape(8, 4, 4)[[4, 3, 2, 1, 0, 7, 6, 5], :, ::-1].ravel()
MIRROR_CHROMA = np.arange(32).reshape(8, 2, 2)[[0, 3, 2, 1, 4, 7, 6, 5], :, ::-1].ravel()
MIRROR_COLTEX = np.arange(60).reshape(15, 2, 2)[:, :, ::-1].ravel()


@lru_cache(maxsize=256)
def grid_coords(ny, nx):
    x, y = np.meshgrid(np.arange(2, nx - 1), np.arange(2, ny - 1))
    step = np.int32([-3, -1, 1, 3])
    ix = (x.ravel()[:, None] + step).clip(0, nx - 1)
    iy = (y.ravel()[:, None] + step).clip(0, ny - 1)
    fx = (x.ravel().astype(np.float32) + .5) / nx
    fy = (y.ravel().astype(np.float32) + .5) / ny
    level = np.full(len(fx), np.log(np.sqrt(nx * ny) / 20.), np.float32)
    return iy, ix, fx, fy, level


def rootsift(grid):
    x = np.maximum(grid.reshape(-1, 128), 0.)
    x /= np.sqrt(np.einsum("ij,ij->i", x, x)[:, None] + 400.)
    np.minimum(x, .23, out=x)
    x /= x.sum(1, keepdims=True) + .12
    return np.sqrt(x, out=x)


def chroma_orient4(chan):
    """4 unsigned orientation bins (0, 45, 90, 135 deg) on one chromatic channel."""
    gx = cv2.Sobel(chan, cv2.CV_32F, 1, 0, scale=.5)
    gy = cv2.Sobel(chan, cv2.CV_32F, 0, 1, scale=.5)
    mag, angle = cv2.cartToPolar(gx, gy)
    angle *= 4. / np.pi
    idx = angle.astype(np.int32)
    frac = angle - idx
    bins = np.zeros((mag.size, 4), np.float32)
    pix = np.arange(mag.size)
    bins[pix, idx.ravel() % 4] = ((1. - frac) * mag).ravel()
    bins[pix, (idx.ravel() + 1) % 4] = (frac * mag).ravel()
    return bins.reshape(*chan.shape, 4)


def dual_lbp_color(gray, lab, nx, ny):
    h, w = gray.shape
    rim = cv2.copyMakeBorder(gray, 1, 1, 1, 1, cv2.BORDER_REFLECT_101).astype(np.int16)
    base = gray.astype(np.int16)
    hi = np.zeros_like(gray)
    lo = np.zeros_like(gray)
    for dy, dx in ((0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)):
        d = rim[dy:dy + h, dx:dx + w] - base
        hi = (hi << 1) | (d > 4)
        lo = (lo << 1) | (d < -4)
    f = np.zeros((h * w, 12), np.float32)
    rows = np.arange(len(f))
    f[rows, LBP[hi.ravel()]] = 1.
    f[rows, 6 + LBP[lo.ravel()]] = 1.
    hist = cv2.resize(f.reshape(h, w, 12), (nx, ny), interpolation=cv2.INTER_AREA)
    color = (cv2.resize(lab, (nx, ny), interpolation=cv2.INTER_AREA).astype(np.float32) - 128.) / np.float32([68., 26., 26.])
    field = cv2.blur(np.dstack((color, hist)), (2, 2))
    cells = np.lib.stride_tricks.sliding_window_view(field, (4, 4), axis=(0, 1))[:, :, :, 1::2, 1::2].reshape(-1, 15, 4)
    col = cells[:, :3].reshape(-1, 12)
    tex = np.sqrt(np.maximum(0., cells[:, 3:])).reshape(-1, 48)
    return np.hstack((col, tex))


def patches(image, box, scales=SCALES):
    H, W = image.shape[:2]
    x, y, r, b = map(int, box)
    width, height = max(1, r - x), max(1, b - y)
    dx, dy = round(.24 * width), round(.24 * height)
    x0, y0 = max(0, x - dx), max(0, y - dy)
    x1, y1 = min(W, r + dx), min(H, b + dy)
    crop = image[y0:y1, x0:x1]
    cw, ch = max(1, x1 - x0), max(1, y1 - y0)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    ratio = np.clip(cw / ch, .35, 2.85) ** .27

    cx, cy = .5 * (x + r), .5 * (y + b)
    hw, hh = .5 * width, .5 * height

    near_l, far_l, chr_l, ctx_l, loc_l, uv_l = [], [], [], [], [], []
    for level in scales:
        ny, nx = max(5, round(level / ratio)), max(5, round(level * ratio))
        method = cv2.INTER_AREA if max(cw, ch) > 4 * level else cv2.INTER_LINEAR
        frame = cv2.resize(lab, (nx * 4, ny * 4), interpolation=method)
        gray = cv2.GaussianBlur(frame[:, :, 0], (3, 3), .7)
        flow = gradient_map(gray, signed=True)
        hist = cv2.blur(cv2.blur(flow, (4, 4)), (4, 4))[2::4, 2::4]
        blocks = np.lib.stride_tricks.sliding_window_view(hist, (4, 4), axis=(0, 1))
        near_l.append(rootsift(blocks))

        iy, ix, fx, fy, lv = grid_coords(ny, nx)
        surround = cv2.blur(hist, (3, 3))[iy[:, :, None], ix[:, None, :]]
        far_l.append(rootsift(surround.transpose(0, 3, 1, 2)))

        # Opponent Lab a, b chromatic gradients at 2x2 spatial grid (8 * 4 = 32d)
        ab_frame = cv2.resize(frame[:, :, 1:3], (nx * 2, ny * 2), interpolation=cv2.INTER_AREA).astype(np.float32)
        ga = chroma_orient4(cv2.GaussianBlur(ab_frame[:, :, 0], (3, 3), .6))
        gb = chroma_orient4(cv2.GaussianBlur(ab_frame[:, :, 1], (3, 3), .6))
        ch_hist = cv2.blur(np.dstack((ga, gb)), (2, 2))[::2, ::2]  # (ny, nx, 8)
        ch_blk = np.lib.stride_tricks.sliding_window_view(ch_hist, (4, 4), axis=(0, 1))[:, :, :, 1::2, 1::2].reshape(-1, 32)
        ch_blk = np.maximum(ch_blk, 0.)
        ch_blk /= np.sqrt(np.einsum("ij,ij->i", ch_blk, ch_blk)[:, None] + 64.)
        chr_l.append(np.sqrt(ch_blk, out=ch_blk))

        # Lab color + dual-sign uniform LBP (60d)
        ctx_l.append(dual_lbp_color(gray, frame, nx, ny))

        # Exact box-relative coordinates (u, v): [-1, 1] is strictly inside the box!
        u = (x0 + fx * cw - cx) / hw
        v = (y0 + fy * ch - cy) / hh
        inside = ((np.abs(u) <= 1.05) & (np.abs(v) <= 1.05)).astype(np.float32)
        loc = np.column_stack((np.abs(u).clip(0., 1.8), v.clip(-1.8, 1.8),
                               (u * u + v * v).clip(0., 4.), inside, lv)).astype(np.float32)
        loc_l.append(loc)
        uv_l.append(np.column_stack((u, v)).astype(np.float32))

    return (np.vstack(near_l), np.vstack(far_l), np.vstack(chr_l),
            np.vstack(ctx_l), np.vstack(loc_l), np.vstack(uv_l))


def project(data, model, flip=False):
    near, far, ch, ctx, loc, _ = data

    def tf(x, key, order):
        c, p = model[key], model["p" + key]
        if flip:
            c, p = c[order], p[order]
        return (x - c) @ p

    a = tf(near, "a", MIRROR_SIFT)       # 42
    b = tf(far, "b", MIRROR_SIFT)        # 20
    c = tf(ch, "c", MIRROR_CHROMA)       # 12
    d = tf(ctx, "d", MIRROR_COLTEX)      # 17
    g = (loc - model["g"]) / model["std"] # 5
    # Core 62 dims = a(42) + c[:, :8](8) + d[:, :12](12) -> total 96 dims
    return np.hstack((a, .85 * c[:, :8], .85 * d[:, :12], b, c[:, 8:], d[:, 12:], g)).clip(-4., 4.)


def sample_vocab(path):
    boxes = [b for _, b, diff in objects(path) if not diff]
    if not boxes:
        return None
    rng = np.random.default_rng(int(path.stem.replace("_", "")))
    data = patches(read_image(path), boxes[rng.integers(len(boxes))])
    n = len(data[0])
    idx = rng.choice(n, min(180, n), replace=False)
    flip = rng.integers(2)
    a, b, c, d, g, _ = data
    if flip:
        return a[idx][:, MIRROR_SIFT], b[idx][:, MIRROR_SIFT], c[idx][:, MIRROR_CHROMA], d[idx][:, MIRROR_COLTEX], g[idx]
    return a[idx], b[idx], c[idx], d[idx], g[idx]


def fit_vocabulary(paths, workers):
    rng = np.random.default_rng(42)
    chosen = rng.choice(paths, min(1600, len(paths)), replace=False)
    rows = [r for r in map_images(sample_vocab, chosen, workers) if r is not None]
    data = [np.vstack(v) for v in zip(*rows)]
    logging.info("Fitting crops_v2 vocabulary from %d patches", len(data[0]))
    model = dict(g=data[4].mean(0), std=np.maximum(.01, data[4].std(0)))
    with threadpool_limits(limits=min(workers, 8), user_api="blas"):
        for x, key, width in zip(data[:4], "abcd", (42, 20, 12, 17), strict=True):
            pca = PCA(n_components=width, svd_solver="covariance_eigh").fit(x.astype(np.float64))
            var = pca.explained_variance_
            model[key] = pca.mean_.astype(np.float32)
            model["p" + key] = (pca.components_.T / np.sqrt(var + .006 * var.mean() + 1e-12)).astype(np.float32)
        x_full = project((*data, None), model, flip=False)
        assert x_full.shape[1] == FULL_D
        z = np.ascontiguousarray(x_full[:, :CORE_D])
        gmm = GaussianMixture(WORDS, covariance_type="diag", reg_covar=.12, random_state=42,
                              init_params="k-means++", max_iter=26, tol=.01).fit(z)
        votes = gmm.predict_proba(z)
        mass = votes.sum(0)[:, None] + 1e-6
        centers = votes.T @ x_full / mass
        sigma = np.sqrt(np.maximum(votes.T @ (x_full * x_full) / mass - centers * centers, .01) + .12)
    centers[:, :CORE_D] = gmm.means_
    sigma[:, :CORE_D] = np.sqrt(gmm.covariances_)
    bias = np.log(gmm.weights_) - np.log(sigma[:, :CORE_D]).sum(1) - .5 * ((centers[:, :CORE_D] / sigma[:, :CORE_D]) ** 2).sum(1)
    model.update(centers=centers, sigma=sigma, bias=bias, mass=gmm.weights_)
    return {k: v.astype(np.float32) for k, v in model.items()}


def encode_6bands(image, box, model, scales=SCALES):
    """Single-pass unified 6-band spatial+context Fisher encoding. Returns (6, WORDS*(2*FULL_D+1)) float32."""
    data = patches(image, box, scales)
    x = np.vstack((project(data, model, False), project(data, model, True)))
    uv = data[5]
    u = np.r_[uv[:, 0], -uv[:, 0]]
    v = np.r_[uv[:, 1], uv[:, 1]]
    lv = data[4][:, 4]
    levels = np.r_[lv, lv]

    core = np.ascontiguousarray(x[:, :CORE_D])
    centers, sigma = model["centers"], model["sigma"]
    prec = 1. / np.square(sigma[:, :CORE_D])
    scores = core @ (centers[:, :CORE_D] * prec).T - .5 * (core * core) @ prec.T + model["bias"]
    i = np.arange(len(x))
    first = scores.argmax(1)
    top = scores[i, first].copy()
    scores[i, first] = -np.inf
    second = scores.argmax(1)
    w = 1. / (1. + np.exp((scores[i, second] - top) / 1.55))
    take = w < .98
    w[~take] = 1.

    idx = np.r_[i, i[take]]
    ids = np.r_[first, second[take]]
    w_raw = np.r_[w, 1. - w[take]]
    delta = (x[idx] - centers[ids]) / sigma[ids]
    stat = np.column_stack((np.full(len(idx), 2., np.float32), delta, .70710678 * (delta * delta - 1.)))

    u_i, v_i = u[idx], v[idx]
    au, av = np.abs(u_i), np.abs(v_i)
    rmax = np.maximum(au, av)
    inside = rmax <= 1.08
    w_s = w_raw * np.exp(-.65 * levels[idx])

    # Build ONE sparse pooling matrix for all 6 bands!
    # 0: Global Inside (unweighted scale), 1: Top Inside, 2: Bottom Inside,
    # 3: Center Core, 4: Inner Boundary Rim, 5: Exterior Context Ring
    nc = len(centers)
    n_idx = np.arange(len(idx), dtype=np.int32)
    m0 = inside
    m1 = inside & (v_i <= .12)
    m2 = inside & (v_i >= -.12)
    m3 = inside
    m4 = inside & (rmax >= .55)
    m5 = rmax >= .90

    rows_l, cols_l, vals_l = [], [], []
    for bi, (m, wt) in enumerate((
        (m0, w_raw),
        (m1, w_s),
        (m2, w_s),
        (m3, w_s * np.exp(-2.8 * (u_i * u_i + v_i * v_i))),
        (m4, w_s),
        (m5, w_s),
    )):
        sel = np.flatnonzero(m)
        if not len(sel):
            sel = n_idx
        rows_l.append(bi * nc + ids[sel])
        cols_l.append(sel)
        vals_l.append(wt[sel])

    M = csr_matrix((np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
                   shape=(BANDS * nc, len(idx)))
    blocks = (M @ stat).reshape(BANDS, nc, -1)
    blocks /= np.sqrt(model["mass"][None, :, None] * max(1, len(x)))
    np.copysign(np.sqrt(np.abs(blocks)), blocks, out=blocks)
    energy = np.einsum("ijk,ijk->ij", blocks, blocks)
    blocks /= (2. + np.sqrt(energy))[:, :, None] ** .60
    flat = blocks.reshape(BANDS, -1)
    flat /= np.sqrt(np.einsum("ij,ij->i", flat, flat) + 1e-8)[:, None]
    return flat


def extract_image_samples(path, model):
    """Extract all GT positives + ~1-2 hard partials/shifted + ~1 background crop per image."""
    ann = list(objects(path))
    gt_items = [(b, CLASSES.index(c)) for c, b, d in ann if not d]
    diff_boxes = [b for _, b, d in ann if d]
    if not gt_items:
        return None
    image = read_image(path)
    h, w = image.shape[:2]
    wh = np.array([w, h])
    rng = np.random.default_rng(int(path.stem.replace("_", "")))
    gt_b = np.array([b for b, _ in gt_items], np.int32)
    gt_c = np.array([c for _, c in gt_items], np.int32)

    # 1. All GT positives (is_gt = True)
    boxes = [b for b in gt_b]
    cls = [c for c in gt_c]
    ious = [1.0] * len(gt_b)
    is_gt = [True] * len(gt_b)

    # 2. 1 hard jittered partial/shifted box (70%) OR 1 background proposal (30%) per image -> N ~ 47,800 (fast & lean!)
    if rng.random() < 0.65:
        gi = int(rng.integers(len(gt_b)))
        b0 = gt_b[gi]
        sz = b0[2:] - b0[:2]
        mid = b0[:2] + .5 * sz
        for _ in range(6):
            sc = np.exp(rng.normal(0, .38, 2) + rng.normal(0, .25))
            span = sz * sc
            c_new = mid + sz * rng.normal(0, .28, 2)
            jb = np.rint(np.hstack((c_new - .5 * span, c_new + .5 * span))).clip(0, [w, h, w, h]).astype(np.int32)
            if (jb[2:] - jb[:2] < 8).any():
                continue
            ov_all = iou(gt_b, jb)
            best_i = int(ov_all.argmax())
            q = float(ov_all[best_i])
            if diff_boxes and iou(diff_boxes, jb).max() >= max(.35, q):
                continue
            if .16 <= q <= .82:
                boxes.append(jb)
                cls.append(int(gt_c[best_i]))
                ious.append(q)
                is_gt.append(False)
                break
    else:
        raw = proposals(image)
        all_gt = np.array([b for _, b, _ in ann], np.int32)
        ov_bg = iou(raw[:, None], all_gt).max(1)
        bg_ids = np.flatnonzero(ov_bg < .20)
        if len(bg_ids):
            jb = raw[rng.choice(bg_ids)]
            if (jb[2:] - jb[:2] >= 8).all():
                boxes.append(jb)
                cls.append(N_CLS)
                ious.append(0.0)
                is_gt.append(False)

    feats = np.stack([np.rint(encode_6bands(image, b, model) * SCALE_Q).clip(-127, 127).astype(np.int8) for b in boxes])
    return feats, np.array(cls, np.int16), np.array(ious, np.float32), np.array(is_gt, bool)


def solve_dual_heads(X_int8, cls, ious, is_gt, n12_samples, workers):
    """Exact dual Gram matrix Cholesky solving BOTH Head A (pure 20-class) and Head B (detection+exact+iou)
    for BOTH heldout (VOC12-only) and combined (VOC12+07)!"""
    t0 = perf_counter()
    # Reorder into 4 clean contiguous blocks so submatrices are exact slices:
    #   [0:n12_gt]           = VOC12 GT
    #   [n12_gt:n12_all]     = VOC12 partials+bg
    #   [n12_all:n_gt_after] = VOC07 GT
    #   [n_gt_after:N]       = VOC07 partials+bg
    N = len(cls)
    is12 = np.arange(N) < n12_samples
    idx_12_gt = np.flatnonzero(is12 & is_gt)
    idx_12_ex = np.flatnonzero(is12 & ~is_gt)
    idx_07_gt = np.flatnonzero(~is12 & is_gt)
    idx_07_ex = np.flatnonzero(~is12 & ~is_gt)
    order = np.concatenate((idx_12_gt, idx_12_ex, idx_07_gt, idx_07_ex))
    logging.info("Block sizes: 12_gt=%d 12_ex=%d 07_gt=%d 07_ex=%d total=%d",
                 len(idx_12_gt), len(idx_12_ex), len(idx_07_gt), len(idx_07_ex), N)

    # Reorder in-place band by band? Easier: copy reordered metadata, index X via order when computing Gram
    cls = cls[order]
    ious = ious[order]
    n12_gt = len(idx_12_gt)
    n12_all = n12_gt + len(idx_12_ex)
    n07_gt = len(idx_07_gt)
    gt_all_idx = np.r_[np.arange(n12_gt), np.arange(n12_all, n12_all + n07_gt)]

    # Targets
    eye = np.eye(N_CLS + 1, dtype=np.float32)[:, :-1]
    Y_cls = eye[cls]  # (N, 20)
    conf = np.clip((ious - .15) / .35, 0., 1.)[:, None]
    Y_pres = Y_cls * conf                                    # (N, 20)
    Y_exact = Y_cls * (.45 * ious + .55 * (ious >= .55))[:, None]  # (N, 20)
    Y_agn = ious[:, None].astype(np.float32)                 # (N, 1)
    Y_det = np.hstack((Y_pres, Y_exact, Y_agn))              # (N, 41)

    D = X_int8.shape[2]
    # Means computed strictly on VOC12 GT (leak-free!)
    mean_gt = np.empty((BANDS, D), np.float32)
    mean_all = np.empty((BANDS, D), np.float32)

    def norm_band(bi, indices, mean):
        a = X_int8[bi, order[indices]].astype(np.float32)
        a /= SCALE_Q
        a -= mean
        a /= np.sqrt(np.einsum("ij,ij->i", a, a) + 1e-8)[:, None]
        return a

    # Solve Head A FIRST (4.5 GB Gram) then free it BEFORE allocating gram_det (9 GB)!
    gram_gt = np.zeros((len(gt_all_idx), len(gt_all_idx)), np.float32, order="F")
    with threadpool_limits(limits=min(workers, 48), user_api="blas"):
        for bi, w in enumerate(BAND_WEIGHTS):
            mean_gt[bi] = X_int8[bi, idx_12_gt].mean(0, dtype=np.float32) / SCALE_Q
            a_gt = norm_band(bi, gt_all_idx, mean_gt[bi])
            gram_gt = ssyrk(float(w), a_gt.T, beta=1., c=gram_gt, trans=1, lower=True, overwrite_c=True)
            del a_gt
            logging.info("Gram-A band %d/%d done in %.1fs", bi + 1, BANDS, perf_counter() - t0)
        gram_gt.flat[::len(gram_gt) + 1] += .70
    with threadpool_limits(limits=min(workers, 16), user_api="blas"):
        Y_gt_all = Y_cls[gt_all_idx]
        sol_A = {}
        for name, sz in [("heldout", n12_gt), ("combined", len(gt_all_idx))]:
            mat = gram_gt if sz == len(gt_all_idx) else gram_gt[:sz, :sz].copy(order="F")
            rate = Y_gt_all[:sz].mean(0)
            _, dual, err = sposv(mat, np.asfortranarray(Y_gt_all[:sz] - rate), lower=True, overwrite_a=True)
            assert err == 0
            sol_A[name] = (sz, rate, dual)
            del mat
            logging.info("Solved Head A %s (%d) in %.1fs", name, sz, perf_counter() - t0)
        del gram_gt

    # Now compute gram_det & solve Head B!
    gram_det = np.zeros((N, N), np.float32, order="F")
    with threadpool_limits(limits=min(workers, 48), user_api="blas"):
        for bi, w in enumerate(BAND_WEIGHTS):
            mean_all[bi] = X_int8[bi, order[:n12_all]].mean(0, dtype=np.float32) / SCALE_Q
            a_all = norm_band(bi, np.arange(N), mean_all[bi])
            gram_det = ssyrk(float(w), a_all.T, beta=1., c=gram_det, trans=1, lower=True, overwrite_c=True)
            del a_all
            logging.info("Gram-B band %d/%d done in %.1fs", bi + 1, BANDS, perf_counter() - t0)
        gram_det.flat[::N + 1] += .85
    with threadpool_limits(limits=min(workers, 16), user_api="blas"):
        sol_B = {}
        for name, sz in [("heldout", n12_all), ("combined", N)]:
            mat = gram_det if sz == N else gram_det[:sz, :sz].copy(order="F")
            bias_b = Y_det[:sz].mean(0)
            _, dual, err = sposv(mat, np.asfortranarray(Y_det[:sz] - bias_b), lower=True, overwrite_a=True)
            assert err == 0
            sol_B[name] = (sz, bias_b, dual)
            del mat
            logging.info("Solved Head B %s (%d) in %.1fs", name, sz, perf_counter() - t0)
        del gram_det

    with threadpool_limits(limits=min(workers, 40), user_api="blas"):
        # Reconstruct primal weights band by band!
        W_A = {name: [] for name in ("heldout", "combined")}
        W_B = {name: [] for name in ("heldout", "combined")}
        for bi, w in enumerate(BAND_WEIGHTS):
            a_gt = norm_band(bi, gt_all_idx, mean_gt[bi])
            for name, (sz, _, dual) in sol_A.items():
                W_A[name].append(((a_gt[:sz].T @ dual) * w).astype(np.float16))
            del a_gt
            a_all = norm_band(bi, np.arange(N), mean_all[bi])
            for name, (sz, _, dual) in sol_B.items():
                W_B[name].append(((a_all[:sz].T @ dual) * w).astype(np.float16))
            del a_all
            logging.info("Primal weights band %d/%d in %.1fs", bi + 1, BANDS, perf_counter() - t0)

    out = {}
    for name in ("heldout", "combined"):
        out[name] = dict(
            mean_gt=mean_gt.astype(np.float32),
            mean_all=mean_all.astype(np.float32),
            rate=sol_A[name][1].astype(np.float32),
            bias_b=sol_B[name][1].astype(np.float32),
            w_a=np.stack(W_A[name]),   # (6, D, 20) fp16
            w_b=np.stack(W_B[name]),   # (6, D, 41) fp16
        )
    return out


def classify_6bands(vectors, params):
    """vectors: (M, 6, D) float32 -> returns (headA_bands (M,6,20), headB_pres (M,20), headB_exact (M,20), headB_agn (M,))."""
    xa = vectors - params["mean_gt"]
    xa /= np.sqrt(np.einsum("ijk,ijk->ij", xa, xa) + 1e-8)[:, :, None]
    w_a = params["w_a"].astype(np.float32, copy=False)
    sa = np.stack([xa[:, i] @ w_a[i] for i in range(BANDS)], axis=1)
    sa /= np.sqrt(np.maximum(.001, params["rate"]))

    xb = vectors - params["mean_all"]
    xb /= np.sqrt(np.einsum("ijk,ijk->ij", xb, xb) + 1e-8)[:, :, None]
    w_b = params["w_b"].astype(np.float32, copy=False)
    sb_bands = np.stack([xb[:, i] @ w_b[i] for i in range(BANDS)], axis=1)
    sb = sb_bands.sum(1) + params["bias_b"]
    return sa, sb[:, :N_CLS], sb[:, N_CLS:2 * N_CLS], sb[:, 2 * N_CLS], sb_bands[:, :, :N_CLS], sb_bands[:, :, N_CLS:2 * N_CLS]


def main():
    t0 = perf_counter()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    OUT.mkdir(parents=True, exist_ok=True)
    train07, train12, val = development_sets(DATA, None, None)

    vocab_path = OUT / "vocab.npz"
    if vocab_path.is_file():
        vocab = load(vocab_path)
        logging.info("Reused vocab %s", vocab_path)
    else:
        vocab = fit_vocabulary(train12, workers)
        save(vocab_path, vocab)
        logging.info("Fitted & saved vocab in %.1fs", perf_counter() - t0)

    if not ((OUT / "heldout.npz").is_file() and (OUT / "combined.npz").is_file()):
        paths = train12 + train07
        n12_imgs = len(train12)
        D = WORDS * (2 * FULL_D + 1)
        # First pass streams straight into preallocated int8 arrays (max ~68k crops -> ~17 GB RAM)
        max_n = 52000
        X_buf = np.empty((BANDS, max_n, D), np.int8)
        cls_buf = np.empty(max_n, np.int16)
        iou_buf = np.empty(max_n, np.float32)
        gt_buf = np.empty(max_n, bool)
        off = 0
        n12_samples = 0
        for i, row in enumerate(map_images(extract_image_samples, paths, workers, model=vocab), 1):
            if row is not None:
                f, c, q, g = row
                m = len(c)
                if off + m > max_n:
                    raise RuntimeError(f"Buffer overflow {off+m} > {max_n}")
                X_buf[:, off:off + m] = f.transpose(1, 0, 2)
                cls_buf[off:off + m] = c
                iou_buf[off:off + m] = q
                gt_buf[off:off + m] = g
                off += m
            if i == n12_imgs:
                n12_samples = off
            if i % 2000 == 0 or i == len(paths):
                logging.info("Encoded %d/%d images -> %d crops in %.1fs", i, len(paths), off, perf_counter() - t0)
        models = solve_dual_heads(X_buf[:, :off], cls_buf[:off], iou_buf[:off], gt_buf[:off], n12_samples, workers)
        del X_buf
        for name, params in models.items():
            save(OUT / f"{name}.npz", params)
        logging.info("Saved heldout & combined crops_v2 models in %.1fs", perf_counter() - t0)

    # Quick validation accuracy sanity check on 200 val images (GT crops vs background)!
    params = load(OUT / "combined.npz")
    gt_ok = gt_tot = 0
    bg_scores, pos_scores = [], []
    dt_list = []
    for p in val[:200]:
        img = read_image(p)
        ann = list(objects(p))
        gt = [(b, CLASSES.index(c)) for c, b, d in ann if not d]
        if not gt:
            continue
        t1 = perf_counter()
        vecs = np.stack([encode_6bands(img, b, vocab) for b, _ in gt])
        sa, sp, se, sagn, _, _ = classify_6bands(vecs, params)
        dt_list.append((perf_counter() - t1) / len(gt))
        pred_cls = sa.sum(1).argmax(1)
        gt_cls = np.array([c for _, c in gt])
        gt_ok += int((pred_cls == gt_cls).sum())
        gt_tot += len(gt)
        pos_scores.extend(se[np.arange(len(gt)), gt_cls].tolist())
    logging.info("Val[:200] GT 20-class Top-1 accuracy=%.2f%% (%d/%d), mean exact_score=%.3f, per-crop time=%.3fs",
                 100 * gt_ok / gt_tot, gt_ok, gt_tot, np.mean(pos_scores), np.mean(dt_list))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        main()
