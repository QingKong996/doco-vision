"""Experiment 6: High-resolution `landmarks_v2` (96x96 -> 24x24 mirrored HOG+LBP+Lab Fisher grid,
192 GMM words, 7 multi-task targets: [present, exact55, exact70, dy, dw, dh, dx]) trained
strictly leak-free (`held_` on VOC12, `full` on VOC12+07) via exact streaming Cholesky!
Zero gradient descent, ~25MB final model, ~3 min on 24-32 cores."""
from itertools import islice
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
from fisher import read_image, vocabulary
from regions import proposals
from workers import map_images
import templates

DATA = "data/VOCdevkit"
OUT = Path("runs/exp/landmarks_v2")
WORDS = 192
WIDTH = 48
SIDE = 96
GRID = 24
SITES = 20 * 10  # 20 rows x 10 mirrored cols (left half of 24x24 after 3x3 & 2x2 border)
SCALE = 1900.
N = len(CLASSES)


def frames(image, boxes):
    size = boxes[:, 2:] - boxes[:, :2]
    margins = np.rint(.14 * size).astype(int)
    rects = np.hstack((boxes[:, :2] - margins, boxes[:, 2:] + margins))
    clipped = rects.clip(0, np.tile(image.shape[1::-1], 2))
    stack = np.empty((len(boxes), SIDE, SIDE, 3), np.uint8)
    for i, (x, y, r, b) in enumerate(clipped):
        patch = image[y:b, x:r]
        dx, dy, dr, db = clipped[i] - rects[i]
        if dx or dy or dr or db:
            patch = cv2.copyMakeBorder(patch, dy, -db, dx, -dr, cv2.BORDER_REPLICATE)
        mode = cv2.INTER_AREA if max(patch.shape[:2]) > SIDE else cv2.INTER_LINEAR
        cv2.resize(patch, (SIDE, SIDE), dst=stack[i], interpolation=mode)
    cuts = np.tile(np.float32([4, 4, SIDE - 4, SIDE - 4]), (len(boxes), 1))
    cuts[:, [1, 3]] += (np.arange(len(boxes)) * SIDE)[:, None]
    field = templates._integral(stack.reshape(-1, SIDE, 3))
    return templates._grid(field, cuts, GRID)  # (B, 24, 24, 36)


def sites(grid):
    flipped = np.take(grid[:, :, ::-1], templates.MIRROR, axis=3)
    pair = np.stack((grid, flipped), axis=1).reshape(-1, GRID, GRID, 36)
    # 20 x 10 sites on left half (cols 0..9, rows 0..19) using 3x3 inner + 4 coarse 2x2 surround
    x = np.empty((len(pair), 20, 10, 13, 36), np.float32)
    for i, (y, col) in enumerate(np.ndindex(3, 3)):
        x[:, :, :, i] = pair[:, y + 1:y + 21, col + 1:col + 11]
    v = pair[:, 1:] + pair[:, :-1]
    avg = (v[:, :, 1:] + v[:, :, :-1]) * .25
    for i, (y, col) in enumerate(((0, 0), (0, 3), (3, 0), (3, 3))):
        x[:, :, :, 9 + i] = avg[:, y:y + 20, col:col + 10]
    x[:, :, :, 9:] *= 1.5
    return x.reshape(-1, 13 * 36)


def geometry(boxes):
    x, y = np.meshgrid((np.arange(10) + .5) / 10., (np.arange(20) + .5) / 10. - 1.)
    loc = np.column_stack((
        3.5 * (x.ravel() - .5), 1.8 * y.ravel(),
        3.2 * y.ravel() ** 2 - 1., 2.2 * np.abs(y.ravel()) - 1.,
    ))
    xy = np.tile(loc.astype(np.float32), (2 * len(boxes), 1))
    width, height = (boxes[:, 2:] - boxes[:, :2]).T
    aspect = np.log(width / height).clip(-2., 2.)
    size = np.log(np.sqrt(width * height) / 90.).clip(-2., 2.)
    meta = np.repeat(np.float32(np.column_stack((aspect, size))), 2 * SITES, axis=0)
    return np.hstack((xy, meta))


def samples(path):
    boxes = [b for _, b, d in objects(path) if not d]
    if not boxes:
        return None
    rng = np.random.default_rng(int(path.stem.replace("_", "")))
    subset = rng.permutation(np.int32(boxes))[:3]
    idx = rng.choice(len(subset) * 2 * SITES, 200, replace=False)
    return sites(frames(read_image(path), subset))[idx], geometry(subset)[idx]


def fit_codebook(paths, workers):
    rng = np.random.default_rng(42)
    chosen = rng.choice(paths, min(1800, len(paths)), replace=False)
    rows = map_images(samples, chosen, workers)
    x, geom = (np.vstack(v) for v in zip(*(r for r in rows if r is not None)))
    logging.info("Fitting landmarks_v2 codebook (192 words) from %d patches", len(x))
    with threadpool_limits(limits=min(16, workers), user_api="blas"):
        pca = PCA(WIDTH, whiten=True, svd_solver="covariance_eigh").fit(x.astype(np.float64))
        pca.explained_variance_ += .01 * pca.explained_variance_[0] + 1e-10
        z = pca.transform(x).astype(np.float32).clip(-4., 4.)
        joint = np.hstack((z, geom))
        gmm = GaussianMixture(WORDS, covariance_type="diag", reg_covar=.15, max_iter=26,
                              tol=.008, random_state=42, init_params="k-means++").fit(joint)
    return vocabulary(pca, gmm)


def describe(image, boxes, model):
    x = sites(frames(image, boxes))
    z = np.hstack((((x - model["offset"]) @ model["projection"]).clip(-4., 4.), geometry(boxes)))
    centers, sigma = model["centers"], model["sigma"]
    precision = 1. / np.square(sigma)
    sim = z @ (centers * precision).T - .5 * (z * z) @ precision.T + model["bias"]
    i = np.arange(len(z))
    top = sim.argmax(1)
    high = sim[i, top].copy()
    sim[i, top] = -np.inf
    second = sim.argmax(1)
    w = 1. / (1. + np.exp((sim[i, second] - high) / 1.6))
    w[w > .97] = 1.
    use = w < 1.
    ids = np.concatenate((top, second[use]))
    index = np.concatenate((i, i[use]))
    weight = np.concatenate((w, 1. - w[use])) / np.sqrt(model["mass"][ids])
    delta = (z[index] - centers[ids]) / sigma[ids]
    moment = np.column_stack((np.full(len(ids), 2., np.float32), delta, .70710678 * (delta * delta - 1.)))
    table = csr_matrix((weight, ((index // SITES) * len(centers) + ids, np.arange(len(ids)))),
                       shape=(2 * len(boxes) * len(centers), len(ids)))
    f = (table @ moment).reshape(len(boxes), 2, -1)
    np.copysign(np.sqrt(np.abs(f)), f, out=f)
    f /= np.sqrt(np.einsum("ijk,ijk->i", f, f) + 1e-6)[:, None, None]
    return f[:, 0] + f[:, 1], f[:, 0] - f[:, 1]


def windows(path, image):
    rng = np.random.default_rng(int(path.stem.replace("_", "")))
    wh = np.array(image.shape[1::-1])
    rows = list(objects(path))
    labels = np.array([CLASSES.index(c) for c, _, d in rows if not d])
    gt = np.int32([b for _, b, d in rows if not d]).reshape(-1, 4)
    if not len(gt):
        return None
    raw = proposals(image)
    ov = iou(raw[:, None], np.int32([b for _, b, _ in rows])).max(1)
    candidates = [gt]
    for lo, hi, n in ((0., .14, 4), (.14, .34, 4)):
        pick = rng.permutation(np.flatnonzero((ov >= lo) & (ov < hi)))[:n]
        candidates.append(raw[pick])
    size = gt[:, 2:] - gt[:, :2]
    middle = gt[:, :2] + size * .5
    for width, center in ((.08, .035), (.18, .09), (.30, .16), (.45, .23)):
        scale = .68 * rng.standard_normal(size.shape) + .7 * rng.standard_normal((len(size), 1))
        span = size * np.exp(scale * width)
        mid = middle + size * center * rng.standard_normal(size.shape)
        extra = np.rint(np.hstack((mid - span * .5, mid + span * .5))).astype(int).clip(0, np.tile(wh, 2))
        candidates.append(extra[(extra[:, 2:] - extra[:, :2] >= 3).all(1)])
    boxes = np.vstack(candidates)
    overlaps = iou(boxes[:, None], gt)
    index = overlaps.argmax(1)
    q = overlaps[np.arange(len(index)), index]
    difficult = [b for _, b, d in rows if d]
    if difficult:
        keep = iou(boxes[:, None], np.int32(difficult)).max(1) < np.maximum(.32, q)
        boxes, index, q = boxes[keep], index[keep], q[keep]
    size = boxes[:, 2:] - boxes[:, :2]
    target = gt[index]
    shift = (target[:, :2] + target[:, 2:] - boxes[:, :2] - boxes[:, 2:]) / (2 * size)
    stretch = np.log((target[:, 2:] - target[:, :2]) / size)
    delta = np.column_stack((shift.clip(-.6, .6), stretch.clip(-.85, .85)))
    return boxes, labels[index], q, delta


def examples(path, model):
    image = read_image(path)
    data = windows(path, image)
    if data is None:
        return None
    boxes, labels, q, delta = data
    even, odd = map(np.vstack, zip(*(describe(image, boxes[i:i + 16], model) for i in range(0, len(boxes), 16))))
    return (np.rint(even * SCALE).clip(-127, 127).astype(np.int8),
            np.rint(odd * SCALE).clip(-127, 127).astype(np.int8), labels, q, delta)


def targets(labels, quality, delta):
    y = np.eye(N, dtype=np.float32)[labels]
    confidence = np.clip((quality - .15) / .35, 0., 1.)
    present = (y * confidence[:, None]).astype(np.float32)
    exact55 = y * (.5 * quality + .5 * (quality >= .55))[:, None]
    exact70 = y * (.3 * quality + .7 * (quality >= .70))[:, None]
    loc = [present * d[:, None] for d in delta.T]
    # 6 even groups: present, exact55, exact70, dy, dw, dh; 1 odd group: dx
    return np.column_stack((present, exact55, exact70, *loc[1:])).astype(np.float32), loc[0].astype(np.float32)


class Statistics:
    def __init__(self, width, n, intercept):
        self.intercept = intercept
        size = width + int(intercept)
        self.xx = np.zeros((size, size), dtype=np.float32, order="F")
        self.xy = np.zeros((size, N * n), dtype=np.float32)

    def update(self, x, y):
        a = np.empty((len(y), len(self.xx)), np.float32)
        a[:, :x.shape[1]] = x
        a[:, :x.shape[1]] /= SCALE
        if self.intercept:
            a[:, -1] = 1.
        self.xx = ssyrk(1., a.T, beta=1., c=self.xx, lower=True, overwrite_c=True)
        self.xy += a.T @ y

    def fit(self, alpha):
        mat = self.xx.copy(order="F")
        idx = np.arange(len(mat) - int(self.intercept))
        mat[idx, idx] += alpha
        _, coef, err = sposv(mat, self.xy, lower=True, overwrite_a=True)
        if err:
            raise np.linalg.LinAlgError(f"Landmark_v2 Cholesky failed ({err})")
        return coef


def scores(image, boxes, model):
    left, right = zip(*(describe(image, boxes[i:i + 16], model) for i in range(0, len(boxes), 16)))
    a, b = np.vstack(left), np.vstack(right)
    values = (a @ model["even"][:-1] + model["even"][-1]).reshape(len(a), 6, N)
    return np.concatenate((values, (b @ model["odd"])[:, None, :]), axis=1)  # (M, 7, 20)


def main():
    t0 = perf_counter()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 28
    OUT.mkdir(parents=True, exist_ok=True)
    train07, train12, _ = development_sets(DATA, None, None)

    vpath = OUT / "vocab.npz"
    if vpath.is_file():
        vocab = load(vpath)
    else:
        vocab = fit_codebook(train12, workers)
        save(vpath, vocab)
        logging.info("Fitted landmarks_v2 vocab in %.1fs", perf_counter() - t0)

    width = len(vocab["centers"]) * (2 * vocab["centers"].shape[1] + 1)  # 192 * 109 = 20928
    logging.info("landmarks_v2 primal feature width = %d", width)
    even = Statistics(width, 6, True)
    odd = Statistics(width, 1, False)
    result = {}
    for prefix, paths in [("held_", train12), ("", train07)]:
        stream = map_images(examples, paths, workers, model=vocab)
        seen = count = 0
        while batch := list(islice(stream, 128)):
            seen += len(batch)
            batch = [r for r in batch if r is not None]
            if not batch:
                continue
            a, b, labels, q, delta = (np.concatenate(v) for v in zip(*batch))
            y, dx = targets(labels, q, delta)
            with threadpool_limits(limits=min(workers, 16), user_api="blas"):
                even.update(a, y)
                odd.update(b, dx)
            count += len(a)
            if seen % 2048 == 0 or seen == len(paths):
                logging.info("%s learned %d examples from %d/%d images in %.1fs",
                             prefix or "full_", count, seen, len(paths), perf_counter() - t0)
        with threadpool_limits(limits=min(16, workers), user_api="blas"):
            result[prefix + "even"] = even.fit(5.0).astype(np.float32)
            result[prefix + "odd"] = odd.fit(5.0).astype(np.float32)
            logging.info("Solved %s Cholesky in %.1fs", prefix or "full_", perf_counter() - t0)
    save(OUT / "coefficients.npz", result)
    logging.info("Saved landmarks_v2 coefficients in %.1fs", perf_counter() - t0)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        main()
