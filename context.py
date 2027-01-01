"""Image-level class evidence from a spatial pyramid of signed gradients."""

import logging

import cv2
import numpy as np
from scipy.linalg.blas import ssyrk
from scipy.linalg.lapack import sposv
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

import layout
from checkpoints import features as feature_batches
from fisher import GRID, fisher_integral, pool_boxes, power_normalize, read_image, residuals, vocabulary
from regions import gradient_map
from voc import CLASSES, objects
from workers import map_images

SCALES = (12, 17, 24, 34, 48, 67, 92)
WEIGHTS = np.float32([4, 1, 1, .5, .5, .5, .5, .5, .5]) / 9


def patches(image, *, dense=False):
    h, w = image.shape[:2]
    aspect = np.clip(w/h, .5, 2.)**.38
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    parts, bins = [], []
    for level in SCALES:
        ny, nx = round(level/aspect), round(level*aspect)
        frame = cv2.resize(lab, (4*nx, 4*ny), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(frame[:, :, 0], (3, 3), .65)
        grad = gradient_map(gray, signed=True)
        hist = cv2.blur(cv2.blur(grad, (4, 4)), (4, 4))[2::4, 2::4]
        color = cv2.resize(frame, (nx, ny), interpolation=cv2.INTER_AREA).astype(np.float32)
        color = (color-128) * np.float32([.0011, .003, .003])
        cells = np.dstack((hist, color))
        blocks = np.lib.stride_tricks.sliding_window_view(cells, (4, 4), axis=(0, 1))
        desc = np.maximum(blocks[:, :, :8].reshape(-1, 128), 0)
        desc /= np.sqrt(np.einsum("ij,ij->i", desc, desc)[:, None]+512)
        np.minimum(desc, .24, out=desc)
        desc /= desc.sum(1, keepdims=True) + .15
        core = blocks[:, :, 8:, 1:3, 1:3].reshape(-1, 3, 4)
        mean = core.mean(2)
        changes = (core - mean[:, :, None]).reshape(-1, 12)
        parts.append(np.hstack((np.sqrt(desc), 1.8*mean, 1.8*changes)))
        x, y = np.arange(2, nx-1), np.arange(2, ny-1)
        if dense:
            col, row = x*GRID//nx + 1, y*GRID//ny + 1
            bins.append((row[:, None]*(GRID+1) + col).ravel())
        else:
            bins.append((2*(x*2 >= nx) + (y[:, None]*2 >= ny)).ravel())
    return np.vstack(parts), np.concatenate(bins)


def sample(path):
    x, _ = patches(read_image(path))
    rng = np.random.default_rng(int(path.stem.replace("_", "")))
    return x[rng.choice(len(x), 256, replace=False)]


def codebook(paths, workers):
    rng = np.random.default_rng(42)
    subset = rng.choice(paths, min(len(paths), 640), replace=False)
    x = np.vstack(list(map_images(sample, subset, workers)))
    logging.info("Estimating the context vocabulary from %d patches", len(x))
    with threadpool_limits(limits=min(workers, 12), user_api="blas"):
        pca = PCA(48, whiten=True, svd_solver="covariance_eigh")
        z = pca.fit_transform(x.astype(np.float64)).astype(np.float32)
        mixture = GaussianMixture(192, covariance_type="diag", random_state=42,
                                  init_params="k-means++", reg_covar=.035, tol=.01, max_iter=40)
        mixture.fit(z)
    return vocabulary(pca, mixture)


def pyramid(image, model):
    local, bins = patches(image)
    keys, values = residuals(local, model, bins, min_weight=.02)
    n = len(model["centers"])
    quadrants = np.zeros((4*n, values.shape[1]), np.float32)
    quadrants[keys] = values
    tl, bl, tr, br = quadrants.reshape(4, -1)
    top, bottom = tl + tr, bl + br
    blocks = np.vstack((top+bottom, top, bottom, tl+bl, tr+br, tl, bl, tr, br))
    return power_normalize(blocks)


def extract(path, model):
    y = np.zeros(len(CLASSES), np.int8)
    for name, _, difficult in objects(path):
        i = CLASSES.index(name)
        if y[i] != 1:
            y[i] = -1 if difficult else 1
    return pyramid(read_image(path), model).astype(np.float16), y


def solve(kernel, labels, workers, extra=None):
    count = len(labels)
    rate = (labels == 1).sum(0) / np.maximum(1, (labels >= 0).sum(0))
    targets = np.where(labels < 0, 0., labels-rate).astype(np.float32, order="F")
    if extra is not None:
        targets = np.asfortranarray(np.hstack((targets, extra)))
        rate = np.r_[rate, np.zeros(extra.shape[1])]
    kernel.flat[::count+1] += .6
    with threadpool_limits(limits=min(workers, 6), user_api="blas"):
        _, dual, error = sposv(kernel, targets, lower=True, overwrite_a=True, overwrite_b=True)
    if error:
        raise np.linalg.LinAlgError(f"Context Cholesky factorization failed ({error})")
    return dual, rate.astype(np.float32)


def fit(paths, n07, workers, vocabulary, cache=None, spatial=False, paired=False):
    model = vocabulary.copy()
    labels = np.empty((len(paths), len(CLASSES)), np.int8)
    rows = feature_batches(extract, paths, workers, cache, model=model)
    for i, (features, y) in enumerate(rows):
        if i == 0:
            parts = np.empty((len(features), len(paths), features.shape[1]), np.float16)
        parts[:, i], labels[i] = features, y
        if (i+1) % 1000 == 0:
            logging.info("Context descriptors %d/%d", i+1, len(paths))

    # The lower triangle contains both training kernels and the cross-split similarities.
    extra, held = None, None
    if spatial:
        targets = np.stack([layout.targets(path) for path in paths])
        with threadpool_limits(limits=min(workers, 6), user_api="blas"):
            extra, params = layout.compress(targets)
            held, partial = layout.compress(targets[n07:])
        model.update(params)
    kernel = np.zeros((len(paths), len(paths)), np.float32, order="F")
    centers = []
    with threadpool_limits(limits=workers, user_api="blas"):
        for block, weight in zip(parts, WEIGHTS):
            x = block.astype(np.float32)
            centers.append(x.mean(0))
            x -= centers[-1]
            kernel = ssyrk(weight, x.T, beta=1., c=kernel, trans=1, lower=1, overwrite_c=True)
        holdout, bias = solve(kernel[n07:, n07:].copy(order="F"), labels[n07:], workers, held)
        scores = kernel[n07:, :n07].T @ holdout + bias
        if spatial:
            scores = layout.expand(scores, partial)
        held_bias = bias
        dual, bias = solve(kernel, labels, workers, extra)
        coefficients, held_weights = [], []
        for block, center, weight in zip(parts, centers, WEIGHTS):
            x = block.astype(np.float32)
            x -= center
            coef = (x.T @ dual) * weight
            coefficients.append(coef)
            bias -= center @ coef
            if paired:
                partial_coef = (x[n07:].T @ holdout) * weight
                held_weights.append(partial_coef)
                held_bias -= center @ partial_coef
    model.update(weights=np.vstack(coefficients), intercept=bias)
    out = {"scene_" + name: value for name, value in model.items()}
    if paired:
        # Held-out crop predictions need a scene model fitted without VOC07 labels.
        params = dict(vocabulary, weights=np.vstack(held_weights), intercept=held_bias)
        if spatial:
            params.update(partial)
        out.update({"held_scene_"+k: v for k, v in params.items()})
    return out, scores


def parameters(model):
    return {k[6:]: v for k, v in model.items() if k.startswith("scene_")}


def field(image, params):
    local, bins = patches(image, dense=True)
    return fisher_integral(local, params, bins, min_weight=.02)


def predict(image, model, integral=None):
    params = parameters(model)
    if integral is None:
        pooled = pyramid(image, params)
    else:
        windows = np.float32([[0, 0, 1, 1], [0, 0, 1, .5], [0, .5, 1, 1],
                              [0, 0, .5, 1], [.5, 0, 1, 1], [0, 0, .5, .5],
                              [0, .5, .5, 1], [.5, 0, 1, .5], [.5, .5, 1, 1]])
        pooled = pool_boxes(integral, windows)
    scores = pooled.ravel() @ params["weights"] + params["intercept"]
    return layout.expand(scores, params) if "layout_matrix" in params else scores
