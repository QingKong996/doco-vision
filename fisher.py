"""Pooled local Fisher vectors with a codebook learned only on detection training images."""

import logging
from functools import lru_cache

import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from regions import aligned_hog, gradient_map, image_grid, normalized
from workers import map_images

SIDE = 256
GRID = 24
SCALES = (10, 16, 24, 36, 52)


class ImageError(ValueError):
    """The image could not be opened or decoded."""


def read_image(path, *, ignore_orientation=True):
    if isinstance(path, np.ndarray):
        if path.ndim != 3 or path.shape[2] != 3 or not path.size or path.dtype != np.uint8:
            raise ImageError("Expected a nonempty H x W x 3 uint8 BGR image")
        return np.ascontiguousarray(path)
    flags = cv2.IMREAD_COLOR
    if ignore_orientation:
        flags |= cv2.IMREAD_IGNORE_ORIENTATION
    try:
        image = cv2.imread(str(path), flags)
    except cv2.error as error:
        raise ImageError(f"Cannot read {path}") from error
    if image is None:
        raise ImageError(f"Cannot read {path}")
    return image


def patches(image):
    square = image_grid(image, SIDE)
    grad = gradient_map(square)
    lab = cv2.cvtColor(square, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab -= 128
    lab *= np.float32([.001, .003, .003])
    channels = cv2.integral(np.dstack((grad, lab)), sdepth=cv2.CV_32F)
    parts = []
    for n in SCALES:
        cuts = np.rint(np.linspace(0, SIDE, n+1)).astype(np.int32)
        lengths = np.diff(cuts).astype(np.float32)
        values = channels[cuts[:, None], cuts[None, :]]
        cells = np.diff(np.diff(values, axis=0), axis=1)
        cells /= (lengths[:, None]*lengths)[..., None]
        blocks = np.lib.stride_tricks.sliding_window_view(cells, (4, 4), axis=(0, 1))
        hist = blocks[:, :, :8].reshape(-1, 128)
        hist = normalized(np.sqrt(np.maximum(hist, 0)))
        color = blocks[:, :, 8:, 1:3, 1:3].reshape(-1, 12)
        parts.append(np.hstack((hist, color)))
    return np.vstack(parts), channels[:, :, :8]


def sample(path):
    hist, _ = patches(read_image(path))
    seed = int(path.stem.replace("_", ""))
    return hist[np.random.default_rng(seed).choice(len(hist), 160, replace=False)]


def codebook(paths, workers):
    rng = np.random.default_rng(42)
    chosen = rng.choice(paths, min(len(paths), 512), replace=False)
    local = np.vstack(list(map_images(sample, chosen, workers)))
    logging.info("Estimating a visual vocabulary from %d training patches", len(local))
    with threadpool_limits(limits=workers):
        pca = PCA(40, whiten=True, svd_solver="covariance_eigh")
        z = pca.fit_transform(local.astype(np.float64))
        mixture = GaussianMixture(n_components=64, covariance_type="diag", random_state=42,
                                  reg_covar=.02, tol=.005, max_iter=50).fit(z)
    return vocabulary(pca, mixture)


def vocabulary(pca, mixture):
    sigma = np.sqrt(mixture.covariances_)
    bias = np.log(mixture.weights_) - np.log(sigma).sum(1)
    bias -= .5 * ((mixture.means_/sigma)**2).sum(1)
    params = dict(offset=pca.mean_, projection=pca.components_.T/np.sqrt(pca.explained_variance_),
                  centers=mixture.means_, sigma=sigma, bias=bias, mass=mixture.weights_)
    return {name: array.astype(np.float32) for name, array in params.items()}


@lru_cache(maxsize=1)
def patch_bins():
    bins = []
    for n in SCALES:
        index = (np.arange(2, n-1) * GRID // n).astype(np.int32) + 1
        bins.append((index[:, None]*(GRID+1) + index).ravel())
    return np.concatenate(bins)


def residuals(local, model, bins, min_weight=0.):
    z = (local - model["offset"]) @ model["projection"]
    centers, sigma = model["centers"], model["sigma"]
    precision = 1 / (sigma*sigma)
    logp = z @ (centers * precision).T - .5 * (z*z) @ precision.T + model["bias"]
    rows = np.arange(len(z))
    best = logp.argmax(axis=1)
    maximum = logp[rows, best].copy()
    logp[rows, best] = -np.inf
    second = logp.argmax(axis=1)
    weight = 1 / (1 + np.exp(logp[rows, second] - maximum))
    keep = np.flatnonzero(weight <= 1-min_weight) if min_weight else slice(None)
    words = np.concatenate((best, second[keep]))
    residual = (np.vstack((z, z[keep])) - centers[words]) / sigma[words]
    values = np.column_stack((np.ones(len(words), dtype=np.float32), residual,
                              (residual*residual-1)*.70710678))
    values *= (np.concatenate((weight, 1-weight[keep])) / np.sqrt(model["mass"][words]))[:, None]
    index = np.concatenate((bins, bins[keep])) * len(centers) + words
    order = index.argsort(kind="stable")
    keys = index[order]
    first = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    return keys[first], np.add.reduceat(values[order], first, axis=0)


def fisher_integral(local, model, bins=None, min_weight=0.):
    keys, values = residuals(local, model, patch_bins() if bins is None else bins, min_weight)
    field = np.zeros(((GRID+1)**2 * len(model["centers"]), values.shape[1]), np.float32)
    field[keys] = values
    field = field.reshape(GRID+1, GRID+1, -1)
    for i in range(1, GRID+1):
        field[i] += field[i-1]
    for j in range(1, GRID+1):
        field[:, j] += field[:, j-1]
    return field


def pool_boxes(field, xy):
    left, top = np.floor(xy[:, :2] * GRID).astype(np.int32).T
    right, bottom = np.ceil(xy[:, 2:] * GRID).astype(np.int32).T
    features = field[bottom, right]
    features -= field[top, right]
    features -= field[bottom, left]
    features += field[top, left]
    return power_normalize(features)


def pooled_scores(field, xy, weights):
    # Nearby windows often hit the same cells. Sort by corners to reuse cache lines.
    x, y = np.floor(xy[:, :2]*GRID).astype(np.int32).T
    r, b = np.ceil(xy[:, 2:]*GRID).astype(np.int32).T
    stride = GRID+1
    corners = np.column_stack((b*stride+r, y*stride+r, b*stride+x, y*stride+x))
    unique, inverse = np.unique(corners, axis=0, return_inverse=True)
    table = field.reshape(stride*stride, -1)
    batch = min(64, max(8, 300000//table.shape[1]))
    block = np.empty((batch, table.shape[1]), np.float32)
    scratch = np.empty_like(block)
    scores = np.empty((len(unique), weights.shape[1]), np.float32)
    for start in range(0, len(unique), batch):
        ids = unique[start:start+batch]
        buf, tmp = block[:len(ids)], scratch[:len(ids)]
        table.take(ids[:, 0], axis=0, out=buf, mode="clip")
        for j in (1, 2):
            table.take(ids[:, j], axis=0, out=tmp, mode="clip")
            buf -= tmp
        table.take(ids[:, 3], axis=0, out=tmp, mode="clip")
        buf += tmp
        np.abs(buf, out=tmp)
        np.sqrt(tmp, out=tmp)
        np.copysign(tmp, buf, out=buf)
        buf /= np.sqrt(np.einsum("ij,ij->i", buf, buf)[:, None]+1e-8)
        scores[start:start+batch] = buf @ weights
    return scores[inverse]


def power_normalize(features):
    root = np.abs(features)
    np.sqrt(root, out=root)
    np.copysign(root, features, out=features)
    return normalized(features)


def describe(image, boxes, model):
    h, w = image.shape[:2]
    xy = boxes / np.float32([w, h, w, h])
    local, gradients = patches(image)
    field = fisher_integral(local, model)
    parts = np.float32([[0, 0, 1, 1], [0, 0, 1, .5], [0, .5, 1, 1],
                        [0, 0, .5, 1], [.5, 0, 1, 1]])
    scene = pool_boxes(field, parts)
    scene[0] *= 2
    hog = aligned_hog(gradients, xy*SIDE)
    pad = (xy[:, 2:] - xy[:, :2]) / 6
    external = np.hstack((xy[:, :2] - pad, xy[:, 2:] + pad)).clip(0, 1)
    wide = aligned_hog(gradients, external*SIDE, cells=8)
    return field, xy, np.hstack((hog, wide)), scene.ravel() / np.sqrt(np.float32(8))
