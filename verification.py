"""Score the most promising aligned windows with an independent object crop classifier."""

from functools import lru_cache
import logging

import cv2
import numpy as np
from scipy.linalg.blas import ssyrk
from scipy.linalg.lapack import sposv
from scipy.sparse import csr_matrix
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from checkpoints import features
from fisher import read_image
from regions import gradient_map, normalized
from voc import CLASSES, objects
from workers import map_images

SCALES = (10, 14, 20, 28, 40, 56)
MIRROR = np.arange(128).reshape(8, 4, 4)[[4, 3, 2, 1, 0, 7, 6, 5], :, ::-1].ravel()
COLOR = np.arange(12).reshape(3, 2, 2)[:, :, ::-1].ravel()


@lru_cache(maxsize=128)
def geometry(h, w):
    x, y = np.meshgrid(np.arange(2, w-1), np.arange(2, h-1))
    step = np.int32([-3, -1, 1, 3])
    ix = (x.ravel()[:, None]+step).clip(0, w-1)
    iy = (y.ravel()[:, None]+step).clip(0, h-1)
    u, v = 2*x.ravel()/w-1, 2*y.ravel()/h-1
    level = np.full(len(u), np.log(np.sqrt(w*h)/20))
    return iy, ix, np.column_stack((np.abs(u), v, u*u+v*v, level)).astype(np.float32)


def rootsift(grid):
    x = np.maximum(grid.reshape(-1, 128), 0.)
    x /= np.sqrt(np.einsum("ij,ij->i", x, x)[:, None]+400.)
    np.minimum(x, .23, out=x)
    x /= x.sum(1, keepdims=True)+.12
    return np.sqrt(x, out=x)


def patches(image, box, scales=SCALES):
    x, y, r, b = box
    width, height = r-x, b-y
    dx, dy = round(.11*width), round(.11*height)
    crop = image[max(0, y-dy):b+dy, max(0, x-dx):r+dx]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    ratio = np.clip(width/height, .35, 2.85)**.27
    near, far, color, position = [], [], [], []
    for level in scales:
        ny, nx = round(level/ratio), round(level*ratio)
        method = cv2.INTER_AREA if max(width, height) > 4*level else cv2.INTER_LINEAR
        frame = cv2.resize(lab, (nx*4, ny*4), interpolation=method)
        gray = cv2.GaussianBlur(frame[:, :, 0], (3, 3), .7)
        flow = gradient_map(gray, signed=True)
        hist = cv2.blur(cv2.blur(flow, (4, 4)), (4, 4))[2::4, 2::4]
        blocks = np.lib.stride_tricks.sliding_window_view(hist, (4, 4), axis=(0, 1))
        near.append(rootsift(blocks))
        iy, ix, loc = geometry(ny, nx)
        surround = cv2.blur(hist, (3, 3))[iy[:, :, None], ix[:, None, :]]
        far.append(rootsift(surround.transpose(0, 3, 1, 2)))
        channels = cv2.resize(frame, (nx, ny), interpolation=cv2.INTER_AREA).astype(np.float32)
        smooth = cv2.blur((channels-128.)/np.float32([68, 25, 25]), (2, 2))
        blocks = np.lib.stride_tricks.sliding_window_view(smooth, (4, 4), axis=(0, 1))
        color.append(blocks[:, :, :, 1::2, 1::2].reshape(-1, 12))
        position.append(loc)
    return tuple(np.vstack(v) for v in (near, far, color, position))


def sample(path):
    boxes = [b for _, b, diff in objects(path) if not diff]
    if not boxes:
        return
    rng = np.random.default_rng(int(path.stem.replace("_", "")))
    a, b, c, g = patches(read_image(path), boxes[rng.integers(len(boxes))])
    flip = rng.integers(2)
    idx = rng.choice(len(a), 160, replace=False)
    if flip:
        return a[idx][:, MIRROR], b[idx][:, MIRROR], c[idx][:, COLOR], g[idx]
    return a[idx], b[idx], c[idx], g[idx]


def project(data, model, flip=False):
    a, b, c, g = data

    def transform(x, key, order):
        center, projection = model[key], model["p"+key]
        if flip:
            center, projection = center[order], projection[order]
        return (x-center) @ projection

    near, far = transform(a, "a", MIRROR), transform(b, "b", MIRROR)
    color = transform(c, "c", COLOR)
    loc = (g-model["g"])/model["std"]
    return np.hstack((near, .8*color[:, :6], far, color[:, 6:], loc)).clip(-4., 4.)


def vocabulary(paths, workers):
    samples = map_images(sample, paths[:1600], workers)
    data = [np.vstack(r) for r in zip(*(v for v in samples if v is not None))]
    if not data:
        raise ValueError("The crop vocabulary needs non-difficult objects")
    logging.info("Fitting crop vocabulary from %d patches", len(data[0]))
    model = dict(g=data[3].mean(0), std=np.maximum(.001, data[3].std(0)))
    with threadpool_limits(limits=min(workers, 6), user_api="blas"):
        for x, key, width in zip(data[:3], "abc", (48, 24, 12), strict=True):
            pca = PCA(n_components=width, svd_solver="covariance_eigh").fit(x.astype(np.float64))
            var = pca.explained_variance_
            model[key] = pca.mean_.astype(np.float32)
            model["p"+key] = (pca.components_.T/np.sqrt(var+.005*var.mean()+1e-12)).astype(np.float32)
        x = project(data, model)
        z = x[:, :54]
        gmm = GaussianMixture(min(256, len(z)), covariance_type="diag", reg_covar=.12, random_state=42,
                              init_params="k-means++", max_iter=24, tol=.01).fit(z)
        votes = gmm.predict_proba(z)
        mass = votes.sum(0)[:, None]+1e-6
        centers = votes.T @ x/mass
        sigma = np.sqrt(np.maximum(votes.T @ (x*x)/mass-centers*centers, .01)+.12)
    centers[:, :54] = gmm.means_
    sigma[:, :54] = np.sqrt(gmm.covariances_)
    bias = np.log(gmm.weights_)-np.log(sigma[:, :54]).sum(1)-.5*((centers[:, :54]/sigma[:, :54])**2).sum(1)
    model.update(centers=centers, sigma=sigma, bias=bias, mass=gmm.weights_)
    return {k: v.astype(np.float32) for k, v in model.items()}


def encode(x, model):
    z = np.ascontiguousarray(x[:, :54])
    centers, sigma = model["centers"], model["sigma"]
    inv = 1/np.square(sigma[:, :54])
    logp = z @ (centers[:, :54]*inv).T - .5*(z*z) @ inv.T + model["bias"]
    rows = np.arange(len(z))
    first = logp.argmax(1)
    high = logp[rows, first].copy()
    logp[rows, first] = -np.inf
    second = logp.argmax(1)
    prob = 1/(1+np.exp((logp[rows, second]-high)/1.55))
    take = prob < .985
    ids = np.concatenate((first, second[take]))
    weights = np.concatenate((prob, 1-prob[take]))
    delta = (np.vstack((x, x[take]))-centers[ids])/sigma[ids]
    vectors = np.column_stack((np.full(len(ids), 2., np.float32), delta, (delta*delta-1)*.70710678))
    mapping = csr_matrix((weights, (ids, np.arange(len(ids)))), shape=(len(centers), len(ids)))
    f = mapping @ vectors
    f /= np.sqrt(model["mass"][:, None]*len(x))
    np.copysign(np.sqrt(np.abs(f)), f, out=f)
    f /= (2.+np.sqrt(np.einsum("ij,ij->i", f, f))[:, None])**.6
    return f.ravel()/(np.linalg.norm(f)+1.e-8)


def describe(image, box, model, scales=SCALES):
    data = patches(image, box, scales)
    x = np.vstack((project(data, model), project(data, model, True)))
    return encode(x, model)


def examples(path, model):
    items = [(box, CLASSES.index(c)) for c, box, d in objects(path) if not d]
    if not items:
        return
    frame = read_image(path)
    vectors = np.array([describe(frame, box, model) for box, _ in items], np.float16)
    return vectors, np.int32([c for _, c in items])


def solve(x, labels, mean, workers, partial=0):
    x -= mean
    x /= np.sqrt(np.einsum("ij,ij->i", x, x)[:, None]+1e-8)
    y = np.eye(len(CLASSES), dtype=np.float32)[labels]
    with threadpool_limits(limits=min(18, workers), user_api="blas"):
        gram = ssyrk(1., x.T, trans=1, lower=True)
    gram.flat[::len(gram)+1] += .8
    def fit_rows(matrix, count):
        rate = y[:count].mean(0)
        _, dual, error = sposv(matrix, np.asfortranarray(y[:count]-rate), lower=True, overwrite_a=True)
        if error:
            raise np.linalg.LinAlgError(f"Crop classifier Cholesky factorization failed ({error})")
        return dict(mean=mean, rate=rate, weights=x[:count].T @ dual)

    with threadpool_limits(limits=min(8, workers), user_api="blas"):
        extra = {}
        if partial:
            held = fit_rows(gram[:partial, :partial].copy(order="F"), partial)
            extra.update({"held_" + k: v for k, v in held.items()})
        return {**fit_rows(gram, len(labels)), **extra}


def fit(train07, train12, model, workers, cache=None, cross_fit=False):
    paths = train12+train07
    n12 = sum(not d for p in train12 for _, _, d in objects(p))
    size = n12+sum(not d for p in train07 for _, _, d in objects(p))
    width = len(model["centers"])*(1+2*model["centers"].shape[1])
    x = np.empty((size, width), np.float32)
    labels = np.empty(size, np.int32)
    rows = features(examples, paths, workers, cache, model=model)
    start = 0
    for i, row in enumerate(rows, 1):
        if row is not None:
            data, y = row
            x[start:start+len(y)] = data
            labels[start:start+len(y)] = y
            start += len(y)
        if i % 1000 == 0:
            logging.info("Encoded %d crops from %d images", start, i)
    logging.info("Fitting the object classifier on %d crops", size)
    result = solve(x, labels, x[:n12].mean(0), workers, n12 if cross_fit else 0)
    params = {"crop_"+k: v for k, v in model.items()}
    for k, v in result.items():
        params["held_crop_"+k[5:] if k.startswith("held_") else "crop_"+k] = v
    return params


def classify(image, boxes, model, scales):
    unique, inverse = np.unique(boxes, axis=0, return_inverse=True)
    data = np.vstack([describe(image, b, model, scales) for b in unique])[inverse]
    x = normalized(data-model["mean"])
    return (x @ model["weights"])/np.sqrt(np.maximum(model["rate"], .001))


def rescore(image, boxes, labels, scores, model, limit=6):
    params = {k[5:]: v for k, v in model.items() if k.startswith("crop_")}
    ids = np.argsort(-scores, kind="stable")[:limit]
    output = scores.copy()
    if len(ids):
        scales = SCALES[::2] if model.get("fast", False) else SCALES
        data = classify(image, boxes[ids], params, scales)
        z = data[np.arange(len(ids)), labels[ids]]
        gain = .25*z+1.1*(z-data.max(1))-.28
        p = np.minimum(.999999, scores[ids])
        weight = p*np.exp(np.clip(gain, -2., 2.))
        output[ids] = weight/(1-p+weight)
    return output
