"""Class and localization evidence from mirrored local gradient and texture statistics."""

from itertools import islice
import logging

import cv2
import numpy as np
from scipy.linalg.blas import ssyrk
from scipy.linalg.lapack import sposv
from scipy.sparse import csr_matrix
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

import templates
from fisher import read_image, vocabulary
from regions import proposals
from voc import CLASSES, iou, objects
from workers import map_images

WORDS = 104
WIDTH = 42
SIDE = 80
SITES = 128
SCALE = 1900.
N = len(CLASSES)


def frames(image, boxes):
    size = boxes[:, 2:]-boxes[:, :2]
    margins = np.rint(.125*size).astype(int)
    rects = np.hstack((boxes[:, :2]-margins, boxes[:, 2:]+margins))
    clipped = rects.clip(0, np.tile(image.shape[1::-1], 2))
    stack = np.empty((len(boxes), SIDE, SIDE, 3), np.uint8)
    for i, (x, y, r, b) in enumerate(clipped):
        patch = image[y:b, x:r]
        dx, dy, dr, db = clipped[i]-rects[i]
        if dx or dy or dr or db:
            patch = cv2.copyMakeBorder(patch, dy, -db, dx, -dr, cv2.BORDER_REPLICATE)
        mode = cv2.INTER_AREA if max(patch.shape[:2]) > SIDE else cv2.INTER_LINEAR
        cv2.resize(patch, (SIDE, SIDE), dst=stack[i], interpolation=mode)
    cuts = np.tile(np.float32([4, 4, SIDE-4, SIDE-4]), (len(boxes), 1))
    cuts[:, [1, 3]] += (np.arange(len(boxes))*SIDE)[:, None]
    field = templates._integral(stack.reshape(-1, SIDE, 3))
    return templates._grid(field, cuts, 20)


def sites(grid):
    # Reflect the right half so that all local appearances face the center.
    flipped = np.take(grid[:, :, ::-1], templates.MIRROR, axis=3)
    pair = np.stack((grid, flipped), axis=1).reshape(-1, 20, 20, 36)
    x = np.empty((len(pair), 16, 8, 13, 36), np.float32)
    for i, (y, col) in enumerate(np.ndindex(3, 3)):
        x[:, :, :, i] = pair[:, y+1:y+17, col+1:col+9]
    v = pair[:, 1:] + pair[:, :-1]
    avg = (v[:, :, 1:] + v[:, :, :-1])*.25
    for i, (y, col) in enumerate(((0, 0), (0, 3), (3, 0), (3, 3))):
        x[:, :, :, 9+i] = avg[:, y:y+16, col:col+8]
    x[:, :, :, 9:] *= 1.5
    return x.reshape(-1, 13*36)


def geometry(boxes):
    x, y = np.meshgrid((np.arange(8)+.5)/8, (np.arange(16)+.5)/8-1)
    loc = np.column_stack((3.5*(x.ravel()-.5), 1.8*y.ravel(), 3.2*y.ravel()**2-1,
                           2.2*np.abs(y.ravel())-1))
    xy = np.tile(loc.astype(np.float32), (2*len(boxes), 1))
    width, height = (boxes[:, 2:]-boxes[:, :2]).T
    aspect = np.log(width/height).clip(-2., 2.)
    size = np.log(np.sqrt(width*height)/90.).clip(-2., 2.)
    meta = np.repeat(np.float32(np.column_stack((aspect, size))), 2*SITES, axis=0)
    return np.hstack((xy, meta))


def samples(path):
    boxes = [b for _, b, d in objects(path) if not d]
    if not boxes:
        return
    rng = np.random.default_rng(int(path.stem.replace('_', '')))
    subset = rng.permutation(np.int32(boxes))[:3]
    idx = rng.choice(len(subset)*2*SITES, 176, replace=False)
    return sites(frames(read_image(path), subset))[idx], geometry(subset)[idx]


def codebook(paths, workers):
    rows = map_images(samples, paths[:1300], workers)
    x, geom = (np.vstack(v) for v in zip(*(r for r in rows if r is not None)))
    logging.info("Estimating relative landmark distributions from %d patches", len(x))
    with threadpool_limits(limits=min(8, workers), user_api='blas'):
        pca = PCA(WIDTH, whiten=True, svd_solver='covariance_eigh').fit(x.astype(np.float64))
        pca.explained_variance_ += .01*pca.explained_variance_[0] + 1.e-10
        z = pca.transform(x).astype(np.float32).clip(-4, 4)
        joint = np.hstack((z, geom))
        gmm = GaussianMixture(min(WORDS, len(x)), covariance_type='diag', reg_covar=.15, max_iter=24,
                              tol=.009, random_state=42, init_params='k-means++').fit(joint)
    return vocabulary(pca, gmm)


def describe(image, boxes, model):
    x = sites(frames(image, boxes))
    z = np.hstack((((x-model['offset']) @ model['projection']).clip(-4, 4), geometry(boxes)))
    centers, sigma = model['centers'], model['sigma']
    precision = 1./np.square(sigma)
    sim = z @ (centers*precision).T - .5*(z*z) @ precision.T + model['bias']
    i = np.arange(len(z))
    top = sim.argmax(1)
    high = sim[i, top].copy()
    sim[i, top] = -np.inf
    second = sim.argmax(1)
    w = 1/(1+np.exp((sim[i, second]-high)/1.6))
    w[w > .97] = 1.
    use = w < 1.
    ids = np.concatenate((top, second[use]))
    index = np.concatenate((i, i[use]))
    weight = np.concatenate((w, 1-w[use])) / np.sqrt(model['mass'][ids])
    delta = (z[index]-centers[ids])/sigma[ids]
    moment = np.column_stack((np.full(len(ids), 2., np.float32), delta, .70710678*(delta*delta-1)))
    table = csr_matrix((weight, ((index//SITES)*len(centers)+ids, np.arange(len(ids)))),
                       shape=(2*len(boxes)*len(centers), len(ids)))
    f = (table @ moment).reshape(len(boxes), 2, -1)
    np.copysign(np.sqrt(np.abs(f)), f, out=f)
    f /= np.sqrt(np.einsum('ijk,ijk->i', f, f)+1.e-6)[:, None, None]
    return f[:, 0]+f[:, 1], f[:, 0]-f[:, 1]


def windows(path, image):
    rng = np.random.default_rng(int(path.stem.replace('_', '')))
    wh = np.array(image.shape[1::-1])
    rows = list(objects(path))
    labels = np.array([CLASSES.index(c) for c, _, d in rows if not d])
    gt = np.int32([b for _, b, d in rows if not d]).reshape(-1, 4)
    if not len(gt):
        return
    raw = proposals(image)
    ov = iou(raw[:, None], np.int32([b for _, b, _ in rows])).max(1)
    candidates = [gt]
    for lo, hi, n in ((0., .14, 3), (.14, .34, 3)):
        pick = rng.permutation(np.flatnonzero((ov >= lo) & (ov < hi)))[:n]
        candidates.append(raw[pick])
    size = gt[:, 2:]-gt[:, :2]
    middle = gt[:, :2]+size*.5
    for width, center in ((.10, .045), (.21, .11), (.34, .18), (.48, .24)):
        scale = .68*rng.standard_normal(size.shape)+.7*rng.standard_normal((len(size), 1))
        span = size*np.exp(scale*width)
        mid = middle+size*center*rng.standard_normal(size.shape)
        extra = np.rint(np.hstack((mid-span*.5, mid+span*.5))).astype(int).clip(0, np.tile(wh, 2))
        candidates.append(extra[(extra[:, 2:]-extra[:, :2] >= 3).all(1)])
    boxes = np.vstack(candidates)
    overlaps = iou(boxes[:, None], gt)
    index = overlaps.argmax(1)
    q = overlaps[np.arange(len(index)), index]
    difficult = [b for _, b, d in rows if d]
    if difficult:
        keep = iou(boxes[:, None], np.int32(difficult)).max(1) < np.maximum(.32, q)
        boxes, index, q = boxes[keep], index[keep], q[keep]
    size = boxes[:, 2:]-boxes[:, :2]
    target = gt[index]
    shift = (target[:, :2]+target[:, 2:]-boxes[:, :2]-boxes[:, 2:])/(2*size)
    stretch = np.log((target[:, 2:]-target[:, :2])/size)
    delta = np.column_stack((shift.clip(-.6, .6), stretch.clip(-.85, .85)))
    return boxes, labels[index], q, delta


def examples(path, model):
    image = read_image(path)
    data = windows(path, image)
    if data is None:
        return
    boxes, labels, q, delta = data
    even, odd = map(np.vstack, zip(*(describe(image, boxes[i:i+16], model) for i in range(0, len(boxes), 16))))
    return (np.rint(even*SCALE).clip(-127, 127).astype(np.int8),
            np.rint(odd*SCALE).clip(-127, 127).astype(np.int8), labels, q, delta)


def targets(labels, quality, delta):
    y = np.eye(N, dtype=np.float32)[labels]
    confidence = np.clip((quality-.15)/.35, 0., 1.)
    present = (y*confidence[:, None]).astype(np.float32)
    exact = y*(.5*quality+.5*(quality>=.55))[:, None]
    # Regression targets vanish on background and opposite-category windows.
    loc = [present*d[:, None] for d in delta.T]
    return np.column_stack((present, exact, *loc[1:])).astype(np.float32), loc[0].astype(np.float32)


class Statistics:
    def __init__(self, width, n, intercept):
        self.intercept = intercept
        size = width+int(intercept)
        self.xx = np.zeros((size, size), dtype=np.float32, order='F')
        self.xy = np.zeros((size, N*n), dtype=np.float32)

    def update(self, x, y):
        a = np.empty((len(y), len(self.xx)), np.float32)
        a[:, :x.shape[1]] = x
        a[:, :x.shape[1]] /= SCALE
        if self.intercept:
            a[:, -1] = 1.
        self.xx = ssyrk(1., a.T, beta=1., c=self.xx, lower=True, overwrite_c=True)
        self.xy += a.T @ y

    def fit(self, alpha):
        mat = self.xx.copy(order='F')
        idx = np.arange(len(mat)-int(self.intercept))
        mat[idx, idx] += alpha
        _, coef, err = sposv(mat, self.xy, lower=True, overwrite_a=True)
        if err:
            raise np.linalg.LinAlgError(f"Landmark ridge factorization failed ({err})")
        return coef


def fit(train07, train12, model, workers):
    width = len(model['centers'])*(2*model['centers'].shape[1]+1)
    even = Statistics(width, 5, True)
    odd = Statistics(width, 1, False)
    result = {}
    for prefix, paths in [('held_', train12), ('', train07)]:
        stream = map_images(examples, paths, workers, model=model)
        seen = count = 0
        while batch := list(islice(stream, 128)):
            seen += len(batch)
            batch = [r for r in batch if r is not None]
            if not batch:
                continue
            a, b, labels, q, delta = (np.concatenate(v) for v in zip(*batch))
            y, dx = targets(labels, q, delta)
            with threadpool_limits(limits=min(workers, 8), user_api='blas'):
                even.update(a, y)
                odd.update(b, dx)
            count += len(a)
            if seen % 1024 == 0 or seen == len(paths):
                logging.info('%s learned %d landmark examples from %d/%d images', prefix, count, seen, len(paths))
        with threadpool_limits(limits=min(7, workers), user_api='blas'):
            result[prefix+'even'] = even.fit(4.)
            result[prefix+'odd'] = odd.fit(4.)
    return result


def scores(image, boxes, model):
    left, right = zip(*(describe(image, boxes[i:i+16], model) for i in range(0, len(boxes), 16)))
    a, b = np.vstack(left), np.vstack(right)
    values = (a @ model['even'][:-1] + model['even'][-1]).reshape(len(a), 5, N)
    return np.concatenate((values, (b @ model['odd'])[:, None, :]), axis=1)
