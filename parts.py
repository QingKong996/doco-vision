"""Local appearance statistics on an object-aligned grid of color and gradient cells."""

import logging

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

import checkpoints
from fisher import read_image, vocabulary
from fitting import RidgeFit, fit_splits
from regions import proposals
from templates import grids, MIRROR
from voc import CLASSES, iou, objects
from workers import map_images

WORDS, PART_DIM = 96, 36
MOMENTS = 2*PART_DIM+7
DIM = WORDS*MOMENTS+2*5*5*36+4


def positions():
    u, v = np.meshgrid(np.arange(-3, 4, dtype=np.float32)/3, np.arange(-3, 4, dtype=np.float32)/3)
    return np.column_stack((u.ravel(), v.ravel(), (u*u).ravel()-.44, (v*v).ravel()-.44,
                            (u*v).ravel(), (np.abs(u)+np.abs(v)).ravel()-1.14))


POSITION = positions()


def mirror(grid):
    return np.take(grid[:, :, ::-1], MIRROR, axis=3)


def blocks(grid):
    pairs = grid[:, 1:] + grid[:, :-1]
    avg = .25*(pairs[:, :, 1:] + pairs[:, :, :-1])
    x = np.empty((len(grid), 7, 7, 288), np.float32)
    core = x[..., :144].reshape(len(grid), 7, 7, 36, 4)
    for i, (y, col) in enumerate(((1, 1), (1, 2), (2, 1), (2, 2))):
        core[:, :, :, :, i] = grid[:, y:y+7, col:col+7]
    for i, (y, col) in enumerate(((0, 0), (0, 2), (2, 0), (2, 2))):
        x[..., 144+36*i:180+36*i] = avg[:, y:y+7, col:col+7]
    return x.reshape(-1, 288)


def sample(path):
    rng = np.random.default_rng(int(path.stem.replace("_", "")))
    image = read_image(path)
    boxes = proposals(image)
    gt = [b for _, b, d in objects(path) if not d]
    regions = gt[:4] + list(boxes[rng.choice(len(boxes), min(len(boxes), 3), replace=False)])
    grid = grids(image, regions)
    return blocks(mirror(grid) if rng.random() < .5 else grid)


def codebook(paths, workers):
    chosen = np.random.default_rng(42).choice(paths, min(980, len(paths)), replace=False)
    x = np.vstack(list(map_images(sample, chosen, workers)))
    logging.info("Fitting a vocabulary of object parts from %d samples", len(x))
    with threadpool_limits(limits=min(8, workers), user_api="blas"):
        pca = PCA(n_components=PART_DIM, svd_solver="covariance_eigh", whiten=True)
        z = pca.fit_transform(x.astype(np.float64)).astype(np.float32).clip(-4, 4)
        gmm = GaussianMixture(WORDS, covariance_type="diag", reg_covar=.12, random_state=42,
                              init_params="k-means++", max_iter=28, tol=.007).fit(z)
    return vocabulary(pca, gmm)


def encode(grid, model):
    x = blocks(grid)
    x -= model["offset"]
    z = (x @ model["projection"]).clip(-4., 4.)
    centers, sigma = model["centers"], model["sigma"]
    precision = 1./(sigma*sigma)
    sim = z @ (precision*centers).T - .5*(z*z) @ precision.T + model["bias"]
    rows = np.arange(len(z))
    best = sim.argmax(1)
    high = sim[rows, best].copy()
    sim[rows, best] = -np.inf
    alt = sim.argmax(1)
    weight = 1/(1+np.exp((sim[rows, alt]-high)*.75))
    weight[weight > .97] = 1.
    keep = weight < 1.
    picks = np.concatenate((rows, rows[keep]))
    ids = np.concatenate((best, alt[keep]))
    votes = np.concatenate((weight, 1-weight[keep]))
    residual = (z[picks]-centers[ids])/sigma[ids]
    stats = np.column_stack((np.full(len(ids), 2., np.float32), residual,
                             .70710678*(residual*residual-1), 2.*POSITION[picks%49]))
    mapping = csr_matrix((votes, ((picks//49)*WORDS+ids, np.arange(len(ids)))),
                         shape=(len(grid)*WORDS, len(ids)))
    return (mapping @ stats).reshape(len(grid), WORDS, MOMENTS)


def normalized(x):
    x /= np.sqrt(np.einsum("ij,ij->i", x, x)+1.e-6)[:, None]
    return x


def describe(grid, boxes, model):
    flipped = mirror(grid)
    v = encode(grid, model)
    v += encode(flipped, model)
    v /= np.sqrt(model["mass"][None, :, None])
    np.copysign(np.sqrt(np.abs(v)), v, out=v)
    v = normalized(v.reshape(len(v), -1))
    sym = (grid+flipped).reshape(len(grid), 5, 2, 5, 2, 36).sum((2, 4))
    h = normalized(sym.reshape(len(grid), -1))
    width, height = (boxes[:, 2:]-boxes[:, :2]).T
    aspect = np.log(width/height).clip(-1.7, 1.7).astype(np.float32)[:, None]
    return np.hstack((v, .7*h, .52*aspect*h, .12*aspect, .08*aspect**2, .04*aspect**3, .02*aspect**4))


def examples(path, model):
    image = read_image(path)
    h, w = image.shape[:2]
    candidates = proposals(image)
    rng = np.random.default_rng(int(path.stem.replace("_", "")))
    overlap = np.zeros(len(candidates))
    items = []
    for name, box, difficult in objects(path):
        quality = iou(candidates, box)
        overlap = np.maximum(overlap, quality)
        if difficult:
            continue
        label = CLASSES.index(name)
        pos = np.flatnonzero((quality > .55) & (quality < .85))
        items.append((box, label, 1.))
        if len(pos):
            items.append((candidates[rng.choice(pos)], label, .86))
        size = np.subtract(box[2:], box[:2])
        shift = np.tile(size, 2)*rng.uniform(-.14, .14, size=4)
        extra = np.rint(box+shift).clip(0, [w, h, w, h]).astype(np.int32)
        items.append((extra, label, .94))
    for lo, hi, n in ((0., .19, 9), (.19, .38, 5)):
        idx = np.flatnonzero((overlap >= lo) & (overlap < hi))
        items.extend((candidates[j], len(CLASSES), 1.) for j in rng.permutation(idx)[:n])
    if not items:
        return None
    boxes, y, weights = zip(*items)
    boxes = np.int32(boxes)
    x = describe(grids(image, boxes), boxes, model)
    return x.astype(np.float16), np.int32(y), np.float32(weights), None


def fit(train07, train12, vocab, workers, cache=None):
    def batches():
        for prefix, paths in (("held_", train12), ("", train07)):
            folder = cache / (prefix+"parts") if cache is not None else None
            rows = checkpoints.features(examples, paths, workers, folder, model=vocab)
            yield prefix, (r for r in rows if r is not None)

    model = fit_splits(RidgeFit(DIM, 3.), batches(), workers, "part_")
    model.update({"part_vocab_"+k: v for k, v in vocab.items()})
    return model


def scores(grid, boxes, model):
    vocab = {k[11:]: v for k, v in model.items() if k.startswith("part_vocab_")}
    result = np.empty((len(boxes), len(CLASSES)), np.float32)
    for start in range(0, len(boxes), 24):
        group = slice(start, start+24)
        x = describe(grid[group], boxes[group], vocab)
        result[group] = x @ model["part_weights"] + model["part_bias"]
    return result
