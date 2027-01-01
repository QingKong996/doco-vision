"""Scale-normalized gradient, texture and color templates."""

import cv2
import numpy as np

from fisher import read_image
from fitting import RidgeFit, fit_splits
from regions import proposals
from voc import CLASSES, iou, objects
from workers import map_images


def _patterns():
    bits = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1)
    uniform = (bits != np.roll(bits, 1, axis=1)).sum(1) <= 2
    count = bits.sum(1)
    return np.where(uniform, np.minimum(count, 8-count), 5).astype(np.uint8)


LBP = _patterns()
MIRROR = np.r_[(9-np.arange(18)) % 18, 18 + (-np.arange(9)) % 9, 27:36]
DIM = 8*4*len(MIRROR)


def _integral(image):
    ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    gray = ycc[:, :, 0]
    h, w = gray.shape
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=.25)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=.25)
    mag, angle = cv2.cartToPolar(gx, gy)
    angle *= 9 / np.pi
    index = angle.astype(np.int32)
    angle -= index
    values = np.zeros((h*w, 27), np.float32)
    rows = np.arange(h*w)
    values[rows, index.ravel() % 18] = (mag*(1-angle)).ravel()
    values[rows, (index.ravel()+1) % 18] = (mag*angle).ravel()
    rim = cv2.copyMakeBorder(gray, 1, 1, 1, 1, cv2.BORDER_REFLECT_101)
    threshold = cv2.add(gray, 3)
    pattern = np.zeros_like(gray)
    for y, x in ((0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)):
        pattern = (pattern << 1) | (rim[y:y+h, x:x+w] > threshold)
    values[rows, 18 + LBP[pattern.ravel()]] = 1
    values[:, 24:] = (ycc.reshape(-1, 3).astype(np.float32)-128) / np.float32([64, 28, 28])
    return cv2.integral(values.reshape(h, w, -1), sdepth=cv2.CV_32F)


def _grid(table, boxes, n):
    center = (boxes[:, 2:] + boxes[:, :2]) * .5
    size = np.maximum(6 if n == 8 else 9, boxes[:, 2:] - boxes[:, :2])
    offsets = np.arange(-n//2, n//2+1, dtype=np.float32) / (n-2)
    cuts = np.rint(center[:, :, None] + size[:, :, None]*offsets).astype(np.int32)
    x = cuts[:, 0].clip(0, table.shape[1]-1)
    y = cuts[:, 1].clip(0, table.shape[0]-1)
    grid = table[y[:, :, None], x[:, None, :]]
    cells = np.diff(np.diff(grid, axis=1), axis=2)
    area = np.diff(y)[:, :, None] * np.diff(x)[:, None, :]
    cells /= np.maximum(area, 1).astype(np.float32)[..., None]
    channels = np.empty((*cells.shape[:3], 36), np.float32)
    signed, folded = channels[..., :18], channels[..., 18:27]
    np.maximum(cells[..., :18], 0, out=signed)
    np.add(signed[..., :9], signed[..., 9:], out=folded)
    energy = np.einsum("...i,...i->...", folded, folded)
    # Average the four adjacent 2x2 block normalizers before clipping.
    pairs = energy[:, 1:] + energy[:, :-1]
    inv = 1 / np.sqrt(pairs[:, :, 1:] + pairs[:, :, :-1] + 36)
    inv = np.pad(inv, ((0, 0), (1, 1), (1, 1)), mode="edge")
    pairs = inv[:, 1:] + inv[:, :-1]
    factor = .25 * (pairs[:, :, 1:] + pairs[:, :, :-1])[..., None]
    hog = channels[..., :27]
    hog *= factor
    np.minimum(hog, .25, out=hog)
    channels[..., 27:33] = .23 * np.sqrt(np.maximum(cells[..., 18:24], 0))
    color = cells[..., 24:]
    color -= .75 * color.mean((1, 2), keepdims=True)
    channels[..., 33:] = .12*color.clip(-2, 2)
    return channels


def grids(image, boxes, cells=10, tables=None):
    h, w = image.shape[:2]
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    width, height = (boxes[:, 2:] - boxes[:, :2]).T
    if np.any(np.minimum(width, height) <= 0):
        raise ValueError("Expected nonempty half-open xyxy boxes")
    # Bring large positives to the same pixel scale as small ones, preserving thin sides.
    side = np.minimum(np.sqrt(width*height), 2*np.minimum(width, height))
    levels = np.floor(np.log2(np.maximum(1, side/(24 if cells == 8 else 33)))).astype(np.int32)
    x = np.empty((len(boxes), cells, cells, 36), np.float32)
    for level in np.unique(levels):
        idx = np.flatnonzero(levels == level)
        fw, fh = max(1, w >> int(level)), max(1, h >> int(level))
        table = None if tables is None else tables.get(level)
        if table is None:
            frame = cv2.resize(image, (fw, fh), interpolation=cv2.INTER_AREA) if level else image
            table = _integral(frame)
            if tables is not None:
                tables[level] = table
        scale = np.float32([fw/w, fh/h, fw/w, fh/h])
        x[idx] = _grid(table, boxes[idx]*scale, cells)
    return x


def _features(image, boxes, tables=None):
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    channels = grids(image, boxes, cells=8, tables=tables)
    # Tie mirror-image template weights, including the reflected orientation bins.
    symmetric = channels[:, :, :4] + np.take(channels[:, :, 7:3:-1], MIRROR, axis=3)
    x = symmetric.reshape(len(boxes), DIM)
    x /= np.sqrt(np.einsum("ij,ij->i", x, x)[:, None] + 1)
    width, height = (boxes[:, 2:] - boxes[:, :2]).T
    ratio = np.log(width/height).clip(-1.5, 1.5)[:, None]
    return x, ratio


def score_regions(image, boxes, model, tables=None):
    """Score raw BGR pixels and N x 4 half-open xyxy boxes in voc.CLASSES order."""
    x, r = _features(image, boxes, tables)
    w = model["template_weights"]
    # Apply the two template banks without expanding the descriptor matrix.
    result = x @ w[:DIM] + .75*r*(x @ w[DIM:-2])
    return result + .16*r*w[-2] + .12*r*r*w[-1] + model["template_bias"]


def _samples(path):
    image = read_image(path)
    h, w = image.shape[:2]
    candidates = proposals(image)
    rng = np.random.default_rng(int(path.stem.replace("_", "")))
    overlap = np.zeros(len(candidates))
    boxes, labels, weights = [], [], []
    for name, box, difficult in objects(path):
        scores = iou(candidates, box)
        overlap = np.maximum(overlap, scores)
        if difficult:
            continue
        size = np.subtract(box[2:], box[:2])
        shift = rng.uniform(-.14, .14, 4) * np.tile(size, 2)
        jitter = np.rint(box+shift).clip(0, (w, h, w, h)).astype(np.int32)
        positives = [box, jitter]
        matches = np.flatnonzero(scores >= .55)
        if len(matches):
            positives.append(candidates[rng.choice(matches)])
        boxes.extend(positives)
        labels.extend([CLASSES.index(name)]*len(positives))
        weights.extend([2.5 if size.prod() < 48**2 else 1.]*len(positives))
    negative = rng.permutation(np.flatnonzero(overlap < .35))[:96]
    boxes.extend(candidates[negative])
    n = min(12, len(negative))
    labels.extend([len(CLASSES)]*n)
    weights.extend([1.]*n)
    if not boxes:
        return np.empty((0, 2*DIM+2), np.float16), np.empty(0, int), np.empty(0), None
    x, r = _features(image, boxes)
    x = np.hstack((x, .75*r*x, .16*r, .12*r*r))
    return (x[:len(labels)].astype(np.float16), np.asarray(labels, dtype=int),
            np.asarray(weights, np.float32), x[len(labels):].astype(np.float16))


def fit(train07, train12, workers):
    batches = ((prefix, map_images(_samples, paths, workers))
               for prefix, paths in (("held_", train12), ("", train07)))
    return fit_splits(RidgeFit(2*DIM+2, 1.5), batches, workers, "template_")
