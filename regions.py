"""Object proposals and shared gradient features for a single image."""

from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=64)
def anchors(aspect):
    groups = []
    for size, stride in ((.085, .46), (.13, .40), (.195, .35), (.29, .32),
                         (.43, .3), (.64, .28), (.9, .25)):
        grid = []
        for ratio in (.23, .4, .65, 1., 1.55, 2.5, 3.8):
            scale = np.sqrt(ratio / aspect)
            w, h = min(size*scale, 1.), min(size/scale, 1.)
            if min(w, h) < .028 or w*h < size**2 * .65:
                continue
            nx, ny = (1 + int(np.ceil((1-s)/(stride*s))) for s in (w, h))
            x, y = np.meshgrid(np.linspace(0, 1-w, nx), np.linspace(0, 1-h, ny))
            grid.append(np.stack((x, y, x+w, y+h), axis=-1).reshape(-1, 4))
        if grid:
            groups.append(np.vstack(grid).astype(np.float32))
    return groups


def image_grid(image, side):
    h, w = image.shape[:2]
    interp = cv2.INTER_AREA if max(h, w) > side else cv2.INTER_LINEAR
    return cv2.resize(image, (side, side), interpolation=interp)


def proposals(image):
    h, w = image.shape[:2]
    side = 256
    gray = cv2.cvtColor(image_grid(image, side), cv2.COLOR_BGR2GRAY)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    strength = np.sqrt(gx + gy)
    mass = cv2.integral(strength)
    # Reward edges parallel to the boundary, discount contours crossing it.
    sx = cv2.integral(cv2.blur(np.sqrt(gx) - .5*np.sqrt(gy), (5, 1)))
    sy = cv2.integral(cv2.blur(np.sqrt(gy) - .5*np.sqrt(gx), (1, 5)))

    def mean(table, left, top, right, bottom):
        total = table[bottom, right] - table[top, right] - table[bottom, left] + table[top, left]
        return total / ((right - left) * (bottom - top))

    result = []
    for group in anchors(max(.01, round(w/h, 2))):
        x, y, r, b = np.rint(group * side).astype(np.int32).T
        if len(group) > 128:
            edges = (mean(sx, x, y, x+1, b) + mean(sx, r-1, y, r, b)
                     + mean(sy, x, y, r, y+1) + mean(sy, x, b-1, r, b))
            center = ((x+r)/side-1)**2 + ((y+b)/side-1)**2
            score = edges + .6 * mean(mass, x, y, r, b) - 2 * center
            # Sampling training negatives requires the same ordering across NumPy builds.
            group = group[np.argsort(-score, kind="stable")[:128]]
        result.append(group)
    result.append(np.float32([[0, 0, 1, 1]]))
    boxes = np.rint(np.vstack(result) * (w, h, w, h)).astype(np.int32)
    return boxes[(boxes[:, 0] < boxes[:, 2]) & (boxes[:, 1] < boxes[:, 3])]


def gradient_map(image, *, signed=False):
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag, angle = cv2.cartToPolar(gx, gy)
    angle *= (4 if signed else 8) / np.pi
    index = angle.astype(np.int32)
    fraction = angle - index
    bins = np.zeros((mag.size, 8), dtype=np.float32)
    pixels = np.arange(mag.size)
    bins[pixels, index.ravel() % 8] = ((1-fraction)*mag).ravel()
    bins[pixels, (index.ravel()+1) % 8] = (fraction*mag).ravel()
    return bins.reshape(*gray.shape, 8)


def normalized(x):
    return x / np.sqrt(np.einsum("ij,ij->i", x, x)[:, None] + 1e-8)


def aligned_hog(integral, boxes, cells=6):
    grid = np.linspace(0, 1, cells+1, dtype=np.float32)
    x = np.rint(boxes[:, 0:1]*(1-grid) + boxes[:, 2:3]*grid).astype(np.int32)
    y = np.rint(boxes[:, 1:2]*(1-grid) + boxes[:, 3:4]*grid).astype(np.int32)
    values = integral[y[:, :, None], x[:, None, :]]
    hist = np.diff(np.diff(values, axis=1), axis=2)
    hist = np.sqrt(np.maximum(hist, 0))
    return normalized(hist.reshape(len(boxes), -1))
