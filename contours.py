"""Class-agnostic proposals from oriented contours and local contrast."""

from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=24)
def _grid(w, h):
    groups = []
    for scale in (.052, .071, .096, .13, .175, .235, .31, .41, .54, .7, .9):
        shapes, cells = [], []
        side = np.sqrt(w*h) * scale
        stride = .29 if scale < .13 else .21
        for i, aspect in enumerate((.24, .39, .63, 1., 1.55, 2.45, 3.8)):
            a = np.sqrt(aspect)
            dx, dy = min(w, round(side*a)), min(h, round(side/a))
            if min(dx, dy) < 6 or dx*dy < .65*side**2:
                continue
            nx, ny = (1 + int(np.ceil((n-d)/(d*stride))) for n, d in ((w, dx), (h, dy)))
            x, y = np.meshgrid(np.linspace(0, w-dx, nx), np.linspace(0, h-dy, ny))
            x, y = np.rint(x.ravel()).astype(np.int32), np.rint(y.ravel()).astype(np.int32)
            shapes.append(np.column_stack((x, y, x+dx, y+dy)))
            cells.append(25*i + 5*((2*y+dy)*5//(2*h)) + (2*x+dx)*5//(2*w))
        if shapes:
            groups.append((np.vstack(shapes), np.concatenate(cells)))
    return groups


def _area(boxes):
    x, y, r, b = boxes.T
    return (r-x)*(b-y)


def _sum(table, boxes):
    x, y, r, b = boxes.T
    return table[b, r] - table[y, r] - table[b, x] + table[y, x]


def _expand(boxes, fraction, wh):
    pad = np.rint((boxes[:, 2:]-boxes[:, :2]) * fraction).astype(np.int32)
    return np.hstack((np.maximum(boxes[:, :2]-pad, 0), np.minimum(boxes[:, 2:]+pad, wh)))


def _profile(values):
    aligned = cv2.blur(values, (3, 1))
    return np.pad(aligned.cumsum(0), ((1, 0), (0, 0)))


def _sides(boxes, sx, sy):
    x, y, r, b = boxes.T
    return np.column_stack(((sx[b, x]-sx[y, x])/(b-y), (sx[b, r-1]-sx[y, r-1])/(b-y),
                            (sy[r, y]-sy[x, y])/(r-x), (sy[r, b-1]-sy[x, b-1])/(r-x)))


def _snap(profile, start, end, pos, span):
    offsets = np.linspace(-.16, .16, 9, dtype=np.float32)
    p = (pos[:, None] + np.rint(span[:, None]*offsets).astype(np.int32)).clip(0, profile.shape[1]-1)
    score = (profile[end[:, None], p] - profile[start[:, None], p]) / (end-start)[:, None]
    best = np.argmax(score - .15*np.abs(offsets), axis=1)
    return p[np.arange(len(p)), best]


class ContourField:
    def __init__(self, image):
        h, w = image.shape[:2]
        self.wh = np.maximum(2, np.rint(np.array([w, h])*48/max(w, h)).astype(np.int32))*8
        self.factor = np.tile(np.array([w, h]) / self.wh, 2)
        frame = cv2.resize(image, tuple(self.wh), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), .85)
        gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0))
        gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))
        mag = cv2.magnitude(gx, gy)
        high = float(np.clip(2*mag.mean(), 32, 160))
        self.edges = cv2.Canny(gray, .4*high, high, L2gradient=True)
        self.coarse = cv2.Canny(cv2.GaussianBlur(gray, (9, 9), 2.), .23*high, .6*high, L2gradient=True)
        mass = (.15 + self.edges.astype(np.float32)/255) * np.minimum(mag/high, 1)
        vertical = mass * gx / (gx + gy + 1e-6)
        horizontal = mass - vertical
        self.cross_x = _profile(horizontal)
        self.cross_y = _profile(vertical.T)
        self.sx = _profile(vertical) - .65*self.cross_x
        self.sy = _profile(horizontal.T) - .65*self.cross_y
        self.energy = cv2.integral(mass)
        color = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb).astype(np.float32) / 255
        self.channels = cv2.integral(np.dstack((vertical, horizontal, color)))

    def components(self):
        groups = []
        for edges, radius in ((self.edges, 0), (self.edges, 1), (self.coarse, 1), (self.coarse, 3)):
            n = 2*radius+1
            mask = cv2.dilate(edges, np.ones((n, n), np.uint8)) if radius else edges
            stats = cv2.connectedComponentsWithStats(mask)[2][1:]
            x, y, w, h, area = stats.T
            keep = (np.minimum(w, h) >= 6+2*radius) & (np.maximum(w, h) <= 6*np.minimum(w, h))
            keep &= area >= (w+h)*n*.5
            groups.append(np.column_stack((x+radius, y+radius, x+w-radius, y+h-radius))[keep])
        boxes = np.vstack(groups)
        return np.vstack((boxes, _expand(boxes, .14, self.wh)))

    def evidence(self, boxes):
        sides = _sides(boxes, self.sx, self.sy)
        outer = _expand(boxes, .2, self.wh)
        mass = _sum(self.energy, boxes)
        density = mass / _area(boxes)
        ring = (_sum(self.energy, outer)-mass) / np.maximum(1, _area(outer)-_area(boxes))
        center = ((boxes[:, :2]+boxes[:, 2:])/self.wh - 1)**2
        score = (.8*sides.mean(1) + .2*sides.min(1) + .55*density - .6*ring)
        score = score / (.08+density+ring)**.55 - .035*center.sum(1)
        return score, sides, density, ring, center

    def candidates(self):
        selected = []
        for grid, cells in _grid(*self.wh):
            if len(grid) > 600:
                score = self.evidence(grid)[0]
                # Reserve local maxima for each shape so texture cannot monopolize a scale.
                peaks = np.full(175, -np.inf)
                np.maximum.at(peaks, cells, score)
                score += score == peaks[cells]
                grid = grid[np.argpartition(-score, 599)[:600]]
            selected.append(grid)
        if not selected:
            return np.array([[0, 0, *self.wh]], np.int32)
        boxes = np.vstack(selected)
        x, y, r, b = boxes.T
        snapped = np.column_stack((_snap(self.sx, y, b, x, r-x), _snap(self.sy, x, r, y, b-y),
                                   _snap(self.sx, y, b, r-1, r-x)+1, _snap(self.sy, x, r, b-1, b-y)+1))
        return np.vstack((boxes, snapped, self.components()))

    def features(self, boxes):
        score, sides, density, ring, center = self.evidence(boxes)
        crossing = _sides(boxes, self.cross_x, self.cross_y)
        outer = _expand(boxes, .2, self.wh)
        inside = _sum(self.channels, boxes)
        outside = (_sum(self.channels, outer)-inside) / np.maximum(1, _area(outer)-_area(boxes))[:, None]
        inside /= _area(boxes)[:, None]
        contrast = np.abs(inside[:, 2:] - outside[:, 2:])
        w, h = (boxes[:, 2:]-boxes[:, :2]).T
        ratio = np.log(w/h)
        # Pool relative edge strength in a 4 x 4 grid.
        cuts = np.arange(5)
        x = boxes[:, 0:1] + (w[:, None]*cuts+2)//4
        y = boxes[:, 1:2] + (h[:, None]*cuts+2)//4
        integral = self.energy[y[:, :, None], x[:, None, :]]
        hist = np.diff(np.diff(integral, axis=1), axis=2).reshape(len(boxes), 16)
        hist /= hist.sum(1, keepdims=True)+1
        features = np.column_stack((score, center, ratio, np.abs(ratio), _area(boxes)/self.wh.prod(),
                                    sides, sides.mean(1), sides.min(1), sides.std(1), density, ring,
                                    crossing, crossing.mean(1)/(.03+density), crossing.max(1),
                                    (density-ring)/(.03+density+ring), inside[:, :2], outside[:, :2],
                                    contrast, contrast.sum(1), hist))
        return features.astype(np.float32)


def _select(boxes, score, area, limit):
    bins = np.searchsorted(np.square([.075, .11, .155, .22, .31, .44, .62]), _area(boxes)/area)
    rects = boxes.copy()
    rects[:, 2:] -= rects[:, :2]
    indices, priority = [], []
    for level, weight in enumerate((.85, 1., 1.15, 1.2, 1.2, 1.15, 1., .8)):
        idx = np.flatnonzero(bins == level)
        if not len(idx):
            continue
        values = score[idx]
        keep = cv2.dnn.NMSBoxes(rects[idx].tolist(), (values-values.min()+1).tolist(),
                                0., .57+.014*level, top_k=max(600, limit))
        idx = idx[keep]
        indices.append(idx)
        priority.append(weight*(1+.3*score[idx].clip(0, 1)) / (1+np.arange(len(idx))))
    # Interleave scales and suppress duplicates across adjacent bins.
    if not indices:
        return np.empty((0, 4), dtype=np.int32)
    idx = np.concatenate(indices)
    keep = cv2.dnn.NMSBoxes(rects[idx].tolist(), np.concatenate(priority).tolist(),
                            0., .67, top_k=3*limit)
    return boxes[idx[keep[:limit]]]


def proposals(image, limit=800, field=None):
    """Return up to limit half-open int32 xyxy boxes for one raw BGR image."""
    if limit < 1:
        raise ValueError("limit must be positive")
    h, w = image.shape[:2]
    if min(w, h) < 8:
        return np.array([[0, 0, w, h]], np.int32)
    if field is None:
        field = ContourField(image)
    boxes = field.candidates()
    score = field.evidence(boxes)[0]
    boxes = np.rint(boxes*field.factor).astype(np.int32)
    valid = (boxes[:, :2] < boxes[:, 2:]).all(axis=1)
    return _select(boxes[valid], score[valid], w*h, limit)
