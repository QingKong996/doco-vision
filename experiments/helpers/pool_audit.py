"""Check what is lost before object verification, using only development images."""
import json
import logging
import sys
from pathlib import Path

import numpy as np
for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent / 'helpers', Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[2]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import views
from voc import CLASSES, development_sets, iou, objects
from checkpoints import load
from workers import map_images

ROOT = Path('runs/views-fast-full')
DATA = 'data/VOCdevkit'


def candidates(path, group):
    name = path.stem+'.npz'
    frame = load(ROOT/group/name)
    take = (frame['v'] < 2) | (frame['s'] > .018)
    rows = tuple(frame[k][take] for k in ('b', 'c', 's', 'v', 'd'))
    wh = frame['wh']
    f = load(ROOT/'recheck'/group/name)
    aligned = np.rint(.5*f['boxes']+.5*f['aligned']).astype(int)
    return rows, wh, f, aligned


def audit(task, group):
    path, scene = task
    rows, wh, f, aligned = candidates(path, group)
    boxes, labels, scores, view, depth = rows
    regions, idx, strength, vote = views.select(*rows, wh, 18)
    assert np.array_equal(f['ids'], idx) and np.array_equal(f['boxes'], regions)
    f['quality'] = f['qual']
    _, fixed, cls, rank = views.match(*rows, wh, idx, strength, vote, f, scene)
    out = []
    for c, b, difficult in objects(path):
        if difficult:
            continue
        k = CLASSES.index(c)
        size = np.prod(np.subtract(b[2:], b[:2]))
        same = labels == k
        overlap = iou(boxes, b)
        full = view == 0
        hits = iou(fixed, b)
        row = [k, np.digitize(size,[1024,9216]), np.prod(wh), size]
        row.extend((o.max(initial=0) for o in [overlap, overlap[same], overlap[full], overlap[full & same],
                             overlap[idx], overlap[idx][same[idx]], hits, hits[cls == k], hits[:18][cls[:18]==k], iou(aligned,b)]))
        j = hits.reshape(-1, 3)[:, 0].argmax()
        order = (f['raw'][j] > f['raw'][j,k]).sum()
        row.extend([order, j, np.sum(scene[:20]>scene[k]), np.argmax(f['raw'][j]), labels[idx[j]]])
        out.append(row)
    return np.array(out, dtype=float).reshape(-1, 19)


def tasks(group, paths):
    scenes = load(ROOT/'native'/(group+'.npz'))
    assert scenes['names'][:len(paths)].tolist() == [p.stem for p in paths]
    return list(zip(paths, scenes['scene'][:len(paths)], strict=True))


def report(x, name):
    logging.info('%s count %d', name, len(x))
    for limit in (.35, .5, .65):
        logging.info('iou %.2f: %s',limit,np.round(100*(x[:,4:14]>=limit).mean(0),2))
    gt = x[x[:,10] >= .5]
    logging.info('verified box crop top1 %.2f top3 %.2f scene first %.2f seed %.2f',100*(gt[:,14]==0).mean(),
                 100*(gt[:,14]<3).mean(),100*(gt[:,16]==0).mean(),100*(gt[:,0]==gt[:,18]).mean())


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    train07,train12,val = development_sets(DATA,None,None)
    logging.info('ordered: raw/class, single/class, 18 selected/class, fixed/3 labels/6x3, aligned')
    for key, paths in [('heldout',train07),('cache',val)]:
        x = np.vstack(list(map_images(audit,tasks(key,paths),int(sys.argv[1]),group=key)))
        report(x,key)
        for i in range(3):
            report(x[x[:,1]==i],['small','medium','large'][i])
        if key=='cache':
            for k,c in enumerate(CLASSES):
                sub=x[x[:,0]==k]
                logging.info('%s top18 %.2f verified3 %.2f small area %.2f',c,
                    100*(sub[:,10]>=.5).mean(),100*(sub[:,11]>=.5).mean(),100*(sub[:,1]==0).mean())
