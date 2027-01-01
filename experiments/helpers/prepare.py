from time import perf_counter
from pathlib import Path
import sys
import logging
import multiprocessing as mp

import numpy as np
import cv2
import compound
from voc import subset


def one(p):
    path=out/'cache'/(p.stem+'.npy')
    if path.exists() and path.stat().st_size>0:return
    x=compound.encode(compound.read_image(p),model)
    assert x.shape==(4,compound.WORDS,1+2*compound.FULL)
    assert np.isfinite(x).all() and np.abs(x).max()<65504
    tmp=path.with_suffix('.part.npy')
    np.save(tmp,x.astype(np.float16))
    tmp.replace(path)


def images():
    base='data/VOCdevkit'
    return [subset(base,y,s,None) for y,s in [(2012,'trainval'),(2007,'train'),(2007,'val')]]


if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    cv2.setNumThreads(1)
    workers=int(sys.argv[1])
    out=Path('runs/scenes')
    (out/'cache').mkdir(exist_ok=True,parents=True)
    train12,train7,val=images()
    start=perf_counter()
    if not (out/'vocab.npz').is_file():
        with mp.get_context('fork').Pool(workers) as pool:
            model=compound.train(train12+train7,pool)
        np.savez(out/'tmp.npz',**model)
        (out/'tmp.npz').replace(out/'vocab.npz')
    else:model=dict(np.load(out/'vocab.npz'))
    queue=train12+train7+val
    with mp.get_context('fork').Pool(workers) as pool:
        for i,_ in enumerate(pool.imap_unordered(one,queue,chunksize=3),1):
            if i%500==0 or i==50 or i==len(queue):logging.info('Computed %d/%d %.1fs',i,len(queue),perf_counter()-start)
