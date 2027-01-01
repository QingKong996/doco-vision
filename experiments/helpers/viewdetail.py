"""Collect aligned spatial Fisher evidence on selected multi-view windows."""
import logging
from pathlib import Path
from time import perf_counter,process_time
import sys

import numpy as np
import cv2
from threadpoolctl import threadpool_limits

from pool_audit import ROOT, DATA, tasks, candidates, views, map_images, development_sets
from diversity import choose
from checkpoints import load,save
from fisher import read_image
import alignment
import verification
import detail


def selection(rows,wh,pr,mode,n):
    b,c,s,v,d=rows
    _,idx,z,vote=views.select(*rows,wh,n)
    if mode!='ref':
        a,h,q,r=pr.T
        base=(.53*h+.36*a+.11*q+.001)**.76*z**.24
        if mode in ['soft','spread']:base=z
        if mode=='object':base=a+.1*q
        rule={'hybrid':'diff','soft':'soft','mixed':'soft','object':'soft'}.get(mode,'strong')
        idx=choose(b,c,base,n,rule)
    boxes=np.rint(.58*b[idx]+.42*vote[idx]).astype(int)
    return idx,boxes,z,vote


def projected(image,b,model,scales):
    data=verification.patches(image,b,scales)
    x=np.vstack((verification.project(data,model),verification.project(data,model,True)))
    level=data[-1][:,3]
    signed=detail.map_stats(x,detail.partition(b,scales),np.r_[level,level],model)
    return signed, verification.encode(x,model)


def examples(item,group,params,vocab,crop,border,mode,n,folder,scales):
    path,pr=item
    dest=folder/group/(path.stem+'.npz')
    if dest.exists():return float(load(dest)['elapsed'])
    image=read_image(path)
    rows,wh,_,_=candidates(path,group)
    assert len(pr)==len(rows[0]) and wh.tolist()==list(image.shape[1::-1])
    t=process_time()
    idx,boxes,z,vote=selection(rows,wh,pr,mode,n)
    aligned,quality,_,q1,q2=alignment.align(image,boxes,rows[1][idx],z[idx],border,{})
    rects=np.rint(.5*aligned+.5*boxes).astype(int)
    unique,inv=np.unique(rects,axis=0,return_inverse=True)
    spatial,global0=map(np.stack,zip(*(projected(image,b,vocab,scales) for b in unique)))
    parts=detail.classify(spatial,params)[inv]
    f=global0-crop['mean']
    f/=np.sqrt(np.einsum('ij,ij->i',f,f)+1.e-8)[:,None]
    raw=(f@crop['weights'])[inv]/np.sqrt(np.maximum(.001,crop['rate']))
    dt=process_time()-t
    save(dest,dict(ids=idx,boxes=boxes,aligned=aligned,quality=quality,q1=q1,q2=q2,rate=params['rate'],
                   parts=parts,raw=raw,elapsed=dt))
    return dt


def source(group,paths):
    d=load(Path('runs/selection-regular')/(group+'.npz'))
    assert [p.stem for p in paths]==d['names'][:len(paths)].tolist()
    values=np.split(d['values'],np.cumsum(d['sizes'])[:-1])
    return list(zip(paths,values[:len(paths)],strict=True))


def params_for(group):
    base,=Path('runs/views-full/.cache').glob('*/verification_cross.npz')
    result=load(base)
    result.update(load(base.parent/'alignment_cross.npz'))
    if group=='heldout':
        result.update({k[5:]:v for k,v in result.items() if k.startswith("held_")})
    crop={k[5:]:v for k,v in result.items() if k.startswith("crop_")}
    border={k:v for k,v in result.items() if k.startswith("border_")}
    vocab=load(Path('runs/detail/vocab.npz'))
    for k,v in vocab.items():assert np.array_equal(v,crop[k]),k
    params=load(Path('runs/detail')/('heldout.npz' if group=='heldout' else 'combined.npz'))
    assert np.array_equal(params['rate'],crop['rate'])
    return dict(params=params,vocab=vocab,crop=crop,border=border)


def extract(workers,mode,n,limit,k):
    train07,_,val=development_sets(DATA,None,None)
    scales={3:verification.SCALES[::2],4:(10,16,26,44),5:verification.SCALES[:5],6:verification.SCALES}[k]
    folder=Path('runs')/f'bands-{mode}-{n}-{k}'
    start=perf_counter()
    for group,paths in [('heldout',train07),('cache',val)]:
        (folder/group).mkdir(exist_ok=True,parents=True)
        jobs=source(group,paths[:limit])
        args=params_for(group)
        times=[]
        outputs=map_images(examples,jobs,workers,group=group,mode=mode,n=n,folder=folder,scales=scales,**args)
        for i,dt in enumerate(outputs,1):
            times.append(dt)
            if i%256==0 or i in (1,len(jobs)):
                logging.info('%s %d/%d %s scales %s, CPU median %.3fs elapsed %.1fs',
                             group,i,len(jobs),mode,scales,np.median(times),perf_counter()-start)


if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1,user_api='blas'):
        extract(int(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:]))
