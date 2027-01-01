"""Measure shortlist coverage on cross-fitted VOC07 training proposals."""
from pathlib import Path
import logging
import sys
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold
from pool_audit import DATA, ROOT, candidates, tasks, views, map_images, iou, CLASSES, objects, development_sets
from checkpoints import save
import calibration
import layout


def cues(b, c, s, v, d, wh, z, vote, scene):
    size = b[:,2:]-b[:,:2]
    xy = b/np.tile(wh,2)
    rel = size/wh
    p = scene[c]
    ctx = scene[:20]
    ov = iou(b[:,None], b)
    area = rel.prod(1)
    intersect = ov/(1+ov)*(area[:,None]+area)
    cover = intersect/area[None,:]
    same = c[:,None] == c
    other = v[:,None] != v
    stronger = z[:,None] < z
    full = v < 2
    main = (same*s*full).max(1)
    whole = (same*z).max(1)
    blocks=[s,z,d,v,full,p,xy,rel,area,np.log(size[:,0]/size[:,1]),np.abs(xy[:,:2]+xy[:,2:]-1),
            z*p,p*s,(ctx>p[:,None]).sum(1),np.eye(len(CLASSES))[c],main,z-main,whole,z-whole,
            z/whole, (z[:,None]<z).sum(1), iou(vote,b),(vote-b)/np.tile(size,2)]
    for mask in (other, same & other, other & ~same, full[None,:] & other):
        blocks.extend(((ov*mask*s).max(1), (ov*mask*z).max(1), (ov*mask).max(1),
                (ov*mask*stronger).max(1), ((ov>.47)*mask*z).sum(1),
                (mask*(ov>.7)).sum(1), ((cover>.8)*mask*z).max(1), ((cover.T>.8)*mask*z).max(1),
                ((ov>.42)*mask*s).max(1), ((ov>.55)*mask*p).max(1),
                (mask*ov*p*z).max(1), ((ov<.23)*mask*s).max(1)))
    blocks.append(layout.features(b,c,wh,s,scene[20:])[:,:31])
    return np.column_stack(blocks).astype(np.float32)


def choose(b,c,score,limit,mode):
    overlap = iou(b[:,None],b)
    adjustment = np.maximum(0.,overlap-.15)**2
    if mode=='diff':
        adjustment *= np.where(c[:,None]==c, 8.,4.)
    elif mode=='soft':
        adjustment *= 6.
    else:
        adjustment *= 12.
    penalty = np.exp(-adjustment)
    idx = []
    weight = np.ones(len(score))
    for _ in range(min(limit,len(b))):
        j = np.argmax(score*weight)
        idx.append(j)
        np.minimum(weight,penalty[j],out=weight)
        weight[j]=0.
    return np.array(idx)


def read(item,group):
    path,scene=item
    rows,wh,f,_=candidates(path,group)
    b,c,s,v,d=rows
    _,idx,z,vote=views.select(*rows,wh,36)
    coords=np.rint(.58*b+.42*vote).astype(int)
    x=cues(*rows,wh,z,vote,scene)
    if group=='cache':
        return x,coords,c,z,idx
    ann=[(CLASSES.index(n),box,bool(dif)) for n,box,dif in objects(path)]
    labels,gt,diff=map(np.array,zip(*ann))
    assert diff.dtype == np.bool_
    same=c[:,None]==labels
    ov=iou(coords[:,None],gt)
    valid=(~diff[ov.argmax(1)])|(ov.max(1)<.5)
    area=np.prod(gt[~diff,2:]-gt[~diff,:2],axis=1)
    ov=ov[:,~diff]
    match=ov*same[:,~diff]
    good=ov.max(1,initial=0)
    yes=match.max(1,initial=0)
    y=np.column_stack((good>=.5,yes>=.5,good,yes))
    return x,coords,c,z,idx,y,valid,ov,match,area


def fit(items,workers):
    x,y=map(np.concatenate,zip(*[(r[0][r[6]],r[5][r[6]]) for r in items]))
    logging.info('Fit on %d proposals',len(x))
    return ExtraTreesRegressor(n_estimators=64,min_samples_leaf=21,max_depth=18,max_features=.28,
             random_state=42,n_jobs=workers).fit(x,y)


def predictions(items, model):
    preds=model.predict(np.vstack([r[0] for r in items]))
    return np.split(preds,np.cumsum([len(r[0]) for r in items])[:-1])


def summarize(items,preds):
    choices={}
    for row,pr in zip(items,preds,strict=True):
        x,b,c,z,idx,y,valid,ov,match,area=row
        a,h,q,r=pr.T
        blended=(.53*h+.36*a+.11*q+.001)**.76*z**.24
        orders={'ref':idx,'soft':choose(b,c,z,36,'soft'),'spread':choose(b,c,z,36,'strong'),
                'mixed':choose(b,c,blended,36,'soft'),'object':choose(b,c,a+.1*q,36,'soft'),
                'hybrid':choose(b,c,blended,36,'diff'),'equal':choose(b,c,blended,36,'strong')}
        for method,order in orders.items():
            curve=[]
            for n in (6,12,18,24,32):
                ids=order[:n]
                hit=ov[ids].max(0,initial=0)>=.5
                same=match[ids].max(0,initial=0)>=.5
                curve.extend([hit.sum(),same.sum(),(hit&(area<9216)).sum(),(ov[ids].max(0,initial=0)>=.65).sum()])
            if method not in choices:choices[method]=np.zeros(len(curve))
            choices[method]+=curve
    total=sum(len(r[-1]) for r in items)
    small=sum((r[-1]<9216).sum() for r in items)
    logging.info("hits same smallmedium 0.65; at 6,12,18,24,32")
    for k,v in choices.items():logging.info("%s %s",k,(v.reshape(-1,4)*100/[total,total,small,total]).round(2))


def main(workers):
    train07,_,val=development_sets(DATA,None,None)
    items=list(map_images(read,tasks('heldout',train07),workers,group='heldout'))
    assert sum(len(r[-1]) for r in items)==6301
    out=Path("runs/selection-regular")
    out.mkdir(exist_ok=True)
    pred=[None]*len(items)
    for i,(train,held) in enumerate(KFold(2,shuffle=True,random_state=42).split(items)):
        model=fit([items[j] for j in train],workers)
        for j,p in zip(held,predictions([items[j] for j in held],model),strict=True):
            pred[j]=p
        save(out/f'fold{i}.npz',calibration.pack(model))
    summarize(items,pred)
    model=fit(items,workers)
    save(out/'rank.npz',calibration.pack(model))
    for group,paths in [('heldout',train07),('cache',val)]:
        if group=='cache':
            items=list(map_images(read,tasks(group,paths),workers,group=group))
            pred=predictions(items,model)
        save(out/(group+'.npz'),dict(names=np.array([p.stem for p in paths]),
                sizes=np.array([len(p) for p in pred]),values=np.vstack(pred)))
    logging.info("Finished")


if __name__=="__main__":
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    main(int(sys.argv[1]))
