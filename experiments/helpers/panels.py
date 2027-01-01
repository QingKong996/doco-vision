"""Rank selected boxes using spatial appearance, partial objects and class agreement."""
from pathlib import Path
from time import perf_counter
import logging
import sys

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

from pool_audit import DATA,ROOT,candidates,tasks,development_sets,iou,views,objects,map_images,CLASSES
from checkpoints import save,load
from evaluate import evaluate
from viewdetail import source
from calibration import pack
from localization import adjust
from rerank import appearance

WEIGHTS = np.float32([.34, .19, .19, .28])


def pool_cues(values, row, cls, seed):
    table = values[row]
    ii = np.arange(len(row))
    own = table[ii, cls]
    high = table.max(1)
    gap = own-high
    return [own, high, gap, own-table[ii, seed], own-values.max(0)[cls],
            (table>own[:,None]).sum(1), own/(table.std(1)+.02)]


def describe(rows, wh, scene, f, votes, chosen, detail, shape):
    b,c,s,v,d = rows
    k = len(f['ids'])
    ids = f['ids']
    z,vote = votes
    raw,rate = f["raw"], f["rate"]
    if detail:
        blocks = f["parts"]/WEIGHTS[:, None]
        spatial = f["parts"].sum(1)
        mixed = .65*spatial+.35*raw
    else:
        mixed = raw
    x,rects,cls,rank=views.match(*rows,wh,ids,z,vote,dict(f,raw=mixed),scene)
    size=rects[:,2:]-rects[:,:2]
    row=np.repeat(np.arange(k),3)
    seed=c[ids][row]
    ii=np.arange(len(cls))
    cues = [x]
    if detail:
        sub = blocks[row, :, cls]
        excess = sub - blocks[row].max(2)
        cues.extend([sub,excess,sub.std(1),(excess==0).sum(1),
                    excess.std(1),sub.min(1),sub.max(1),excess.min(1),excess.max(1)])
        for vals in (spatial, raw, spatial*np.sqrt(rate), blocks[:,0], blocks[:,3]):
            cues.extend(pool_cues(vals, row, cls, seed))
        cues.extend([chosen[ids[row]],chosen[ids[row],0]*raw[row,cls],
                     chosen[ids[row],1]*spatial[row,cls],mixed[row,cls]*z[ids[row]],
                     (spatial-raw)[row,cls],(spatial-raw).max(1)[row]])
    if shape is not None:
        same=cls[:,None]==c
        ov=iou(rects[:,None],b)
        post,exact,dy,dw,dh,dx=shape.transpose(1,0,2)
        seedq=shape[ids[row],:,cls]
        offsets=seedq[:,[5,2,3,4]]/np.maximum(.2,seedq[:,:1])
        anchor=adjust(b[ids[row]],offsets,wh)
        cues.extend([seedq,offsets,shape[ids[row]].sum(-1),iou(anchor,rects),
                     (anchor-rects)/np.tile(size,2),np.abs(offsets)])
        for table in [post,exact,post+exact,exact/np.sqrt(rate),post/np.sqrt(rate)]:
            cues.extend(pool_cues(table[ids], row, cls, seed))
            local=table[:,cls].T
            val=table[ids[row],cls]
            cues.extend([val*mixed[row,cls],val*scene[cls],val*rank,
                         (ov*local).max(1), (ov*s*local).max(1), (ov*same*local).max(1),
                         (ov*local).max(1)-val, ((ov>.45)*local).max(1), (ov*local*s).sum(1),
                         ((ov<.15)*local).max(1), (local*same*s).max(1)])
    return np.column_stack(cues).astype(np.float32),rects,cls,rank


def read(item,group,folder,detail,shape,n):
    (path,scene),(_,pr)=item
    rows,wh,original,_=candidates(path,group)
    b,c,s,v,d=rows
    if folder is None:
        f=original
        f['quality']=f['qual']
    else:
        f=load(folder/group/(path.stem+'.npz'))
    ids=f['ids']
    for key in ['ids','boxes','quality','aligned','q1','q2','parts','raw']:
        if key in f:f[key]=f[key][:n]
    _,_,z,vote=views.select(*rows,wh,18)
    patch=None
    if shape:
        field=load(Path('runs/landmark-grid')/group/(path.stem+'.npz'))
        assert np.array_equal(field['boxes'][18:],b)
        patch=field['scores'][18:]
    x,rects,cls,rank=describe(rows,wh,scene,f,(z,vote),pr,detail,patch)
    assert np.isfinite(x).all()
    if group=='heldout':
        y,valid,delta=views.targets(rects,cls,rank,list(objects(path)))
        return x[valid],y[valid],delta[valid]
    return x,rects,cls,rank,wh


def inputs(paths,group):
    return zip(tasks(group,paths),source(group,paths),strict=True)


def fit(paths,workers,options,root):
    stream=map_images(read,inputs(paths,'heldout'),workers,group='heldout',**options)
    x,y,delta=map(np.concatenate,zip(*stream))
    logging.info('Training %s, positive %s after %.1fs',x.shape,y.sum(0),perf_counter()-t)
    model=ExtraTreesRegressor(n_estimators=144,min_samples_leaf=10,max_features=.225,
                            max_depth=22,random_state=42,n_jobs=workers).fit(x,y)
    keep=y[:,2]>.22
    shift=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=12,max_features=.24,
                              max_depth=20,random_state=42,n_jobs=workers)
    shift.fit(x[keep],delta[keep],sample_weight=y[keep,2])
    logging.info('Model elapsed %.1fs importance %s',perf_counter()-t,np.argsort(-model.feature_importances_)[:18])
    save(root/'rank.npz',pack(model))
    save(root/'shift.npz',pack(shift))


def predict(paths,workers,options,root):
    from calibration import predict_quality
    rank,shift=map(load,[root/'rank.npz',root/'shift.npz'])
    out={}
    truth={p.stem:list(objects(p)) for p in paths}
    it=map_images(read,inputs(paths,'cache'),workers,group='cache',**options)
    counts=np.zeros(3)
    for i,(path,(x,b,c,r,wh)) in enumerate(zip(paths,it,strict=True),1):
        u,q,avg=np.clip(predict_quality(x,rank)+.001,.0001,.99999).T
        moved=adjust(b,predict_quality(x,shift),wh)
        boxes=np.rint(.68*moved+.32*b).astype(int)
        scores=views.suppress(boxes,c,u**.32*q**.68)
        order=np.argsort(-scores,kind='stable')[:20]
        out[path.stem]=[{'class':CLASSES[c[j]],'box':boxes[j].tolist(),'score':float(scores[j])} for j in order]
        for name,box,diff in truth[path.stem]:
            if diff:continue
            counts[0]+=1
            counts[1]+=np.any((iou(boxes,box)>=.5)&(c==CLASSES.index(name)))
            counts[2]+=np.any((iou(boxes[order],box)>=.5)&(c[order]==CLASSES.index(name)))
        if i%500==0 or i==len(paths):logging.info('Scored %d %.1fs',i,perf_counter()-t)
    results=evaluate(truth,out)
    import json
    (root/'predictions.json').write_text(json.dumps(out))
    (root/'metrics.json').write_text(json.dumps(results))
    logging.info('%s oracle %s AP %.5f %.1fs',root,counts,results['mAP'],perf_counter()-t)
    logging.info('threshold %s',results['by_score'][1])


if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    t=perf_counter()
    name=sys.argv[1]
    folder=None if sys.argv[2]=='ref' else Path('runs')/sys.argv[2]
    n,workers=map(int,sys.argv[3:5])
    options=dict(folder=folder, n=n, detail='detail' in sys.argv,shape='shape' in sys.argv)
    root=Path('runs/panels')/name
    root.mkdir(exist_ok=True,parents=True)
    train,_,val=development_sets(DATA,None,None)
    with threadpool_limits(limits=1,user_api='blas'):
        if 'fit' in sys.argv:fit(train,workers,options,root)
        if 'predict' in sys.argv:predict(val,workers,options,root)
