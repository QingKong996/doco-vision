from time import perf_counter
from pathlib import Path
import logging
import sys

import numpy as np
from scipy.linalg.blas import ssyrk
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import compound
from prepare import images
from voc import CLASSES,objects
for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent / 'helpers', Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[2]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from prior import training_targets,project

def normalize(data):
    np.copysign(np.sqrt(np.abs(data)),data,out=data)
    energy=np.einsum('ijk,ijk->ij',data,data)
    data/=(2+np.sqrt(energy))[:,:,None]**.55
    flat=data.reshape(len(data),-1)
    flat/=np.sqrt(np.einsum('ij,ij->i',flat,flat)+1.e-7)[:,None]
    return flat

def kernel(paths,count,out):
    if (out/'kernel.npy').exists():
        return np.load(out/'kernel.npy')
    f=out/'partial.npz'
    if f.is_file() and f.stat().st_size>0:
        with np.load(f) as d:
            gram=d['gram'].copy(order='F')
            start=int(d['next'])
    else:
        gram=np.zeros((len(paths),len(paths)),np.float32,order='F')
        start=0
    array=np.empty((len(paths),4,compound.WORDS,2*compound.FULL+1),np.float16)
    for i,p in enumerate(paths):
        array[i]=np.load(out/'cache'/(p.stem+'.npy'))
    logging.info('Pyramid raw dimensions %s %.1fs',array.shape,perf_counter()-tick)
    tiles=[(0,1,2,3),(0,2),(1,3),(0,1),(2,3),(0,),(1,),(2,),(3,)]
    scales=np.array([5.,1.,1.,.75,.75,.5,.5,.5,.5])
    scales/=scales.sum()
    for i in range(start,len(tiles)):
        x=np.empty((len(paths),array.shape[2]*array.shape[3]),np.float32)
        for j in range(0,len(paths),256):
            block=slice(j,j+256)
            v=array[block][:,tiles[i]].sum(1,dtype=np.float32)
            x[block]=normalize(v)
        x-=x[:count].mean(0)
        gram=ssyrk(scales[i],x.T,beta=1.,lower=1,c=gram,trans=1,overwrite_c=True)
        del x
        logging.info('Block %d %.1fs',i,perf_counter()-tick)
        if (i+1)%3==0:
            np.savez(out/'current.npz',gram=gram,next=i+1)
            (out/'current.npz').replace(f)
    np.save(out/'kernel.part.npy',gram)
    (out/'kernel.part.npy').replace(out/'kernel.npy')
    return gram

def metrics(truth,outputs):
    for name,x in outputs.items():
        scores=[]
        for y,z in zip(truth.T,x.T):
            ids=y>=0
            scores.append(average_precision_score(y[ids],z[ids]))
        logging.info('%s mean class AP %.5f %s',name,np.mean(scores),np.round(scores,3))

def main(out):
    a,b,c=images()
    train=a+b
    gram=kernel(train+c,len(train),out)
    y=np.stack([training_targets(p) for p in train])
    previous=np.load('runs/layout/kernel.npy',mmap_mode='r')
    for name,n,rows,paths in [('heldout',len(a),slice(len(a),len(train)),b),
                              ('combined',len(train),slice(len(train),None),c)]:
        logging.info('Projecting %s',name)
        pred=project(gram,y[:n],rows,.65)
        with np.load(Path('runs/layout')/(name+'.npz')) as d:
            old=d['pred']
            labels=d['names']
        assert labels.tolist()==[p.stem for p in paths]
        blend=project(.55*gram+.45*previous,y[:n],rows,.55)
        np.savez(out/(name+'.npz'),names=labels,pred=pred,blend=blend)
        logging.info('%s complete %.1fs',name,perf_counter()-tick)
    truth=np.stack([training_targets(p) for p in c])[:,:20,0]
    scores=[(k,z[:,:20,0]) for k,z in [('original',old),('compound',pred),('blend',blend),('average',.5*(old+pred))]]
    metrics(truth,dict(scores))
    logging.info('Total %.1fs',perf_counter()-tick)

if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    tick=perf_counter()
    with threadpool_limits(limits=int(sys.argv[1]),user_api='blas'):
        main(Path('runs/scenes'))
