import logging
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from time import perf_counter
import numpy as np
from scipy.linalg.blas import ssyrk
from scipy.linalg.lapack import sposv
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path.cwd()))
from voc import subset,objects,CLASSES

def training_targets(path):
    base=path.parent.parent/'Annotations'/(path.stem+'.xml')
    root=ET.parse(base)
    w,h=(float(root.findtext('size/'+name)) for name in ('width','height'))
    y=np.zeros((21,32),np.float32)
    pts=np.arange(3)/3
    x,ygrid=np.meshgrid(pts,pts)
    lo=np.column_stack((x.ravel(),ygrid.ravel()))
    center=lo+1/6
    difficult=np.zeros(21,bool)
    for label,box,diff in objects(path):
        j=CLASSES.index(label)
        if diff:
            difficult[j]=True
            continue
        b=np.float64(box)/[w,h,w,h]
        width,height=b[2:]-b[:2]
        area=width*height
        point=.5*(b[:2]+b[2:])
        coverage=np.minimum(b[2:],lo+1/3)-np.maximum(b[:2],lo)
        hit=9*np.maximum(0.,coverage).prod(1)
        r=np.sqrt(area)*.22+.103
        kernel=np.exp(-.5*((center-point)**2).sum(1)/r**2)
        for idx in (j,20):
            y[idx,0]=1
            y[idx,1]+=1
            y[idx,2]=max(y[idx,2],np.sqrt(area))
            y[idx,3:12]=np.maximum(y[idx,3:12],hit)
            y[idx,12:21]=np.maximum(y[idx,12:21],kernel)
            y[idx,21+np.searchsorted([.015,.065,.24],area)]=1.
            y[idx,25+np.searchsorted([.65,1.45],(box[2]-box[0])/(box[3]-box[1]))]=1.
            y[idx,28:]+=np.array([point[0],point[1],width,height])
    y[:,28:]/=np.maximum(y[:,1:2],1.)
    y[:,1]=np.log1p(y[:,1])
    y[difficult&(y[:,0]==0),0]=-1.
    return y

def kernel(paths,count,ref):
    src=Path('runs/rich')
    f=ref/'kernel.npy'
    if f.is_file():
        return np.load(f)
    n=len(paths)
    feat=np.empty((9,n,18624),np.float16)
    for i,p in enumerate(paths):
        split='train' if i<count else 'val'
        with np.load(src/split/(p.stem+'.npz')) as row:feat[:,i]=row['scene']
    gram=np.zeros((n,n),np.float32,order='F')
    logging.info('Features loaded %s',feat.shape)
    for i,(x,w) in enumerate(zip(feat,[4,1,1,.5,.5,.5,.5,.5,.5])):
        data=x.astype(np.float32)
        data-=data[:count].mean(0)
        gram=ssyrk(w/9,data.T,trans=1,lower=1,c=gram,beta=1.,overwrite_c=True)
        logging.info('Stats block %d in %.1fs',i,perf_counter()-start)
        del data
    np.save(ref/'kernel.part.npy',gram)
    (ref/'kernel.part.npy').replace(f)
    return gram

def project(kernel,train,rows,alpha):
    n=len(train)
    y=train.copy()
    for j in range(20):
        p=y[:,j,0]
        p[p<0]=p[p>=0].mean()
    shape=y.shape[1:]
    y=y.reshape(n,-1)
    bias=y.mean(0)
    x=kernel[:n,:n].copy(order='F')
    x.flat[::n+1]+=alpha
    with threadpool_limits(limits=6,user_api='blas'):
        _,solution,err=sposv(x,np.asfortranarray(y-bias),lower=True,overwrite_a=True,overwrite_b=True)
    if err:raise ValueError(err)
    test=kernel[rows,:n]
    out=test@solution+bias
    return out.reshape(-1,*shape)

def neighbors(kernel,train,rows,k=40):
    test=kernel[rows,:len(train)]
    ids=np.argpartition(-test,k-1,axis=1)[:,:k]
    val=np.take_along_axis(test,ids,axis=1)
    weights=np.maximum(val,0.)**4
    weights/=np.maximum(1e-8,weights.sum(1,keepdims=True))
    return np.einsum('ij,ijuv->iuv',weights,train[ids])

def solve(out):
    paths12=subset('data/VOCdevkit',2012,'trainval',None)
    paths7=subset('data/VOCdevkit',2007,'train',None)
    val=subset('data/VOCdevkit',2007,'val',None)
    train=paths12+paths7
    y=np.stack([training_targets(p) for p in train])
    logging.info('Layout targets %s',y.shape)
    gram=kernel(train+val,len(train),out)
    for label,n,idx,paths in [('heldout',len(paths12),slice(len(paths12),len(train)),paths7),
                              ('combined',len(train),slice(len(train),None),val)]:
        logging.info('Context spatial %s',label)
        linear=project(gram,y[:n],idx,.75)
        knn=neighbors(gram,y[:n],idx)
        nonlinear=project(gram*gram,y[:n],idx,.08)
        np.savez(out/(label+'.npz'),names=[p.stem for p in paths],pred=linear,top=knn,nl=nonlinear)
        logging.info('%s scores done %.1f',label,perf_counter()-start)
    truth=np.stack([training_targets(p) for p in val])[:,:20,0]
    for key,s in [('base',linear),('knn',knn),('nonlinear',nonlinear),('both',linear+.5*nonlinear)]:
        ap=[average_precision_score(t[t>=0],v[t>=0]) for t,v in zip(truth.T,s[:,:20,0].T)]
        logging.info('%s image AP %.4f',key,np.mean(ap))

if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    out=Path('runs/layout')
    out.mkdir(exist_ok=True,parents=True)
    start=perf_counter()
    with threadpool_limits(limits=int(sys.argv[1]),user_api='blas'):
        solve(out)
