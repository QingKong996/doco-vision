import sys
import logging
from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent / 'helpers', Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[2]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from fisher import read_image
from regions import gradient_map
from templates import LBP

SCALES=(10,14,20,28,40,56,80,112)
WORDS=256
D=64
FULL=102

@lru_cache(maxsize=160)
def positions(h,w):
    x,y=np.meshgrid(np.arange(2,w-1),np.arange(2,h-1))
    step=np.array([-3,-1,1,3],np.int32)
    col=(x.ravel()[:,None]+step).clip(0,w-1)
    row=(y.ravel()[:,None]+step).clip(0,h-1)
    u=2*x.ravel()/w-1
    v=2*y.ravel()/h-1
    s=np.log(np.sqrt(w*h)/40.)
    pos=np.column_stack((u,v,np.abs(u),u*u+v*v,np.full(len(u),s),np.full(len(u),np.log(w/h))))
    bins=(2*(x.ravel()*2>=w)+(y.ravel()*2>=h)).astype(np.int32)
    return col,row,pos.astype(np.float32),bins

def root(x):
    data=np.maximum(x.reshape(-1,128),0.)
    norm=np.sqrt(np.einsum('ij,ij->i',data,data)+196.)
    data/=norm[:,None]
    np.minimum(data,.23,out=data)
    data/=data.sum(1,keepdims=True)+.13
    return np.sqrt(data,out=data),np.log(norm)

def texture(gray,lab,nx,ny):
    h,w=gray.shape
    rim=cv2.copyMakeBorder(gray,1,1,1,1,cv2.BORDER_REFLECT_101)
    base=gray.astype(np.int16)
    hi=np.zeros_like(gray)
    lo=np.zeros_like(gray)
    for y,x in ((0,0),(0,1),(0,2),(1,2),(2,2),(2,1),(2,0),(1,0)):
        d=rim[y:y+h,x:x+w]-base
        hi=(hi<<1)|(d>4)
        lo=(lo<<1)|(d< -4)
    f=np.zeros((h*w,12),np.float32)
    rows=np.arange(len(f))
    f[rows,LBP[hi.ravel()]]=1.
    f[rows,6+LBP[lo.ravel()]]=1.
    hist=cv2.resize(f.reshape(h,w,-1),(nx,ny),interpolation=cv2.INTER_AREA)
    color=(cv2.resize(lab,(nx,ny),interpolation=cv2.INTER_AREA).astype(np.float32)-128.)/np.float32([65,28,28])
    a=cv2.blur(np.dstack((color,hist)),(2,2))
    cells=np.lib.stride_tricks.sliding_window_view(a,(4,4),axis=(0,1))[:,:,:,1::2,1::2].reshape(-1,15,4)
    return np.hstack((cells[:,:3].reshape(-1,12), np.sqrt(np.maximum(0.,cells[:,3:])).reshape(-1,48)))

def describe(image):
    h,w=image.shape[:2]
    aspect=np.clip(w/h,.45,2.3)**.40
    lab=cv2.cvtColor(image,cv2.COLOR_BGR2LAB)
    streams=[[],[],[],[],[]]
    for n in SCALES:
        nx,ny=round(n*aspect),round(n/aspect)
        frame=cv2.resize(lab,(3*nx,3*ny),interpolation=cv2.INTER_AREA if 3*n<=max(h,w) else cv2.INTER_LINEAR)
        light=cv2.GaussianBlur(frame[:,:,0],(3,3),.65)
        hist=gradient_map(light,signed=True)
        hist=cv2.blur(cv2.blur(hist,(3,3)),(3,3))[1::3,1::3]
        blocks=np.lib.stride_tricks.sliding_window_view(hist,(4,4),axis=(0,1))
        near,mag=root(blocks)
        x,y,pos,bins=positions(ny,nx)
        context=cv2.blur(hist,(3,3))[y[:,:,None],x[:,None,:]]
        far,gain=root(context.transpose(0,3,1,2))
        colors=texture(light,frame,nx,ny)
        col=np.column_stack((colors,mag-.6*gain,mag))
        for dest,val in zip(streams,[near,far,col,pos,bins]):dest.append(val)
    return tuple(np.concatenate(group) for group in streams)

def sample(path):
    rng=np.random.default_rng(int(path.stem.replace('_','')))
    parts=describe(read_image(path))
    count=len(parts[0])
    idx=rng.choice(count,size=192,replace=False)
    return tuple(x[idx] for x in parts[:4])

def project(x,model):
    z=[]
    for v,k in zip(x[:3],('near','far','aux')):
        z.append((v-model[k+'_mean'])@model[k+'_pr'])
    z.append((x[3]-model['spatial_mean'])/model['spatial_std'])
    # Core gradient, auxiliary appearance and wider context participate in the mixture.
    data=np.hstack((z[0],z[2][:,:10],z[1][:,:6],z[1][:,6:],z[2][:,10:],z[3])).clip(-4.,4.)
    return data

def train(paths,pool):
    batch=np.random.default_rng(42).choice(paths,min(len(paths),1050),replace=False)
    x=tuple(map(np.vstack,zip(*pool.map(sample,batch,chunksize=3))))
    params=dict(spatial_mean=x[3].mean(0),spatial_std=x[3].std(0).clip(.01))
    logging.info('PCA from %s patch rows',x[0].shape)
    with threadpool_limits(limits=8,user_api='blas'):
        for key,a,d in zip(('near','far','aux'),x,(48,24,24)):
            pca=PCA(n_components=d,svd_solver='covariance_eigh').fit(a.astype(np.float64))
            params[key+'_mean']=pca.mean_.astype(np.float32)
            params[key+'_pr']=(pca.components_.T/np.sqrt(pca.explained_variance_+.007*pca.explained_variance_.mean())).astype(np.float32)
        z=project(x,params)
        assert z.shape[1]==FULL
        y=np.ascontiguousarray(z[:,:D])
        gmm=GaussianMixture(WORDS,reg_covar=.09,random_state=42,init_params='k-means++',
                              covariance_type='diag',max_iter=32,tol=.01).fit(y)
        assignments=gmm.predict_proba(y)
        total=assignments.sum(0)[:,None]+1.e-6
        means=assignments.T@z/total
        variance=assignments.T@(z*z)/total-means*means
        sigma=np.sqrt(np.maximum(.04,variance)+.09)
        means[:,:D]=gmm.means_
        sigma[:,:D]=np.sqrt(gmm.covariances_)
        precision=1./(sigma[:,:D]**2)
        bias=np.log(gmm.weights_)-np.log(sigma[:,:D]).sum(1)-.5*(means[:,:D]**2*precision).sum(1)
        params.update(means=means,sigma=sigma,bias=bias,mass=gmm.weights_)
    logging.info('Vocabulary %s steps %d',means.shape,gmm.n_iter_)
    return {k:np.asarray(v,np.float32) for k,v in params.items()}

def encode(image,m):
    data=describe(image)
    z=project(data,m)
    bins=data[4]
    means,sigma=m['means'],m['sigma']
    core=np.ascontiguousarray(z[:,:D])
    prec=1./np.square(sigma[:,:D])
    logp=core@(means[:,:D]*prec).T-.5*np.square(core)@prec.T+m['bias']
    rows=np.arange(len(core))
    a=logp.argmax(1)
    peak=logp[rows,a].copy()
    logp[rows,a]=-np.inf
    b=logp.argmax(1)
    prob=1./(1.+np.exp((logp[rows,b]-peak)/1.38))
    keep=prob<.98
    prob[~keep]=1.
    selected=np.r_[rows,rows[keep]]
    words=np.r_[a,b[keep]]
    level=data[3][selected,4]
    weight=np.r_[prob,1-prob[keep]]*np.exp(-.6*level)
    r=(z[selected]-means[words])/sigma[words]
    stats=np.column_stack((np.full(len(r),2.,np.float32),r,.70710678*(r*r-1.)))
    stats*=weight[:,None]
    group=bins[selected]*WORDS+words
    table=csr_matrix((np.ones(len(group),np.float32),(group,np.arange(len(group)))),shape=(4*WORDS,len(group)))
    fv=(table@stats).reshape(4,WORDS,-1)
    fv/=np.sqrt(m['mass'][None,:,None]*len(z))
    return fv
