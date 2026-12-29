"""One-hop graph regression with paired, whole-donor test folds. CPU only."""
from pathlib import Path
import sys, time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import r2_score, mean_absolute_error

TARGETS={'GMPS','IMPDH1','IMPDH2'}
STEPS=24
WIDTH=8
SEED=42

def standardize(X, train):
    """No information from test patients in scaling or missing-value imputation."""
    Z=X[train].astype(float)
    available=np.isfinite(Z).any(0)
    mu=np.zeros(X.shape[1])
    sd=np.ones_like(mu)
    mu[available]=np.nanmean(Z[:,available],axis=0)
    sd[available]=np.nanstd(Z[:,available],axis=0)
    usable=available & (sd>1e-8)
    sd[~usable]=1
    S=(X-mu.astype('f'))/sd.astype('f')
    S[:,~usable]=0
    # Missing fractions = training mean after centering. Limit extreme outliers.
    return np.ascontiguousarray(np.nan_to_num(S,nan=0.).clip(-5,5),dtype='f')

def forward(X,A,params):
    # Two trained encoders. Only messages from the second cross an edge.
    W,b,V,c,u,d=params
    H=np.tanh(X@W+b)
    k=H.shape[1]//2
    joined=np.hstack([H[:,:k],A@H[:,k:]])
    Z=np.tanh(joined@V+c)
    return (Z@u+d).ravel(), (H,joined,Z)

def loss_grad(X,A,y,params):
    pred,(H,joined,Z)=forward(X,A,params)
    W,b,V,c,u,d=params
    error=pred-y
    B=(error/len(y))[:,None]
    G=(B@u.T)*(1-Z**2)
    J=G@V.T
    k=J.shape[1]//2
    # Send each receiving spot's gradient back to the spots that supplied it.
    D=np.hstack([J[:,:k],A.T@J[:,k:]])*(1-H**2)
    return np.mean(error**2)/2,[X.T@D,D.sum(0),joined.T@G,G.sum(0),Z.T@B,B.sum(0)]

def initialize(P,seed):
    rng=np.random.default_rng(seed)
    def weight(n,m,scale):
        return (rng.normal(size=(n,m))*scale/np.sqrt(n)).astype('f')
    return [weight(P,2*WIDTH,.35),np.zeros(2*WIDTH,'f'),weight(2*WIDTH,WIDTH,1.),
            np.zeros(WIDTH,'f'),weight(WIDTH,1,.35),np.zeros(1,'f')]

def fit(X,A,y,seed):
    """Full-batch Adam on training nodes only. Fixed budget, no test selection."""
    mu,sd=y.mean(),y.std()
    y=(y-mu)/sd
    params=initialize(X.shape[1],seed)
    m=[np.zeros_like(w) for w in params]
    v=[np.zeros_like(w) for w in params]
    losses=[]
    for t in range(1,STEPS+1):
        loss,grads=loss_grad(X,A,y,params)
        losses.append(float(loss))
        for j,g in enumerate(grads):
            m[j]=.9*m[j]+.1*g
            v[j]=.999*v[j]+.001*g*g
            params[j]-=.002*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
    assert np.isfinite(losses).all()
    return params,mu,sd,losses

def graph(blocks,mode,seed):
    if mode=='focal':
        return sparse.eye(sum(B.shape[0] for B in blocks),format='csr',dtype='f')
    if mode=='shuffled':
        rng=np.random.default_rng(seed)
        order=[rng.permutation(B.shape[0]) for B in blocks]
        blocks=[B[q][:,q] for B,q in zip(blocks,order)]
    elif mode!='neighbors':
        raise ValueError(mode)
    A=sparse.block_diag(blocks,format='csr')
    assert not A.diagonal().any()
    return A

def experiment(cache,out,seed=SEED,setting='full'):
    out.mkdir(exist_ok=False,parents=True)
    panels=pd.read_csv(cache/'panels.csv',keep_default_na=False)
    present=pd.read_csv(cache/'state_availability.csv',index_col=0)
    patients=list(panels)
    blocks={p:sparse.load_npz(cache/(p+'_A.npz')) for p in patients}
    data={p:dict(np.load(cache/(p+'.npz'))) for p in patients}
    states={'full':np.ones(len(present),bool),'shared':present.all(axis=1).to_numpy(),
            'none':np.zeros(len(present),bool)}[setting]
    logs=[]; tables=[]; curves=[]
    for held in patients:
        start=time.monotonic()
        train=[p for p in patients if p!=held]
        order=train+[held]
        assert held not in train and len(set(order))==11
        names=list(panels[held])
        assert not TARGETS.intersection(names) and len(set(names))==1003
        features=[]
        for p in order:
            r=data[p]
            ix=pd.Index(r['genes']).get_indexer(names)
            assert min(ix)>=0
            features.append(np.column_stack([r['X'][:,ix],r['depth'],r['frac'][:,states]]))
        raw=np.vstack(features)
        del features
        y=np.concatenate([data[p]['y'] for p in order])
        n=len(y)-len(data[held]['y'])
        X=standardize(raw,slice(0,n))
        del raw
        test=data[held]
        table=pd.DataFrame(dict(donor=held,row=test['row'],col=test['col'],observed=y[n:]))
        for mode in ['focal','neighbors','shuffled']:
            A=graph([blocks[p] for p in train],mode,seed)
            T=graph([blocks[held]],mode,seed+1000)
            params,mu,sd,losses=fit(X[:n],A,y[:n],seed)
            pred=forward(X[n:],T,params)[0]*sd+mu
            table[mode]=pred
            logs.append(dict(donor=held,mode=mode,spots=len(pred),states=states.sum(),seed=seed,
                             R2=r2_score(y[n:],pred),MAE=mean_absolute_error(y[n:],pred),
                             RMSE=np.sqrt(np.mean((pred-y[n:])**2))))
            curves.extend(dict(donor=held,mode=mode,step=j+1,loss=x) for j,x in enumerate(losses))
            if mode=='neighbors':
                # Store weights and train-only transformation for the held-out graph.
                tr=np.vstack([np.column_stack([data[p]['X'][:,pd.Index(data[p]['genes']).get_indexer(names)],
                                               data[p]['depth'],data[p]['frac'][:,states]]) for p in train]).astype(float)
                ok=np.isfinite(tr).any(0)
                means=np.zeros(tr.shape[1]); stds=np.zeros_like(means)
                means[ok]=np.nanmean(tr[:,ok],axis=0)
                stds[ok]=np.nanstd(tr[:,ok],axis=0)
                del tr
                np.savez(out/(held+'_weights.npz'),*params,mu=mu,sd=sd,means=means,stds=stds,
                         names=names,states=present.index[states].to_numpy(str))
        tables.append(table)
        df=pd.DataFrame(logs)
        df.to_csv(out/'metrics.csv',index=False)
        print(held,df.tail(3).R2.round(5).tolist(),round(time.monotonic()-start,1),'sec',flush=True)
    pd.concat(tables).to_csv(out/'predictions.csv',index=False)
    pd.DataFrame(curves).to_csv(out/'loss.csv',index=False)
    d=df.pivot(index='donor',columns='mode',values='R2')
    print(d.mean(),(d.neighbors-d.focal).mean(),(d.neighbors>d.focal).sum())

if __name__=='__main__':
    experiment(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
