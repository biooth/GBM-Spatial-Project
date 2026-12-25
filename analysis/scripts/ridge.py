import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score,mean_absolute_error
from pathlib import Path
v=pd.read_csv('var.csv',index_col=0)
allp=list(v.columns)
data={k:dict(np.load('spot'+k+'.npz')) for k in allp}
st=sorted(set.intersection(*[set(h['st']) for h in data.values()]))
def join(key):
    return np.concatenate([h[key] for h in data.values()])
for h in data.values():
    h['fr']=h['fr'][:,pd.Index(h['st']).get_indexer(st)]
    h['nfr']=h['nfr'][:,pd.Index(h['st']).get_indexer(st)]
y=join('y').astype(float)
y=np.c_[y.mean(1),y]
p=np.concatenate([np.repeat(k,len(d['y'])) for k,d in data.items()])
own=join('z')
msg=join('msg')
cov=np.c_[join('depth'),join('fr')]
nfr=join('nfr')
rng=np.random.default_rng(42)
perm=np.concatenate([rng.permutation(np.flatnonzero(p==pid)) for pid in allp])
# Reuse Gram matrices across penalties. Express alpha as fraction of training size.
records=[]
for f in allp:
    te=p==f
    tr=~te
    sel=v.drop(columns=[f]).sum(axis=1).nlargest(256).index
    ix=pd.Index(data[allp[0]]['g']).get_indexer(sel)
    assert min(ix)>=0
    A=own[:,ix]
    B=msg[:,ix]
    for name,arr in [('focal',A),('both',np.c_[A,B]),('adjusted_focal',np.c_[A,cov]),('adjusted_both',np.c_[A,cov,B]),('adjusted_shuffled',np.c_[A,cov,B[perm]])]:
        sc=StandardScaler().fit(arr[tr].astype(float))
        X=sc.transform(arr[tr].astype(float))
        Z=sc.transform(arr[te].astype(float))
        mu=y[tr].mean(axis=0)
        gram=X.T@X
        rhs=X.T@(y[tr]-mu)
        for pen in (0.01,0.1,1.,10.):
            coef=np.linalg.solve(gram+np.eye(len(gram))*(pen*tr.sum()),rhs)
            pred=Z@coef+mu
            rr=r2_score(y[te],pred,multioutput='raw_values')
            ma=mean_absolute_error(y[te],pred,multioutput='raw_values')
            for j,target in enumerate(['signature','IMPDH1','IMPDH2','GMPS']):
                records.append(dict(fold=f,model=name,penalty=pen,spots=te.sum(),target=target,R2=rr[j],MAE=ma[j]))
    print(f)
df=pd.DataFrame(records)
df.to_csv('results/spatial_sensitivity.csv',index=False)
for pen in df.penalty.unique():
    q=df[(df.penalty==pen)&(df.target=='signature')]
    d=q.pivot(index='fold',columns='model',values='R2')
    print(pen,d.mean().round(4))
    for l,r in [('both','focal'),('adjusted_both','adjusted_focal'),('adjusted_both','adjusted_shuffled')]:
        delta=d[l]-d[r]
        print(l,r,'mean',delta.mean(),'median',delta.median(),'wins',sum(delta>0))
