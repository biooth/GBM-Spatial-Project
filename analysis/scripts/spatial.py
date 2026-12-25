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
records=[]
for f in ['pilot']+allp:
    tt=['AT10','AT4','AT5'] if f=='pilot' else [f]
    te=np.isin(p,tt)
    tr=~te
    sel=v.drop(columns=tt).sum(axis=1).nlargest(256).index
    ix=pd.Index(data[allp[0]]['g']).get_indexer(sel)
    assert min(ix)>=0
    A=own[:,ix]
    B=msg[:,ix]
    for name,arr in [('focal',A),('neighbor',B),('both',np.c_[A,B]),('adjusted_focal',np.c_[A,cov]),('adjusted_both',np.c_[A,cov,B]),('adjusted_shuffled',np.c_[A,cov,B[perm]]),('adjusted_neighbor_fractions',np.c_[A,cov,nfr])]:
        sc=StandardScaler().fit(arr[tr].astype(float))
        model=Ridge(alpha=10).fit(sc.transform(arr[tr].astype(float)),y[tr])
        yp=model.predict(sc.transform(arr[te].astype(float)))
        rr=r2_score(y[te],yp,multioutput='raw_values')
        ma=mean_absolute_error(y[te],yp,multioutput='raw_values')
        for j,target in enumerate(['signature','IMPDH1','IMPDH2','GMPS']):
            records.append(dict(fold=f,model=name,spots=te.sum(),target=target,R2=rr[j],MAE=ma[j]))
    print(f,[round(r['R2'],4) for r in records[-28::4]])
df=pd.DataFrame(records)
df.to_csv('results/spatial.csv',index=False)
for target in df.target.unique():
    q=df[(df.fold!='pilot')&(df.target==target)]
    d=q.pivot(index='fold',columns='model',values='R2')
    print(target,d.mean().round(4))
    for l,r in [('both','focal'),('adjusted_both','adjusted_focal'),('adjusted_neighbor_fractions','adjusted_focal')]:
        delta=d[l]-d[r]
        print(l,'mean',delta.mean(),'median',delta.median(),'wins',sum(delta>0))
