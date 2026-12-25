import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score,mean_absolute_error
from pathlib import Path
v=pd.read_csv('var.csv',index_col=0)
allp=list(v.columns)
data={k:dict(np.load('cv'+k+'.npz')) for k in allp}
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
import itertools
# Training-only standardized ridge using per-section cross-products.
models=['focal','both','adjusted_focal','adjusted_both','adjusted_shuffled']
genes=pd.Index(data[allp[0]]['g'])
L=len(genes)
arr=np.column_stack((own,msg,cov,msg[perm],y,np.ones(len(y)))).astype(float)
G={k:arr[p==k].T@arr[p==k] for k in allp}
tot=sum(G.values())
targets=['signature','IMPDH1','IMPDH2','GMPS']
penalties=[.0004,.01,.1,1.,10.,100.]
records=[]
def fit(exclude):
    selected=v.drop(columns=exclude).sum(axis=1).nlargest(256).index
    i=genes.get_indexer(selected)
    assert min(i)>=0
    C=tot-sum(G[k] for k in exclude)
    n=C[-1,-1]
    mean=C[:-1,-1]/n
    gram=C[:-1,:-1]/n-np.outer(mean,mean)
    scale=np.sqrt(np.maximum(0,gram.diagonal()))
    scale[scale<1e-9]=1
    ctrl=np.arange(2*L,2*L+cov.shape[1])
    sets=[i,np.r_[i,i+L],np.r_[i,ctrl],np.r_[i,ctrl,i+L],np.r_[i,ctrl,i+2*L+cov.shape[1]]]
    for name,idx in zip(models,sets):
        S=scale[idx]
        xx=gram[np.ix_(idx,idx)]/np.outer(S,S)
        xy=gram[idx,-4:]/S[:,None]
        vals,vec=np.linalg.eigh(xx)
        rhs=vec.T@xy
        coefs=np.column_stack([rhs/(vals[:,None]+alpha) for alpha in penalties])
        coef=(vec@coefs)/S[:,None]
        for held in exclude:
            test=(p==held)
            pred=((arr[test][:,idx]-mean[idx])@coef).reshape(test.sum(),len(penalties),4)+mean[-4:]
            err=pred-y[test,None,:]
            r2=1-(err**2).sum(axis=0)/((y[test]-y[test].mean(0))**2).sum(0)
            mae=np.abs(err).mean(0)
            for j,alpha in enumerate(penalties):
                for k,target in enumerate(targets):
                    records.append(dict(outer=held if len(exclude)==1 else next(h for h in exclude if h!=held),validation=held,model=name,target=target,alpha_over_n=alpha,R2=r2[j,k],MAE=mae[j,k]))
for j,pair in enumerate(list(itertools.combinations(allp,2))+[(k,) for k in allp]):
    fit(list(pair))
    if j%10==0: print(j,flush=True)
df=pd.DataFrame(records)
key=['outer','model','target']
q=df[df.outer!=df.validation].groupby(key+['alpha_over_n'],as_index=False).R2.mean()
best=q.loc[q.groupby(key).R2.idxmax()].rename(columns={'R2':'mean_inner_R2'})
final=df[df.outer==df.validation].merge(best,on=key+['alpha_over_n'],validate='one_to_one').drop(columns=['validation'])
assert len(final)==11*5*4
final.to_csv('results/nested.csv',index=False)
q.to_csv('results/inner_scores.csv',index=False)
for target in targets:
    d=final[final.target==target].pivot(index='outer',columns='model',values='R2')
    if target=='signature':print(d.round(4).to_string())
    print(target,d.mean().round(5))
    for l,r in [('both','focal'),('adjusted_both','adjusted_focal'),('adjusted_both','adjusted_shuffled')]:
        delta=d[l]-d[r]
        print(l,r,'mean',delta.mean(),'median',delta.median(),'wins',sum(delta>0))

