from pathlib import Path
import sys
root=Path(sys.argv[1])
sys.path.append(str(root))
from classification import (h5py, np, pd, values, choose_rows, normalize_counts, csr_rows, variance, GUANINE, StandardScaler, make_model, logit_shap, classification_report, accuracy_score, f1_score)
from scipy import sparse as sp
D=np.load('labels.npz')
p,a,b,m,genes,ds=(D[k] for k in ['p','a','b','m','genes','ds'])
x=sp.load_npz('nuc.npz')
tr,va,te=[np.isin(p,t) for t in [ds[4:],ds[2:4],ds[:2]]]
top=np.argsort(-variance(x[tr]))[:1000]
idx=np.unique(np.r_[top,np.flatnonzero(np.isin(genes,GUANINE))])
names=genes[idx]
z=StandardScaler(with_mean=False).fit(x[tr][:,idx]).transform(x[:,idx]).tocsr()
ac="AC-progenitor-like"
out=Path('results')
out.mkdir(exist_ok=True)
for kind,y in [('broad',a),('fine',b)]:
    train=tr&(m=='Malignant')
    validation=va&(m=='Malignant')
    model=make_model().fit(z[train],y[train])
    dev=z[validation].toarray()-np.asarray(z[train].mean(0))
    tables=[]
    for state,coef in zip(model.classes_,model.coef_):
        positive=y[validation]==state
        phi=dev*coef
        d=pd.DataFrame(dict(state=state,gene=names,weight=coef,validation_n=positive.sum(),mean_abs_all=np.abs(phi).mean(0)))
        if positive.any():
            d['mean_abs_positive']=np.abs(phi[positive]).mean(0)
            d['mean_signed_positive']=phi[positive].mean(0)
        else:
            d['mean_abs_positive']=np.nan
            d['mean_signed_positive']=np.nan
        d['rank_all']=d.mean_abs_all.rank(method='min',ascending=False)
        d['rank_positive']=d.mean_abs_positive.rank(method='min',ascending=False)
        tables.append(d.sort_values('rank_all'))
    dt=pd.concat(tables)
    dt.to_csv(out/('by_state_'+kind+'.csv'),index=False)
    print(kind)
    print(dt[(dt.rank_positive<=3)].sort_values(['state','rank_positive']).groupby('state').gene.agg(list).to_string())
    print(dt[dt.gene.isin(GUANINE)].pivot(index='state',columns='gene',values='rank_all'))
