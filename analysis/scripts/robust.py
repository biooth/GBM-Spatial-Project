from pathlib import Path
import sys
root=Path(sys.argv[1])
sys.path.append(str(root))
from classification import (h5py, np, pd, values, choose_rows, normalize_counts, csr_rows, variance, GUANINE, StandardScaler, make_model, logit_shap, classification_report, accuracy_score, f1_score)
from scipy import sparse as sp
D=np.load('labels.npz')
p,a,b,m,genes,ds=(D[k] for k in ['p','a','b','m','genes','ds'])
x=sp.load_npz('nuc.npz')
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from joblib import parallel_backend
parallel_backend("threading", n_jobs=3)
out=Path('results')
ac="AC-progenitor-like"
rows=[]
imp=[]
for pid in [ 'pilot' ]+list(ds):
    tr=~np.isin(p,ds[:4]) if pid=='pilot' else p!=pid
    va=np.isin(p,ds[2:4]) if pid=='pilot' else p==pid
    top=np.argsort(-variance(x[tr]))[:1000]
    idx=np.unique(np.r_[top,np.flatnonzero(np.isin(genes,GUANINE))])
    names=genes[idx]
    z=StandardScaler(with_mean=False).fit(x[tr][:,idx]).transform(x[:,idx]).tocsr().astype(float)
    for tag in ['mal','all']:
        mask=m=='Malignant' if tag=='mal' else np.ones(len(p),bool)
        t,v=[k&mask for k in [tr,va]]
        model=OneVsRestClassifier(LogisticRegression(solver="liblinear",C=1/(1e-4*t.sum()),tol=1e-4,max_iter=500),n_jobs=3).fit(z[t],a[t])
        model.coef_=np.vstack([est.coef_ for est in model.estimators_])
        shap=logit_shap(model,z[v],z[t])
        niter=max(est.n_iter_[0] for est in model.estimators_)
        row={'donor':pid,'type':tag,'n':sum(v),'max_iter':niter,'accuracy':accuracy_score(a[v],model.predict(z[v]))}
        for g in GUANINE:
            row[g]=int((shap>shap[names==g][0]).sum()+1)
        print(row)
        rows.append(row)
        pd.DataFrame(rows).to_csv(out/'sensitivity.csv',index=False)
        c=model.coef_[list(model.classes_).index(ac)]
        phi=(z[v&(a==ac)].toarray()-np.asarray(z[t].mean(0)))*c
        scores=np.abs(phi).mean(0)
        for j in np.argsort(-scores)[:20]:
            imp.append(dict(donor=pid,type=tag,gene=names[j],AC_rank=int(1+sum(scores>scores[j])),direction=np.sign(c[j]),signed=phi[:,j].mean()))
        pd.DataFrame(imp).to_csv(out/'AC_sensitivity.csv',index=False)
