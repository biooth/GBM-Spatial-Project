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
summary=[]
for tag,y in [('all_broad',a),('mal_broad',a),('mal_fine',b),('all_fine',b)]:
    mask=m=='Malignant' if tag.startswith('mal') else np.ones(len(p),bool)
    t,v,e=[k&mask for k in [tr,va,te]]
    print(tag,t.sum(),v.sum(),e.sum(),len(np.unique(y[mask])),len(np.unique(y[t])),len(np.unique(y[e])))
    for test,keep in [('full',np.ones(len(names),bool)),('omit',~np.isin(names,GUANINE))]:
        if test=='omit' and tag.startswith('all'):continue
        model=make_model().fit(z[t][:,keep],y[t])
        pred=model.predict(z[e][:,keep])
        met=dict(accuracy=accuracy_score(y[e],pred),macro_f1=f1_score(y[e],pred,average='macro',zero_division=0),iterations=model.n_iter_)
        print(test,met)
        summary.append(dict(task=tag,model=test,n_train=t.sum(),n_validation=v.sum(),n_test=e.sum(),n_classes=len(model.classes_),**met))
        pd.DataFrame(summary).to_csv(out/'performance.csv',index=False)
        if test=='omit':continue
        report=pd.DataFrame(classification_report(y[e],pred,zero_division=0,output_dict=True)).T
        report.to_csv(out/(tag+'_test.csv'))
        shap=logit_shap(model,z[v],z[t])
        df=pd.DataFrame({'gene':names,'mean_abs_shap':shap}).sort_values('mean_abs_shap',ascending=False)
        df['rank']=np.arange(1,len(df)+1)
        print(df.gene[:10].tolist(),df[df.gene.isin(GUANINE)])
        df.to_csv(out/(tag+'_ranks.csv'),index=False)
        if 'broad' in tag:
            print(report.loc[ac])
            coef=model.coef_[list(model.classes_).index(ac)]
            phi=(z[v].toarray()-np.asarray(z[t].mean(0)))*coef
            va_ac=y[v]==ac
            print('n_ac_val',sum(va_ac),'n_ac_pred',sum(pred==ac))
            q=pd.DataFrame(dict(gene=names,coefficient=coef,abs_all_validation=np.abs(phi).mean(0),abs_true_AC=np.abs(phi[va_ac]).mean(0),signed_true_AC=phi[va_ac].mean(0),mean_in_AC_train=x[t&(y==ac)][:,idx].mean(0).A1,mean_in_others_train=x[t&(y!=ac)][:,idx].mean(0).A1)).sort_values('abs_true_AC',ascending=False)
            print(q.head(10).round(3).to_string(index=False))
            q.to_csv(out/(tag+'_AC.csv'),index=False)
