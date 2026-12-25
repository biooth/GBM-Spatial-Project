from pathlib import Path
import sys
root=Path(sys.argv[1])
sys.path.append(str(root))
from classification import (h5py, np, pd, values, choose_rows, normalize_counts, csr_rows, variance, GUANINE, StandardScaler, make_model, logit_shap, classification_report, accuracy_score, f1_score)
from scipy import sparse as sp
D=np.load('labels.npz')
p,a,b,m,genes,ds=(D[k] for k in ['p','a','b','m','genes','ds'])
x=sp.load_npz('nuc.npz')
out=Path('results')
y=x[:,[list(genes).index(g) for g in GUANINE]].toarray()
rows=[]
for label in np.unique(a[m=='Malignant']):
    for pid in ds:
        t=(p==pid)&(m=='Malignant')
        pos=t&(a==label)
        neg=t&(a!=label)
        if not pos.sum(): continue
        for j,g in enumerate(GUANINE):
            rows.append(dict(donor=pid,state=label,gene=g,n=pos.sum(),n_other=neg.sum(),state_mean=y[pos,j].mean(),other_mean=y[neg,j].mean(),state_detect=(y[pos,j]>0).mean(),other_detect=(y[neg,j]>0).mean()))
df=pd.DataFrame(rows)
df['difference']=df.state_mean-df.other_mean
df.to_csv(out/'within_patient_expression.csv',index=False)
for (lab,g),z in df.groupby(['state','gene']):
    sub=z[z.n>=20]
    print(lab,g,len(z),sum(z.difference>0),round(z.difference.median(),4),round(z.state_mean.mean(),4),round(z.other_mean.mean(),4),len(sub),sum(sub.difference>0))
print(df[((df.state=='Proliferative')&(df.gene=='GMPS'))|((df.state=='Hypoxic')&(df.gene=='IMPDH2'))].round(3).to_string(index=False))
