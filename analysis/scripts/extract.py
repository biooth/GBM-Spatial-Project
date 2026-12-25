from pathlib import Path
import sys
root=Path(sys.argv[1])
sys.path.append(str(root))
from classification import (h5py, np, pd, values, choose_rows, normalize_counts, csr_rows, variance, GUANINE, StandardScaler, make_model, logit_shap, classification_report, accuracy_score, f1_score)
from scipy import sparse as sp
rng=np.random.default_rng(42)
with h5py.File(Path(sys.argv[2]),'r') as f:
    pat=values(f['obs/donor_id'])
    a,b,m=[values(f['obs/'+k]) for k in ['annotation_coarse','annotation_granular','cell_status']]
    eligible=np.flatnonzero(pd.notna(pat)&pd.notna(a)&pd.notna(b))
    rows=eligible[choose_rows(pat[eligible],np.ones(len(eligible)),1500,rng)]
    genes=values(f['var/SYMBOL']).astype(str)
    uniq,c=np.unique(genes,return_counts=True)
    keep=~np.isin(genes,uniq[c>1])
    p=pat[rows].astype(str)
    ds=np.unique(p)
    rng.shuffle(ds)
    print(ds,len(p),np.unique(m[rows],return_counts=True),np.unique(a[rows][m[rows]=='Malignant'],return_counts=True))
    np.savez('labels.npz',a=a[rows].astype(str),b=b[rows].astype(str),m=m[rows].astype(str),p=p,genes=genes[keep],ds=ds)
    x=normalize_counts(csr_rows(f['X'],rows)[:,keep])
sp.save_npz('nuc.npz',x,compressed=False)
print(x.shape)
