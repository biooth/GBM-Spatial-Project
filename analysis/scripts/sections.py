from pathlib import Path
import sys
root=Path(sys.argv[1])
sys.path.append(str(root))
from spatial_pilot import (h5py, np, index, values, csr_rows, normalize_counts, variance, TARGETS, adjacency)
import pandas as pd
def read(path):
    with h5py.File(path,"r") as f:
        genes = index(f["var"])
        types = values(f["var/feature_types"])
        uniq,counts = np.unique(genes[types == "Gene Expression"],return_counts=True)
        duplicates = set(uniq[counts>1])
        if duplicates.intersection(TARGETS): raise ValueError(f"Duplicate target gene in {path}")
        idx = np.flatnonzero((types == "Gene Expression") & ~np.isin(genes,list(duplicates)))
        genes = genes[idx]
        tissue = np.flatnonzero(values(f["obs/in_tissue"]) == 1)
        mat = csr_rows(f["X"],tissue)[:,idx]
        targets = np.array([list(genes).index(g) for g in TARGETS])
        feature_mask = ~np.isin(genes,TARGETS)
        # Normalize against non-target counts only, so input scaling cannot
        # leak any focal or neighboring target-gene measurements.
        x = mat[:,feature_mask]
        denom = np.asarray(x.sum(axis=1)).ravel()
        y = normalize_counts(mat[:,targets],denom).toarray()
        x = normalize_counts(x,denom)
        rr = values(f["obs/array_row"])[tissue]
        cc = values(f["obs/array_col"])[tissue]
        xy = f["obsm/spatial"][tissue,:]
        a,deg = adjacency(rr,cc)
        keep = (deg > 0) & (denom > 0)
        # Messages are aggregated only inside a section; no patient-to-patient edges.

        states=np.flatnonzero(types=="Cell state abundances")
        ab=csr_rows(f['X'],tissue)[:,states].toarray()
        fr=ab/np.maximum(ab.sum(1,keepdims=True),1e-9)
        print(path.name,keep.sum(),len(states),np.sum(ab.sum(1)==0),np.isfinite(fr).all())
        return genes[feature_mask], x, a, keep, y, denom, index(f['var'])[states],fr
files=(root/'spatial_sections.txt').read_text(encoding='utf-8-sig').strip().splitlines()
V={}
for name in files:
    g,x,a,keep,y,den,st,fr=read(Path(sys.argv[3])/name)
    V[name.split('-')[0]]=pd.Series(variance(x),index=g)
v=pd.DataFrame(V).dropna()
v.to_csv('var.csv')
sub=set()
for pid in list(v.columns)+['pilot']:
    scores=v.drop(columns=[pid] if pid!='pilot' else ['AT10','AT4','AT5']).sum(axis=1)
    sub.update(scores.nlargest(256).index)
for name in files:
    pid=name.split('-')[0]
    g,x,a,keep,y,den,st,fr=read(Path(sys.argv[3])/name)
    idx=pd.Index(g).get_indexer(sorted(sub))
    z=x[:,idx].toarray()
    np.savez('spot'+pid+'.npz',g=np.array(sorted(sub)),z=z[keep],msg=(a@z)[keep],y=y[keep],depth=np.log1p(den[keep]),st=st.astype(str),fr=fr[keep],nfr=(a@fr)[keep])
print('done')
