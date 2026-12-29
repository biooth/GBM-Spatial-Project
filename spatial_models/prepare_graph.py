"""Build spot graphs from the same sections used in the GitHub rerun."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
sys.path.insert(0,str(Path(__file__).resolve().parent/'repo'))
from spatial_pilot import load_section, TARGETS, h5py, values, index, adjacency

def prepare(vis, previous, out, repo=None):
    # 'previous' contains the new var.csv and spot*.npz from analysis/run.py
    out.mkdir(exist_ok=False)
    repo=repo or (Path(__file__).resolve().parent/'repo')
    files=(repo/'spatial_sections.txt').read_text(encoding='utf-8-sig').strip().splitlines()
    v=pd.read_csv(previous/'var.csv',index_col=0,keep_default_na=False)
    assert v.index.is_unique and not set(TARGETS).intersection(v.index)
    # Cache a union for I/O only. Each model indexes just its training fold panel.
    panels=pd.DataFrame({p:v.drop(columns=p).sum(axis=1).nlargest(1003).index for p in v})
    panels.to_csv(out/'panels.csv',index=False)
    pool=sorted(set(panels.to_numpy().ravel()))
    states={p:np.load(previous/('spot'+p+'.npz'))['st'] for p in v}
    labels=sorted(set.union(*(set(x) for x in states.values())))
    present=pd.DataFrame({p:np.isin(labels,x).astype(int) for p,x in states.items()},index=labels)
    assert len(labels)==99 and present.all(axis=1).sum()==70
    present.to_csv(out/'state_availability.csv',index_label='state')
    assert [f.split('-')[0] for f in files]==list(v.columns)
    for filename in files:
        p=filename.split('-')[0]
        path=vis/filename
        prior=np.load(previous/('spot'+p+'.npz'))
        genes,X,_,keep,y,xy,_=load_section(path)
        np.testing.assert_allclose(y[keep],prior['y'].mean(1),atol=1e-6)
        with h5py.File(path) as f:
            tissue=np.flatnonzero(values(f['obs/in_tissue'])==1)[keep]
            row=values(f['obs/array_row'])[tissue]
            col=values(f['obs/array_col'])[tissue]
            barcodes=index(f['obs'])[tissue].astype(str)
        A,deg=adjacency(row,col)
        assert np.all(deg>0) and np.max(deg)<=6 and not A.diagonal().any()
        assert len(set(zip(row,col)))==len(row)
        np.testing.assert_allclose(A.sum(1),1,atol=1e-6)
        assert (A.sign()!=A.T.sign()).nnz==0
        ix=pd.Index(genes).get_indexer(pool)
        assert min(ix)>=0
        frac=pd.DataFrame(prior['fr'],columns=states[p]).reindex(columns=labels)
        np.testing.assert_allclose(frac.sum(1),1,atol=1e-5)
        sparse.save_npz(out/(p+'_A.npz'),A)
        np.savez(out/(p+'.npz'),X=X[:,ix][keep].toarray(),genes=pool,frac=frac.to_numpy(),
                 depth=prior['depth'],y=y[keep],row=row,col=col,barcode=barcodes)
        print(p,len(row),len(states[p]),A.nnz,flush=True)

if __name__=='__main__':
    prepare(*map(Path,sys.argv[1:]))
