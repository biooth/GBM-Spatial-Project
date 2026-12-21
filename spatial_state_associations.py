"""Exploratory Visium associations; these are NOT nucleus-level expression.

For each section, correlate target transcript abundance with estimated cell-state
composition. Report median patient/section Spearman r, not individual-cell
expression nor significance tests. Deconvolution uses expression-derived
references, so associations are descriptive and potentially circular.
"""
import argparse
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from h5ad_io import index, values, csr_rows, normalize_counts

TARGETS=["IMPDH1","IMPDH2","GMPS"]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    parser.add_argument("--section-list",required=True,type=Path)
    parser.add_argument("--out",type=Path,default=Path("results/spatial_state_associations.csv"))
    args=parser.parse_args()
    allowed=set(args.section_list.read_text(encoding="utf-8-sig").splitlines())
    results=[]
    for path in sorted(args.directory.rglob("*.h5ad")):
        if path.name not in allowed: continue
        with h5py.File(path,"r") as f:
            names=index(f["var"])
            typ=values(f["var/feature_types"])
            tissue=np.flatnonzero(values(f["obs/in_tissue"])==1)
            target_idx=[np.flatnonzero((names==g)&(typ=="Gene Expression")) for g in TARGETS]
            if any(len(i)!=1 for i in target_idx): raise ValueError(path)
            target_idx=[int(i[0]) for i in target_idx]
            features=np.flatnonzero((typ=="Gene Expression")&~np.isin(names,TARGETS))
            states=np.flatnonzero(typ=="Cell state abundances")
            mat=csr_rows(f["X"],tissue)
            non_target_counts=np.asarray(mat[:,features].sum(axis=1)).ravel()
            expr=normalize_counts(mat[:,target_idx],non_target_counts).toarray()
            abund=mat[:,states].toarray()
            total=abund.sum(axis=1)
            keep=(total>0)&(non_target_counts>0)
            fractions=abund[keep]/total[keep,None]
            for j,state in enumerate(names[states]):
                if np.ptp(fractions[:,j])==0: continue
                for i,gene in enumerate(TARGETS):
                    if np.ptp(expr[keep,i])==0: continue
                    r=spearmanr(fractions[:,j],expr[keep,i]).statistic
                    if np.isfinite(r):
                        results.append({"section":path.name,"patient":path.name.split("-")[0],
                                        "state":state,"gene":gene,"rho":float(r),"spots":int(keep.sum())})
        print("Processed",path.name,"states",len(states),flush=True)
    df=pd.DataFrame(results)
    agg=(df.groupby(["gene","state"]).agg(median_rho=("rho","median"),
         mean_rho=("rho","mean"),n_patients=("patient","nunique")).reset_index()
         .sort_values(["gene","median_rho"],ascending=[True,False]))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    agg.to_csv(args.out,index=False)
    df.to_csv(args.out.with_name("spatial_state_associations_by_section.csv"),index=False)
    print(agg[agg.n_patients>=3].groupby("gene").head(5).to_string(index=False),flush=True)

if __name__=="__main__": main()
