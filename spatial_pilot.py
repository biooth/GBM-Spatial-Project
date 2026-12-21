"""Patient-held-out, context-only Visium pilot using fixed mean message passing.

Raw gene expression is isolated from deconvolution and histopathology features.
Each spot's target is the mean log-normalized expression of three pathway genes.
The model receives only neighboring spots' non-target expression.
"""
import argparse
import json
from pathlib import Path
import re

import h5py
import numpy as np
import scipy.sparse as sp
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from h5ad_io import values, index, csr_rows, normalize_counts, variance

TARGETS = ["IMPDH1", "IMPDH2", "GMPS"]
SEED = 42


def adjacency(row, col):
    """Six neighbors on Visium's staggered hexagonal array grid; no self loops."""
    loc = {(int(r), int(c)): i for i, (r,c) in enumerate(zip(row,col))}
    src, dst = [], []
    for i,(r,c) in enumerate(zip(row,col)):
        for dr,dc in [(0,-2),(0,2),(-1,-1),(-1,1),(1,-1),(1,1)]:
            j = loc.get((int(r)+dr,int(c)+dc))
            if j is not None:
                src.append(i); dst.append(j)
    a = sp.csr_matrix((np.ones(len(src), dtype=np.float32),(src,dst)),shape=(len(row),len(row)))
    deg = np.asarray(a.sum(axis=1)).ravel()
    return sp.diags(1 / np.maximum(deg, 1)) @ a, deg


def load_section(path):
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
        y = normalize_counts(mat[:,targets],denom).toarray().mean(axis=1)
        x = normalize_counts(x,denom)
        rr = values(f["obs/array_row"])[tissue]
        cc = values(f["obs/array_col"])[tissue]
        xy = f["obsm/spatial"][tissue,:]
        a,deg = adjacency(rr,cc)
        keep = (deg > 0) & (denom > 0)
        # Messages are aggregated only inside a section; no patient-to-patient edges.
        return genes[feature_mask], x, a, keep, y, xy, int(np.sum(deg))


def metrics(y, p):
    return {"MAE":float(mean_absolute_error(y,p)),
            "RMSE":float(np.sqrt(mean_squared_error(y,p))),
            "R2":float(r2_score(y,p)),
            "Pearson_r":float(np.corrcoef(y,p)[0,1]) if np.ptp(p)>0 and np.ptp(y)>0 else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory",type=Path)
    ap.add_argument("--out",type=Path,default=Path("results/spatial.json"))
    ap.add_argument("--sections-per-patient",type=int,default=1)
    ap.add_argument("--features",type=int,default=256)
    ap.add_argument("--section-list",type=Path,help="Text file, one section filename per line; fixes exact pilot subset")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    by_patient = {}
    allow = set(args.section_list.read_text(encoding="utf-8-sig").splitlines()) if args.section_list else None
    for p in sorted(args.directory.rglob("*.h5ad")):
        if allow is not None and p.name not in allow: continue
        match = re.match(r"(AT\d+)-",p.name)
        if match:
            by_patient.setdefault(match.group(1),[]).append(p)
    patients = np.array(sorted(by_patient))
    if len(patients)<5:
        raise ValueError("Need at least 5 patients for this proof of concept")
    rng.shuffle(patients)
    nt = max(2, round(len(patients)*.25))
    test_patients = set(patients[:nt])
    train_patients = set(patients[nt:])
    selected = [(pid,p) for pid,ps in sorted(by_patient.items())
                for p in ps[:args.sections_per_patient]]
    print("Train",sorted(train_patients),"Test",sorted(test_patients),flush=True)
    # Determine common gene symbols and select variable genes on training only.
    var_sum, common = {}, None
    sections = []
    for pid,p in selected:
        gene,x,a,keep,y,xy,edges = load_section(p)
        common = set(gene) if common is None else common.intersection(gene)
        if pid in train_patients:
            for g,v in zip(gene,variance(x)):
                var_sum[g] = var_sum.get(g,0.0)+float(v)
        sections.append((pid,p, int(keep.sum()),edges))
        print("Inspected",p.name,len(y),"spots",edges,"directed edges",flush=True)
    chosen = sorted(common,key=lambda g:(-var_sum.get(g,0),g))[:args.features]
    assert not set(chosen).intersection(TARGETS)
    arrays = {"train":[], "test":[]}
    for pid,p,_,_ in sections:
        genes,x,a,keep,y,xy,edges=load_section(p)
        lookup={g:i for i,g in enumerate(genes)}
        z=x[:,[lookup[g] for g in chosen]].toarray()
        msg=(a@z)[keep]
        # Control destroys associations between spot and context but preserves
        # section-level expression distributions.
        shuffled=(a@z[rng.permutation(len(z))])[keep]
        own=z[keep]  # comparator, NOT used for context-only model
        arrays["test" if pid in test_patients else "train"].append((msg,shuffled,own,y[keep],np.repeat(pid,keep.sum())))
        print("Prepared",p.name,flush=True)
    def stack(split):
        return [np.concatenate([row[i] for row in arrays[split]]) for i in range(5)]
    tr,shtr,owntr,ytr,gtr=stack("train")
    te,shte,ownte,yte,gte=stack("test")
    output={"train_patients":sorted(train_patients),"test_patients":sorted(test_patients),
            "n_train":len(ytr),"n_test":len(yte),"n_features":len(chosen),
            "target_genes":TARGETS,"sections":[{"patient":p,"section":f.name,"spots_with_neighbors":n,"directed_edges":e} for p,f,n,e in sections],
            "metrics":{},"per_test_patient":{}}
    experiments = [
        ("mean_baseline",DummyRegressor(),tr,te),
        ("neighbor_ridge",Ridge(alpha=10),tr,te),
        ("self_only_ridge",Ridge(alpha=10),owntr,ownte),
        ("shuffled_neighbor_ridge",Ridge(alpha=10),shtr,shte),
        ("neighbor_message_passing_mlp",MLPRegressor(hidden_layer_sizes=(32,),max_iter=35,
            batch_size=256,random_state=SEED,early_stopping=False),tr,te)]
    for name,model,xtr,xte in experiments:
        scaler=StandardScaler().fit(xtr)
        model.fit(scaler.transform(xtr),ytr)
        pred=model.predict(scaler.transform(xte))
        output["metrics"][name]=metrics(yte,pred)
        output["per_test_patient"][name]={p:metrics(yte[gte==p],pred[gte==p]) for p in sorted(test_patients)}
        print(name,output["metrics"][name],flush=True)
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(output,indent=2),encoding="utf-8")
    print("Wrote",args.out,flush=True)

if __name__ == "__main__":
    main()



