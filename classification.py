"""Inspect metadata and train a reproducible cell-type/state logistic baseline."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, classification_report
from sklearn.preprocessing import StandardScaler
from h5ad_io import values, index, csr_rows, normalize_counts, variance

SEED=42
GUANINE=["IMPDH1","IMPDH2","GMPS"]


def metadata(f):
    print("X:",dict(f["X"].attrs),flush=True)
    for k,obj in f["obs"].items():
        if k==f["obs"].attrs.get("_index","_index"):
            continue
        try:
            if isinstance(obj,h5py.Group) and "categories" in obj:
                v=values(obj["categories"])
                print(k,len(v),"categories",v[:12],flush=True)
            elif getattr(obj,"shape",None) and len(obj.shape)==1:
                v=values(obj)
                print(k, "examples",v[:5],flush=True)
        except Exception as exc:
            print(k,exc,flush=True)
    print("var columns:",list(f["var"]), "first genes:",index(f["var"])[:10],flush=True)
    print("layers:",list(f.get("layers",{})), "raw:",list(f.get("raw",{})),flush=True)
    x=f["X"]
    ds=x["data"] if isinstance(x,h5py.Group) else x
    print("X first values:",ds[:20],"dtype:",ds.dtype,flush=True)


def choose_rows(patients,labels,n_per_patient,rng):
    """Sample short random runs to make HDF5 access efficient, not all 1M rows."""
    rows=[]
    for patient in sorted(set(patients)):
        eligible=np.flatnonzero((patients==patient) & pd.notna(labels))
        if len(eligible)<=n_per_patient:
            rows.extend(eligible)
            continue
        chunks=[eligible[i:i+32] for i in range(0,len(eligible),32)]
        order=rng.permutation(len(chunks))
        chosen=np.concatenate([chunks[i] for i in order[:int(np.ceil(n_per_patient/32))]])[:n_per_patient]
        rows.extend(chosen)
    return np.sort(np.asarray(rows,dtype=np.int64))


def logit_shap(model,x_validation,x_train):
    """Interventional SHAP for linear decision scores (one score per class).

    phi_ijc = beta_cj * (x_ij - mean_train_j), the exact independent-feature
    background attribution for a linear score, NOT probability-space SHAP.
    Average |phi| over validation nuclei and output scores.
    """
    train_mean=np.asarray(x_train.mean(axis=0)).ravel()
    # Limit peak memory: mean absolute deviation in chunks.
    absdev=np.zeros(x_train.shape[1],dtype=np.float64)
    for start in range(0,x_validation.shape[0],512):
        z=x_validation[start:start+512].toarray()
        absdev+=np.abs(z-train_mean).sum(axis=0)
    absdev/=x_validation.shape[0]
    return absdev*np.mean(np.abs(model.coef_),axis=0)


def make_model():
    # SGD with log loss fits a regularized linear logistic classifier (OVR).
    return SGDClassifier(loss="log_loss",alpha=1e-4,penalty="l2",max_iter=100,
                         tol=1e-3,random_state=SEED,n_jobs=2,average=True)


def fit_evaluate(name,x_train,x_test,y_train,y_test,model):
    model.fit(x_train,y_train)
    pred=model.predict(x_test)
    m={"accuracy":float(accuracy_score(y_test,pred)),
       "balanced_accuracy":float(balanced_accuracy_score(y_test,pred)),
       "macro_f1":float(f1_score(y_test,pred,average="macro",zero_division=0)),
       "weighted_f1":float(f1_score(y_test,pred,average="weighted",zero_division=0))}
    print(name,m,flush=True)
    return m,model,pred


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("data",type=Path)
    ap.add_argument("--label",nargs="+",help="One or more verified annotation columns")
    ap.add_argument("--patient")
    ap.add_argument("--matrix",default="X",help="X, raw/X, or layers/<layer>; confirm with --inspect")
    ap.add_argument("--gene-column",help="var column with gene symbols; default var index")
    ap.add_argument("--inspect",action="store_true")
    ap.add_argument("--expression",choices=["raw","log"],default="log",help="Whether X is raw counts or already log-normalized")
    ap.add_argument("--per-patient",type=int,default=1500)
    ap.add_argument("--features",type=int,default=1000)
    ap.add_argument("--out",type=Path,default=Path("results/classification"))
    args=ap.parse_args()
    rng=np.random.default_rng(SEED)
    with h5py.File(args.data,"r") as f:
        if args.inspect:
            metadata(f); return
        if not args.label or not args.patient:
            ap.error("Specify verified --label and --patient columns after --inspect")
        labs={k:values(f["obs"][k]) for k in args.label}
        pat=values(f["obs"][args.patient])
        valid=pd.notna(pat)
        for lab in labs.values(): valid &= pd.notna(lab)
        eligible=np.flatnonzero(valid)
        rows=eligible[choose_rows(pat[valid],np.ones(valid.sum()),args.per_patient,rng)]
        print("Sampled",len(rows),"of",len(pat),"nuclei",flush=True)
        labels_by_column={k:v[rows].astype(str) for k,v in labs.items()}; patients=pat[rows].astype(str)
        atlas_nuclei=len(pat)
        var=f["raw/var"] if args.matrix.startswith("raw/") else f["var"]
        genes=(values(var[args.gene_column]) if args.gene_column else index(var)).astype(str)
        uniq,counts=np.unique(genes,return_counts=True)
        dup=set(uniq[counts>1])
        if dup.intersection(GUANINE): raise ValueError("Ambiguous guanine gene symbols")
        keep=~np.isin(genes,list(dup))
        print("Reading selected X rows, this can take a few minutes",flush=True)
        x=csr_rows(f[args.matrix],rows)[:,keep]
        genes=genes[keep]
    if args.expression=="raw":
        x=normalize_counts(x)
    if not np.all(np.isfinite(x.data)):
        raise ValueError("Non-finite gene expression")
    print("Sparse matrix",x.shape,"nonzero",x.nnz,flush=True)
    all_pat=np.unique(patients)
    if len(all_pat)<5: raise ValueError("At least five patients required")
    rng.shuffle(all_pat)
    n_hold=max(1,round(len(all_pat)*.2))
    test_pat=all_pat[:n_hold]; val_pat=all_pat[n_hold:2*n_hold]; train_pat=all_pat[2*n_hold:]
    tr=np.isin(patients,train_pat); va=np.isin(patients,val_pat); te=np.isin(patients,test_pat)
    print("Train/validation/test patients",train_pat,val_pat,test_pat,flush=True)
    vars=variance(x[tr])
    top=np.argsort(-vars)[:args.features]
    guanine=np.flatnonzero(np.isin(genes,GUANINE))
    if len(guanine)!=3: raise ValueError(f"Expected 3 target genes, found {genes[guanine]}")
    chosen=np.unique(np.r_[top,guanine])
    xsel=x[:,chosen].tocsr(); names=genes[chosen]
    scaler=StandardScaler(with_mean=False).fit(xsel[tr])
    z=scaler.transform(xsel).tocsr()
    for label_column,labels in labels_by_column.items():
        out=args.out/label_column if len(args.label)>1 else args.out
        evaluate(args,out,label_column,labels,patients,atlas_nuclei,genes,guanine,x,z,names,chosen,tr,va,te,train_pat,val_pat,test_pat)


def evaluate(args,out,label_column,labels,patients,atlas_nuclei,genes,guanine,x,z,names,chosen,tr,va,te,train_pat,val_pat,test_pat):
    print("Annotation level",label_column,flush=True)
    train_labels=labels[tr]; test_labels=labels[te]
    # Expression summaries use the sampled, unsplit cohort (descriptive only).
    gexpr=x[:,guanine].toarray()
    frame=pd.DataFrame(gexpr,columns=genes[guanine]); frame["label"]=labels; frame["patient"]=patients
    summaries=[]
    for label,group in frame.groupby("label"):
        patient_means=group.groupby("patient")[list(genes[guanine])].mean()
        item={"label":label,"n_nuclei":len(group),"n_patients":len(patient_means)}
        for gene in genes[guanine]:
            item[f"{gene}_mean"]=float(group[gene].mean())
            item[f"{gene}_patient_balanced_mean"]=float(patient_means[gene].mean())
            item[f"{gene}_fraction_detected"]=float((group[gene]>0).mean())
        summaries.append(item)
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(summaries).to_csv(out/"expression_by_label.csv",index=False)
    metrics={"data_file":args.data.name,"label_column":label_column,"patient_column":args.patient,
             "expression_input":args.expression,"matrix":args.matrix,"gene_column":args.gene_column,"sampled_nuclei":len(labels),"atlas_nuclei":atlas_nuclei,
             "train_patients":list(train_pat),"validation_patients":list(val_pat),"test_patients":list(test_pat),
             "train_n":int(tr.sum()),"validation_n":int(va.sum()),"test_n":int(te.sum()),
             "train_labels":len(set(train_labels)),"test_labels":len(set(test_labels)),
             "unseen_test_labels":sorted(set(test_labels)-set(train_labels)),
             "unseen_test_n":int(np.sum(~np.isin(test_labels,train_labels))),
             "features_tested":len(chosen),"metrics":{}}
    def save():
        (out/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    m,_,_=fit_evaluate("majority",z[tr],z[te],train_labels,test_labels,DummyClassifier(strategy="most_frequent"))
    metrics["metrics"]["majority"]=m; save()
    m,model,pred=fit_evaluate("full_logistic",z[tr],z[te],train_labels,test_labels,make_model())
    metrics["metrics"]["full_logistic"]=m
    metrics["per_test_patient"]={p:{"accuracy":float(accuracy_score(labels[te & (patients==p)],pred[patients[te]==p])),
                "macro_f1":float(f1_score(labels[te & (patients==p)],pred[patients[te]==p],average="macro",zero_division=0))}
                for p in test_pat}
    pd.DataFrame(classification_report(test_labels,pred,output_dict=True,zero_division=0)).T.to_csv(out/"classification_report.csv")
    importance=logit_shap(model,z[va],z[tr])
    ranks=np.argsort(-importance)
    rank_df=pd.DataFrame({"gene":names[ranks],"mean_abs_logit_shap":importance[ranks],"rank":np.arange(1,len(ranks)+1)})
    rank_df.to_csv(out/"gene_importance.csv",index=False)
    metrics["guanine_SHAP_ranks"]=rank_df[rank_df.gene.isin(GUANINE)].to_dict("records")
    print("Guanine ranks",metrics["guanine_SHAP_ranks"],flush=True)
    save()
    selected=ranks[:min(100,len(ranks))]
    non_g=np.flatnonzero(~np.isin(names,GUANINE)); only_g=np.flatnonzero(np.isin(names,GUANINE))
    for name,idx in [("SHAP_top100",selected),("without_guanine",non_g),("guanine_only",only_g)]:
        m,_,_=fit_evaluate(name,z[tr][:,idx],z[te][:,idx],train_labels,test_labels,make_model())
        metrics["metrics"][name]=m; save()

if __name__=="__main__":
    main()

