"""Tiny synthetic H5AD fixture for code execution only; not scientific evidence."""
import tempfile
from pathlib import Path
import subprocess
import sys
import h5py
import numpy as np
import scipy.sparse as sp

root=Path(__file__).resolve().parent
rng=np.random.default_rng(42)
with tempfile.TemporaryDirectory() as t:
    d=Path(t); data=d/"toy.h5ad"; n=720; p=60
    genes=["IMPDH1","IMPDH2","GMPS"]+[f"gene{i}" for i in range(p-3)]
    patients=np.repeat([f"T{i}" for i in range(6)],120)
    labels=np.tile(np.repeat(["A","B","C"],40),6)
    x=rng.poisson(.6,(n,p)).astype(np.float32)
    for i,lab in enumerate(["A","B","C"]): x[labels==lab,i*10:(i+1)*10]+=rng.poisson(3,((labels==lab).sum(),10))
    x=sp.csr_matrix(x)
    dt=h5py.string_dtype("utf-8")
    with h5py.File(data,"w") as f:
        g=f.create_group("X"); g.attrs["encoding-type"]="csr_matrix"; g.attrs["shape"]=x.shape
        for k,v in [("data",x.data),("indices",x.indices),("indptr",x.indptr)]:g.create_dataset(k,data=v)
        o=f.create_group("obs"); o.create_dataset("patient",data=patients.astype(object),dtype=dt); o.create_dataset("label",data=labels.astype(object),dtype=dt)
        v=f.create_group("var"); v.attrs["_index"]="_index"; v.create_dataset("_index",data=np.array(genes,dtype=object),dtype=dt)
    subprocess.run([sys.executable,str(root/"classification.py"),str(data),"--patient","patient","--label","label","--expression","raw","--per-patient","100","--features","40","--out",str(d/"results")],check=True)
    assert (d/"results"/"gene_importance.csv").exists()
    print("Smoke test passed (synthetic fixture, no atlas results).")
