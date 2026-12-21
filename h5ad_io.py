"""H5AD readers used by the GBM-Space pilot; avoid loading images/whole atlases."""
import h5py
import numpy as np
import scipy.sparse as sp


def values(obj):
    if isinstance(obj, h5py.Group):
        if "categories" not in obj:
            raise ValueError(f"Unsupported metadata encoding: {obj.name}")
        cat = values(obj["categories"])
        codes = obj["codes"][:]
        return np.array([cat[c] if c >= 0 else None for c in codes], dtype=object)
    out = obj[:]
    if out.dtype.kind in "OSU":
        return np.array([v.decode() if isinstance(v, bytes) else v for v in out], dtype=object)
    return out


def index(group):
    return values(group[group.attrs.get("_index", "_index")])


def csr_rows(obj, rows):
    """Materialize selected CSR rows, reading source contiguous chunks."""
    rows = np.asarray(rows, dtype=np.int64)
    if not np.all(rows[1:] > rows[:-1]):
        raise ValueError("rows must be unique and sorted")
    if isinstance(obj, h5py.Dataset):
        return sp.vstack([sp.csr_matrix(obj[rows[i:i+512], :],dtype=np.float32) for i in range(0,len(rows),512)],format="csr")
    if obj.attrs["encoding-type"] != "csr_matrix":
        raise ValueError(f"Expected CSR, got {obj.attrs['encoding-type']}")
    p = obj["indptr"][:]
    ncols = int(obj.attrs["shape"][1])
    blocks = []
    # Coalesce nearby requested rows, but cap source span to avoid huge
    # temporarily materialized intervals in a 1M-nucleus atlas.
    starts=[0]
    for i in range(1,len(rows)):
        if rows[i]-rows[i-1]>32 or rows[i]-rows[starts[-1]]>=2048:
            starts.append(i)
    starts.append(len(rows))
    report=0
    for left,right in zip(starts[:-1],starts[1:]):
        rr=rows[left:right]
        lo,hi=int(rr[0]),int(rr[-1])+1
        start,end=int(p[lo]),int(p[hi])
        mat=sp.csr_matrix((obj["data"][start:end].astype(np.float32),
                           obj["indices"][start:end].astype(np.int32),
                           p[lo:hi+1]-start),shape=(hi-lo,ncols))
        blocks.append(mat[rr-lo])
        if len(rows)>5000 and right//max(1,len(rows)//10)>report:
            report=right//max(1,len(rows)//10)
            print(f"Read {right:,}/{len(rows):,} selected rows",flush=True)
    return sp.vstack(blocks, format="csr")


def normalize_counts(x, denom=None):
    """10k library-size normalization + log1p; sparse matrix."""
    x = x.tocsr().astype(np.float32)
    if denom is None:
        denom = np.asarray(x.sum(axis=1)).ravel()
    x = x.multiply((1e4 / np.maximum(denom, 1))[:, None]).tocsr()
    x.data = np.log1p(x.data)
    return x


def variance(x):
    return np.asarray(x.power(2).mean(axis=0) - np.square(x.mean(axis=0))).ravel()

