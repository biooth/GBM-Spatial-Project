import argparse
from pathlib import Path
import h5py
import pandas as pd
from h5ad_io import values


def main():
    p=argparse.ArgumentParser(description="Join sampled expression summaries to atlas cell-status metadata.")
    p.add_argument("data",type=Path)
    p.add_argument("--out",type=Path,default=Path("results/classification"))
    p.add_argument("--min-patients",type=int,default=3)
    p.add_argument("--min-nuclei",type=int,default=30)
    args=p.parse_args()
    with h5py.File(args.data,"r") as f:
        status=values(f["obs/cell_status"])
        for k in ["annotation_coarse","annotation_granular"]:
            lab=values(f["obs"][k])
            ct=pd.crosstab(lab,status)
            print(k,"class mapping",ct.shape,flush=True)
            ct["atlas_cell_status"]=ct[["Malignant","TME"]].idxmax(axis=1)
            ct["atlas_status_fraction"]=ct[["Malignant","TME"]].max(axis=1)/ct[["Malignant","TME"]].sum(axis=1)
            ct.loc[ct.atlas_status_fraction<.95,"atlas_cell_status"]="Mixed"
            ct.index.name="label"
            path=args.out/k/"expression_by_label.csv"
            df=pd.read_csv(path).merge(ct[["atlas_cell_status","atlas_status_fraction"]].reset_index(),on="label",how="left")
            df.to_csv(args.out/k/"expression_by_label_with_status.csv",index=False)
            elig=df[(df.n_patients>=args.min_patients)&(df.n_nuclei>=args.min_nuclei)]
            print("eligible",len(elig),"of",len(df),"status counts",elig.atlas_cell_status.value_counts().to_dict(),flush=True)
            for gene in ["IMPDH1","IMPDH2","GMPS"]:
                for group in ["Malignant","TME"]:
                    z=elig[elig.atlas_cell_status==group].nlargest(5,f"{gene}_patient_balanced_mean")
                    print(k,gene,group,"top",flush=True)
                    print(z[["label","n_nuclei","n_patients",f"{gene}_patient_balanced_mean",f"{gene}_fraction_detected"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
