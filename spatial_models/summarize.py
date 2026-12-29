"""Condense saved, out-of-sample results. Run in the package directory."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

def summarize():
    out=Path('summary')
    out.mkdir(exist_ok=True)
    rows=[]
    def add(tag,r,mae):
        assert len(r)==11 and r.notna().all().all()
        delta=r.neighbors-r.focal
        rows.append(dict(experiment=tag,focal=r.focal.mean(),neighbors=r.neighbors.mean(),
            shuffled=r.shuffled.mean(),change=delta.mean(),median_change=delta.median(),
            better_than_focal=(delta>0).sum(),better_than_shuffle=(r.neighbors>r.shuffled).sum(),
            MAE_focal=mae.focal.mean(),MAE_graph=mae.neighbors.mean(),
            lower_MAE=(mae.neighbors<mae.focal).sum()))
        return delta
    ridge=pd.read_csv('spatial/results/nested.csv').query("target=='signature'")
    def rd(key):
        t=ridge.pivot(index='outer',columns='model',values=key)
        return t.rename(columns={'adjusted_both':'neighbors','adjusted_shuffled':'shuffled',
                    'focal':'unadjusted_focal','adjusted_focal':'focal'})
    add('ridge256',rd('R2'),rd('MAE'))
    for tag in ['full','shared','none','seed43','seed44']:
        folder=Path('graph')/tag
        data=pd.read_csv(folder/'metrics.csv')
        assert len(data)==33 and data.spots.sum()==3*27173
        r=data.pivot(index='donor',columns='mode',values='R2')
        mae=data.pivot(index='donor',columns='mode',values='MAE')
        change=add(tag,r,mae)
        if tag=='full':
            pred=pd.read_csv(folder/'predictions.csv')
            r['change']=change
            r['spots']=data.groupby('donor').spots.first()
            r['mae_change']=mae.neighbors-mae.focal
            r['ridge_change']=rd('R2').neighbors-rd('R2').focal
            f=pd.read_csv(folder/'frozen_shuffles.csv')
            assert f.groupby('donor').size().eq(100).all()
            r['frozen_shuffle_mean']=f.groupby('donor').R2.mean()
            for mode in ['focal','neighbors']:
                r[mode+'_spearman']=pd.Series({p:spearmanr(g.observed,g[mode]).statistic
                                              for p,g in pred.groupby('donor')})
            r.to_csv(out/'patients.csv')
            print(r.round(5).to_string())
            print('Average gain dropping two largest gains',change.nsmallest(9).mean())
    models=pd.DataFrame(rows)
    models.to_csv(out/'models.csv',index=False)
    print(models.to_string(index=False))
    d=Path('nuclei/results')
    z=pd.read_csv(d/'sensitivity.csv').query("donor!='pilot'")
    assert len(z)==24 and z.max_iter.max()<500
    metrics=[]
    for gene in ['IMPDH1','IMPDH2','GMPS']:
        t=z.pivot(index='donor',columns='type',values=gene)
        delta=t['all']-t.mal
        metrics.append(dict(gene=gene,median_all=t['all'].median(),median_malignant=t.mal.median(),
                            median_paired_gain=delta.median(),improved=(delta>0).sum()))
    print(pd.DataFrame(metrics))
    pd.DataFrame(metrics).to_csv(out/'rank_stability.csv',index=False)
    ac=pd.read_csv(d/'AC_sensitivity.csv').query("donor!='pilot' and AC_rank<=5")
    print(ac.groupby(['type','gene']).size().sort_values(ascending=False).head(15))
    ac.groupby(['type','gene']).size().rename('folds_top_five').sort_values(ascending=False).to_csv(out/'AC_stability.csv')
    for label in ['broad','fine']:
        z=pd.read_csv(d/('by_state_'+label+'.csv'))
        top=z[z.rank_positive<=5].sort_values(['state','rank_positive']).groupby('state').gene.agg(', '.join)
        a=z.groupby('state').validation_n.first().to_frame()
        a['top_genes']=top.fillna('no validation examples')
        a.to_csv(out/('top_'+label+'.csv'))
    print('Completed.')
if __name__=='__main__':
    summarize()
