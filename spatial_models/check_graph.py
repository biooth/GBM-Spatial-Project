"""Check derivatives, patient boundaries, saved weights, and neighborhood sensitivity."""
from pathlib import Path
import sys
from graph_model import *
from prepare_graph import adjacency

def tests():
    rng=np.random.default_rng(1)
    A,deg=adjacency(np.array([0,0,1,1]),np.array([0,2,1,3]))
    assert list(deg)==[2,3,3,2]
    for mode in ('neighbors','shuffled','focal'):
        B=graph([A,A],mode,13)
        assert B[:4,4:].nnz==B[4:,:4].nnz==0
        np.testing.assert_allclose(B.sum(1),1,atol=1e-6)
    # Compare the backpropagation implementation with numerical derivatives.
    params=[a.astype(float) for a in initialize(6,5)]
    x=rng.normal(size=(4,6));y=rng.normal(size=4)
    _,grad=loss_grad(x,A,y,params)
    for j,w in enumerate(params):
        direction=rng.normal(size=w.shape)
        eps=1e-5
        w+=eps*direction
        plus=loss_grad(x,A,y,params)[0]
        w-=2*eps*direction
        minus=loss_grad(x,A,y,params)[0]
        w+=eps*direction
        np.testing.assert_allclose((plus-minus)/(2*eps),np.sum(direction*grad[j]),rtol=1e-5,atol=1e-8)
    z=np.array([[0.,np.nan],[2.,np.nan],[200.,5.]])
    np.testing.assert_allclose(standardize(z,slice(0,2)),[[-1,0],[1,0],[5,0]])
    print('Passed: graph topology, disjoint donors, scaling, all parameter gradients.')

def replay(cache,out,repeats=100):
    present=pd.read_csv(cache/'state_availability.csv',index_col=0)
    df=pd.read_csv(out/'predictions.csv')
    assert len(df)==27173 and not df.duplicated(['donor','row','col']).any()
    assert set(df.donor)==set(present)
    records=[]
    for i,p in enumerate(present):
        h=np.load(out/(p+'_weights.npz'))
        r=np.load(cache/(p+'.npz'))
        A=sparse.load_npz(cache/(p+'_A.npz'))
        g=pd.Index(r['genes']).get_indexer(h['names'])
        s=present.index.get_indexer(h['states'])
        assert (g>=0).all() and (s>=0).all() and len(g)==1003
        assert not TARGETS.intersection(h['names'])
        raw=np.column_stack([r['X'][:,g],r['depth'],r['frac'][:,s]])
        scale=h['stds'].astype('f')
        X=(raw-h['means'].astype('f'))/np.where(scale>1e-8,scale,1)
        X[:,scale<=1e-8]=0
        X=np.nan_to_num(X,nan=0.).clip(-5,5).astype('f')
        par=[h['arr_'+str(j)] for j in range(6)]
        pred,(H,_,_)=forward(X,A,par)
        pred=pred*h['sd']+h['mu']
        d=df[df.donor==p]
        np.testing.assert_allclose(pred,d.neighbors,atol=2e-6)
        np.testing.assert_allclose(r['y'],d.observed,atol=2e-6)
        assert (d.row.to_numpy()==r['row']).all() and (d.col.to_numpy()==r['col']).all()
        # Freeze the model and scramble which spots occupy each graph position.
        # This diagnostic has a different meaning from retraining on shuffled edges.
        _,_,V,c,u,b=par
        rng=np.random.default_rng(13000+i)
        y=r['y']
        for rep in range(repeats):
            order=rng.permutation(len(y))
            msg=(A@H[order,WIDTH:])[np.argsort(order)]
            output=(np.tanh(np.hstack([H[:,:WIDTH],msg])@V+c)@u+b).ravel()
            records.append(dict(donor=p,repeat=rep,R2=r2_score(y,output*h['sd']+h['mu'])))
    pd.DataFrame(records).to_csv(out/'frozen_shuffles.csv',index=False)
    print('Passed: restored predictions for all 27,173 spots and ran',repeats,'shuffles per donor',out)

if __name__=='__main__':
    tests()
    for name in sys.argv[1:]:
        replay(Path('graph_data'),Path(name))
