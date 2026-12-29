"""Run a fresh analysis in a new local folder. No network writes."""
import argparse, sys, subprocess, os, hashlib, json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
manifest=json.loads((ROOT/'source_manifest.json').read_text())
def run(folder,*args):
    print('Running',args[0],flush=True)
    subprocess.run([sys.executable,'-u',*map(str,args)],cwd=folder,check=True)

def verify(repo):
    for row in manifest['files']:
        f=repo/row['path']
        data=f.read_bytes()
        sha=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\x00'+data).hexdigest()
        if sha!=row['sha']:
            raise ValueError('GitHub source differs from pinned file: '+str(f))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--snrna',type=Path,required=True)
    ap.add_argument('--visium',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--repo',type=Path,help='Existing checkout or folder of exact original scripts')
    args=ap.parse_args()
    sn=args.snrna.resolve(); vis=args.visium.resolve(); dest=args.output.resolve()
    if not sn.is_file() or not vis.is_dir():
        ap.error('Check the H5AD path and Visium directory.')
    for key in ['MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']:
        os.environ[key]='2'
    dest.mkdir(exist_ok=False,parents=True)
    if args.repo:
        repo=args.repo.resolve()
    else:
        repo=dest/'upstream'
        subprocess.run(['git','-c','core.autocrlf=false','clone','--no-checkout',
                        'https://github.com/'+manifest['repository']+'.git',str(repo)],check=True)
        subprocess.run(['git','-c','core.autocrlf=false','checkout','--detach',manifest['commit']],cwd=repo,check=True)
    verify(repo)
    # prepare_graph imports the exact GitHub helpers from this checkout.
    os.environ['PYTHONPATH']=str(repo)
    run(dest,repo/'smoke_test.py')
    run(dest,repo/'classification.py',sn,'--inspect')
    run(dest,repo/'classification.py',sn,'--label','annotation_coarse','annotation_granular',
        '--patient','donor_id','--gene-column','SYMBOL','--expression','raw',
        '--per-patient','1500','--features','1000','--out','pilot/classification')
    run(dest,repo/'expression_summary.py',sn,'--out','pilot/classification')
    for script,out in [('spatial_pilot.py','spatial.json'),('spatial_state_associations.py','spatial_state_associations.csv')]:
        run(dest,repo/script,vis,'--section-list',repo/'spatial_sections.txt','--out','pilot/'+out)
    for flag,path,folder in [('--snrna',sn,'nuclei'),('--visium',vis,'spatial')]:
        run(dest,repo/'analysis/run.py','--repo',repo,flag,path,'--output',folder)
    run(dest,ROOT/'prepare_graph.py',vis,'spatial','graph_data',repo)
    for tag,seed,setting in [('full',42,'full'),('none',42,'none'),('shared',42,'shared'),
                             ('seed43',43,'full'),('seed44',44,'full')]:
        run(dest,ROOT/'graph_model.py','graph_data','graph/'+tag,seed,setting)
    run(dest,ROOT/'check_graph.py','graph/full')
    run(dest,ROOT/'summarize.py')
    print('Finished',dest)

if __name__=='__main__':
    main()
