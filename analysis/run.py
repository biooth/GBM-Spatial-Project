"""Run against biooth/GBM-Spatial-Project (9882663) without changing its files."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--snrna', type=Path)
    parser.add_argument('--visium', type=Path)
    parser.add_argument('--output', type=Path, default=Path('rerun'))
    parser.add_argument('--skip-sensitivity', action='store_true',
                        help='Skip the additional broad logistic regression fits')
    args = parser.parse_args()
    if not args.snrna and not args.visium:
        parser.error('Supply --snrna or --visium or both.')
    if not (args.repo / 'classification.py').is_file():
        parser.error('--repo must point to the folder with classification.py')
    scripts = Path(__file__).resolve().parent / 'scripts'
    stages = []
    if args.snrna:
        if not args.snrna.is_file():
            parser.error('--snrna must be the H5AD file')
        stages.extend(['extract', 'nuclear', 'states', 'paired'])
        if not args.skip_sensitivity:
            stages.append('robust')
    if args.visium:
        for name in (args.repo / 'spatial_sections.txt').read_text(encoding='utf-8-sig').splitlines():
            if name.strip() and not (args.visium / name.strip()).is_file():
                parser.error('Missing section in --visium: ' + name)
        stages.extend(['sections', 'spatial', 'ridge', 'innerdata', 'nested'])
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    (dest/'results').mkdir()
    env = os.environ.copy()
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        env[key] = '2'
    for stage in stages:
        print('Running', stage, flush=True)
        subprocess.run([sys.executable, '-u', str(scripts/(stage+'.py')), str(args.repo.resolve()),
                        str(args.snrna.resolve()) if args.snrna else '',
                        str(args.visium.resolve()) if args.visium else ''],
                       cwd=dest, env=env, check=True)
    print('Results saved to', dest / 'results')
if __name__ == '__main__':
    main()

