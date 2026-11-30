"""Submit homogeneous scans or external-field cases on Slurm, or run locally."""

import argparse
from pathlib import Path
import json
import shlex
import shutil
import subprocess
import sys

from bulk.postprocess import analyze, export, save_json


ROOT = Path(__file__).resolve().parent
BULK = ROOT/'bulk/run_bulk.py'
FIELDS = ROOT/'fields/field_workflow.py'
FIELD_STATES = ROOT/'fields/states.json'
MODELS = {'CH4': (4, 285.846, 3.72, 37.2), 'C2H4': (2, 423.51, 3.96, 39.6)}


def state(species, index):
    model, temperature, sigma, box = MODELS[species]
    run_id = 8*index+model
    return dict(state_id=f'B{run_id:05d}', species=species, mu_index=index,
                beta_mu_star=-4.+4.5*index/299., sigma_ref_A=sigma, box_A=box,
                temperature_K=temperature, seed=202610140000+run_id)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def run_case(plan, index):
    root = Path(plan['output'])
    common = ['--raspa-dir',plan['raspa_dir']] if plan['raspa_dir'] else []
    if plan['ensemble'] == 'bulk':
        data = state(plan['species'],plan['selection'][index])
        target = root/'cases'/data['state_id']
        call = [sys.executable,str(BULK),'--species',data['species'],
                '--engine',plan['engine'],'--output',str(target),
                '--temperature-k',str(data['temperature_K']),'--box-a',str(data['box_A']),
                '--beta-mu-star',str(data['beta_mu_star']),'--seed',str(data['seed']),
                '--warmup-trials',str(plan['warmup']),'--production-trials',str(plan['trials']),
                '--sample-every',str(plan['stride']),*common]
        subprocess.run(call,check=True)
        if not (target/'bulk_complete.json').is_file():
            raise RuntimeError(f'{target}: missing successful-run marker')
        result = analyze(target/'com-frames.f64',data,sample_every=plan['stride'],
                         expected_trials=plan['trials'])
        save_json(target/'labels.json',result)
        print(data['state_id'],'frames',result['frames'],'qualified',result['qualified'])
    else:
        key = plan['selection'][index]
        subprocess.run([sys.executable,str(FIELDS),'run',key,plan['engine'],str(root/'cases'/key),
                        '--warmup',str(plan['warmup']),'--trials',str(plan['trials']),
                        '--stride',str(plan['stride']),*common],check=True)


def collect(plan):
    root = Path(plan['output'])
    states = [state(plan['species'],j) for j in plan['selection']]
    results = [read_json(root/'cases'/s['state_id']/'labels.json') for s in states]
    if [r['state_id'] for r in results] != [s['state_id'] for s in states]:
        raise ValueError('Bulk labels do not match the requested state order')
    export(results,root/(plan['species']+'.npz'))
    save_json(root/'label_summary.json',dict(states=len(results),
              qualified=sum(x['qualified'] for x in results),
              unqualified={x['state_id']:x['reasons'] for x in results if not x['qualified']}))


def wrap(command, array=False):
    line = shlex.join([str(v) for v in command])
    if array:
        line += ' "$SLURM_ARRAY_TASK_ID"'
    return 'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\nexec '+line


def submit(plan, args):
    root = Path(plan['output'])
    runner = [sys.executable, str(Path(__file__).resolve())]
    plan_path = root/'plan.json'
    optional = []
    for attribute in ('partition','account'):
        value = getattr(args,attribute)
        if value:
            optional.append(f'--{attribute}={value}')
    scripts = [
        ['sbatch','--parsable',*optional,'--cpus-per-task=1',f'--mem={args.mem}',
         f'--time={args.time}',f'--job-name=gcmc-{args.mode}',f'--array=0-{len(plan["selection"])-1}%{args.concurrent}',
         f'--output={root}/logs/%A_%a.log','--wrap',wrap([*runner,'one',plan_path],array=True)],
    ]
    if args.mode == 'bulk':
        scripts.append(['sbatch','--parsable',*optional,'--cpus-per-task=1','--mem=1G','--time=00:10:00',
                        '--dependency=afterok:ARRAY_JOB_ID','--job-name=gcmc-labels',
                        f'--output={root}/logs/labels_%j.log','--wrap',wrap([*runner,'collect',plan_path])])
    if args.dry_run:
        print(json.dumps(dict(plan=plan,commands=[shlex.join(x) for x in scripts]), indent=2))
        return
    root.mkdir(parents=True,exist_ok=False)
    (root/'cases').mkdir()
    (root/'logs').mkdir()
    save_json(plan_path,plan)
    if args.local:
        for index in range(len(plan['selection'])):
            run_case(plan,index)
        if args.mode == 'bulk':
            collect(plan)
        return
    job = subprocess.check_output(scripts[0],text=True).strip().split(';')[0]
    if not job.isdecimal():
        raise RuntimeError(f'Unexpected sbatch job ID {job!r}; plan saved in {root}')
    print('Simulation array:',job,flush=True)
    if len(scripts)>1:
        tail = [x.replace('ARRAY_JOB_ID',job) for x in scripts[1]]
        job = subprocess.check_output(tail,text=True).strip()
        print('Dependent label export:',job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    branches = parser.add_subparsers(dest='mode',required=True)
    for mode in ('bulk','fields'):
        p = branches.add_parser(mode)
        p.add_argument('--engine',required=True,help='patched RASPA2 binary from the matching build')
        p.add_argument('--raspa-dir',type=Path,help='RASPA share directory prefix or RASPA_DIR environment')
        p.add_argument('--output',required=True,type=Path)
        p.add_argument('--trials',type=int,default=200_000_000)
        p.add_argument('--warmup',type=int,default=100_000_000)
        p.add_argument('--stride',type=int,default=100_000)
        p.add_argument('--partition')
        p.add_argument('--account')
        p.add_argument('--mem',default='2G')
        p.add_argument('--time',default='48:00:00')
        p.add_argument('--concurrent',type=int,default=12)
        choice=p.add_mutually_exclusive_group()
        choice.add_argument('--local',action='store_true')
        choice.add_argument('--dry-run',action='store_true')
        if mode == 'bulk':
            p.add_argument('--species',choices=MODELS,default='CH4')
            p.add_argument('--start',type=int,default=0,help='first mu index, inclusive')
            p.add_argument('--stop',type=int,default=300,help='last mu index, exclusive')
        else:
            p.add_argument('--case',action='append',help='select a case ID; defaults to all 12')
    p=branches.add_parser('one')
    p.add_argument('plan',type=Path)
    p.add_argument('index',type=int)
    p=branches.add_parser('collect')
    p.add_argument('plan',type=Path)
    a=parser.parse_args()
    if a.mode=='one':
        plan = read_json(a.plan)
        if not 0 <= a.index < len(plan['selection']):
            parser.error('task index is not in the plan')
        run_case(plan,a.index)
        return
    if a.mode=='collect':
        collect(read_json(a.plan))
        return
    if a.warmup<0 or min(a.trials,a.stride,a.concurrent)<=0 or a.trials%a.stride:
        parser.error('trials must be a positive multiple of stride, and warmup cannot be negative')
    if a.mode=='bulk':
        if not 0<=a.start<a.stop<=300:
            parser.error('expected 0 <= start < stop <= 300')
        selection = list(range(a.start,a.stop))
    else:
        ids = [x['state_id'] for x in read_json(FIELD_STATES)['states']]
        selection = a.case or ids
        if len(set(selection))!=len(selection) or not set(selection)<=set(ids):
            parser.error('choose distinct CH4 field IDs from fields/states.json')
    executable=shutil.which(a.engine)
    if not executable and not a.dry_run:
        parser.error('the supplied --engine is not executable')
    if a.output.exists():
        parser.error('select a new --output directory')
    if not a.local and not a.dry_run and shutil.which('sbatch') is None:
        parser.error('Slurm sbatch is unavailable. Choose --local on a workstation.')
    spec=dict(ensemble=a.mode,species=getattr(a,'species','CH4'),selection=selection,
              engine=str(Path(executable or a.engine).resolve()),output=str(a.output.resolve()),
              raspa_dir=str(a.raspa_dir.resolve()) if a.raspa_dir else None,
              warmup=a.warmup,trials=a.trials,stride=a.stride)
    submit(spec,a)


if __name__ == '__main__':
    main()
