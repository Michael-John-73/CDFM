"""Recompute the paper's analyses and compare them against independent archived summaries."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import core  # Sets the reproducible BLAS thread count before NumPy loads.
import numpy as np
import audit_boundaries, check_queue, earlier, effects, exploration, gru, planning, predict, refit, selection

def integrity():
    """Detect an incomplete transfer or a mismatched input. This is not a signature."""
    checked=set()
    for row in (ROOT/'SHA256SUMS').read_text(encoding='ascii').splitlines():
        want,name=row.split('  ',1)
        p=(ROOT/name).resolve()
        predict.require(p.is_relative_to(ROOT) and name not in checked,'Invalid manifest')
        with p.open('rb') as f:
            actual=hashlib.file_digest(f,'sha256').hexdigest()
        predict.require(actual==want,'Checksum mismatch: '+name)
        checked.add(name)
    required={p.relative_to(ROOT).as_posix() for folder in ['data','evidence']
              for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    required.update(p.name for p in ROOT.glob('*.py'))
    predict.require(required<=checked,'Unlisted inputs or source modules')
    return len(checked)

def verify_schema(paths):
    schema=json.loads((ROOT/'evidence/feature_schema.json').read_bytes())
    expect=[p for group in schema['ordered_panels'].values() for p in group]
    columns=schema['columns']
    predict.require(tuple(expect)==paths and tuple(schema['quantile_levels'])==predict.QUANTILES,'Schema mismatch')
    predict.require(columns['U'][:49]==columns['S'] and len(columns['S'])==49 and len(columns['U'])==56,'Design columns')
    example=schema['example']
    for kind in ('request','tie'):
        blob=json.dumps(example[kind+'_input'],ensure_ascii=False,separators=(',',':')).encode('utf8')
        predict.require(hashlib.sha256(blob).hexdigest()==example[kind+'_sha256'],kind+' digest')
    return dict(inputs_S=49,inputs_U=56,example_hashes=2)

def read_outputs(path):
    with path.open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))

def screening(out):
    rows=[]
    with np.load(ROOT/'data/screening.npz',allow_pickle=False) as z:
        for src in ('COCO','OI'):
            flags=z[src]
            predict.require(np.isin(flags,[0,1,3,5,7]).all(),'Source screening flags')
            rows.append(dict(dataset=src,candidates=len(flags),excluded=int(np.count_nonzero(flags&1)),
                             eligible=int((flags==0).sum()),missing_local=int(np.count_nonzero(flags&2)),
                             past_exposure=int(np.count_nonzero(flags&4))))
    core.write_csv(out/'screening.csv',rows)
    predict.require(read_outputs(out/'screening.csv')==read_outputs(ROOT/'evidence/screening.csv'),'Screening')
    return rows

def worked(out,paths,errors,prev,arrays,raw,scores,ranks):
    j=paths.index("CB")
    rows=[]
    for i in range(100):
        ix=(0,0,j,i)
        rows.append(dict(position=i+1,previous_errors=int(prev[ix]),final_errors=int(errors[ix]),
                         final_failure=int(errors[ix]>0),S_hit=int(errors[ix]>0 and ranks['S'][ix]<=10),
                         U_hit=int(errors[ix]>0 and ranks['U'][ix]<=10)))
    core.write_csv(out/'worked_outcomes.csv',rows)
    examples=[]
    for i in (40,92):
        ix=(0,0,j,i)
        examples.append(dict(position=i+1,margins=arrays[1][ix][7:14].tolist(),outcome=rows[i],
                             forecasts={m:dict(raw=float(raw[m][ix]),score=float(scores[m][ix]),
                                               rank=int(ranks[m][ix])) for m in ['S','U']}))
    return examples

def difference(fresh, archived, other, out):
    """Quantify numerical drift without altering candidate order or trial decisions."""
    dr={}
    reorders=[]
    for name in effects.METHODS:
        s,t=fresh[1][name],archived[1][name]
        u,v=fresh[2][name],archived[2][name]
        kept=(u<=10)&(v<=10)&(u!=v)
        for d,b,p,i in np.argwhere(kept):
            ix=(d,b,p,i)
            reorders.append(dict(method=name,source=effects.SOURCES[d],block=int(b)+1,
                                 path=effects.PATHS[p],position=int(i)+1,
                                 primary_rank=int(v[ix]),fresh_rank=int(u[ix])))
        dr[name]=dict(max_abs_probability=float(np.max(abs(s-t))),
                 different_ranks=int(np.count_nonzero(u!=v)),
                 reordered_selected=int(np.count_nonzero(kept)),
                 different_selection_flags=int(np.count_nonzero((u<=10)!=(v<=10))))
    old=read_outputs(out/'contrasts.csv')
    new=read_outputs(other/'contrasts.csv')
    fields=['dataset','panel','method_id','metric']
    def key(r):return tuple(r[k] for k in fields)
    lookup={key(r):r for r in old}
    predict.require(len(lookup)==len(new)==32,'Comparison grid')
    delta={}
    for metric in ('brier','caught'):
        delta[metric]=max(abs(float(r['mean'])-float(lookup[key(r)]['mean'])) for r in new if r['metric']==metric)
    return dict(by_policy=dr,selected_reorders=reorders,contrast_mean_max_abs=delta,
                decisions_matching=sum(lookup[key(r)]['verdict']==r['verdict'] for r in new))

def reproduce(out,engine):
    t=time.monotonic()
    data=ROOT/'data'
    paths=core.check_design(data)
    print('1/6  Verifying file manifest, input definitions and example hashes',flush=True)
    report=dict(python=sys.version.split()[0],numpy=np.__version__,engine=engine,files=integrity(),schema=verify_schema(paths))
    print('2/6  Earlier experiment, five fits, 30 ablations, control choice and planning',flush=True)
    report['screening']=screening(out)
    report['earlier']=earlier.run(ROOT)
    report['exploration']=exploration.run(ROOT)
    report['development']=refit.run(ROOT)
    dev=gru.cuda_development if engine=='cuda' else gru.infer
    if engine=='cuda':
        import torch
        report['cuda']=dict(device=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda)
    report['selection']=selection.run(ROOT,dev)
    report['planning']=planning.run(ROOT,out)
    core.write_csv(out/'selection.csv',[dict(method_id=k,**v) for k,v in report['selection']['table'].items()])
    core.write_csv(out/'exploration.csv',[dict(method=m,panel=p,**v)
            for m,panels in report['exploration']['results'].items() for p,v in panels.items()])
    core.write_csv(out/'ablation.csv',[dict(method=m,panel=p,**v)
            for m,panels in report['development']['ablation']['pooled'].items() for p,v in panels.items()])
    core.write_csv(out/'state_replacement.csv',[dict(panel=p,contrast=k,**v)
            for p,values in report['earlier']['results'].items() for k,v in values.items()])
    print('3/6  Reconstructing 168,000 sets of seven margin quantiles',flush=True)
    arrays=predict.inputs(data)
    report['quantile_vectors']=int(np.prod(arrays[0].shape[:-1])+np.prod(arrays[1].shape[:-1]))
    print('4/6  Fitting and scoring without archived test predictions',flush=True)
    independent=out/'fresh'
    independent.mkdir()
    fresh=core.execute(data,independent,'cuda' if engine=='cuda' else 'numpy',arrays,predict_only=True)
    models=dict(np.load(data/'models.npz',allow_pickle=False))
    frozen_params,frozen_cal=predict.linear_parameters(ROOT,models)
    new_params=json.loads((independent/'parameters.json').read_text(encoding='utf8'))
    report['fresh_calibration_max_abs']={m:float(np.max(np.abs(np.array(new_params['calibration'][m])-v)))
                                           for m,v in frozen_cal.items()}
    report['fresh_parameters_max_abs']={m:max(float(np.max(np.abs(np.array(new_params['params'][m][k])-v)))
                                         for k,v in p.items()) for m,p in frozen_params.items()}
    threshold=1e-8 if engine=='cuda' else 1e-5
    predict.require(max(report['fresh_parameters_max_abs'].values())<threshold and
                    max(report['fresh_calibration_max_abs'].values())<threshold,'Development refit difference')
    with np.load(data/'recurrent_outputs.npz',allow_pickle=False) as z:
        features=(z['seeds'],z['direct'])
    report['recurrent_max_abs']=predict.compare_recurrent(fresh[3],features)
    if engine=='cuda':
        # No substitutions in the strict route. Any change to a GRU output fails this check.
        predict.require(max(report['recurrent_max_abs'].values())==0,'Strict CUDA GRU output changed')
        primary=fresh[:3]
    else:
        # Preserve the original measured GRU scalars for a second portable computation.
        # The independent NumPy calculation and all its differences remain available.
        params,cal=refit.fit_parameters(ROOT)
        cal['DIRECT_REFIT']=frozen_cal['DIRECT_REFIT']
        cal['SHUFFLE']=cal['U']
        primary=predict.forward(paths,arrays,features,params,cal)
        core.save_json(out/'parameters.json',dict(params=params,calibration=cal))
    raw,scores,ranks=primary
    actual=predict.digest_ranks(scores,ranks,arrays[3])
    want=json.loads((data/'rank_checks.json').read_bytes())
    predict.require(actual==want,('Unmatched rank digest',[k for k in actual if actual[k]!=want.get(k)]))
    report['rank_digests_matched']=len(actual)
    if engine=='cuda':
        # The primary and fresh calculations share the same recomputed model output.
        report['prediction_directory']='fresh'
    else:
        predict.save_predictions(out,raw,scores,ranks,paths,arrays,features)
        report['prediction_directory']='.'
    print('5/6  All rank digests matched. Evaluating after selection',flush=True)
    errors,prev=core.assess(data,independent,fresh[1],fresh[2])
    report['results']=effects.run(ROOT,scores,ranks,errors,prev,out,raw=raw)
    location=out/report['prediction_directory']
    report['worked']=worked(location,paths,errors,prev,arrays,raw,scores,ranks)
    report['queue_check_max_abs']=check_queue.audit(location)
    # Post hoc diagnostics read the completed rankings after the hypothesis decisions.
    report['boundaries']=audit_boundaries.run(data,scores,ranks,errors,prev)
    core.save_json(out/'boundary_checks.json',report['boundaries'])
    report['fresh_comparison']=difference(fresh,primary,independent,out)
    counts=report['fresh_comparison']['by_policy'].values()
    print('Fresh versus primary: changed ranks, retained selections at different ranks, membership changes:',
          *(sum(v[key] for v in counts) for key in ('different_ranks','reordered_selected','different_selection_flags')))
    print('Original access logs are excluded. See results.archive_only_fields in report.json.')
    report['elapsed_seconds']=time.monotonic()-t
    report['status']='MATCH'
    core.save_json(out/'report.json',report)
    print('6/6  MATCH',report['results']['decisions'],flush=True)
    print('Fresh decisions agreeing with the archived analysis:',
          report['fresh_comparison']['decisions_matching'],'of 32')
    print('Output:',out)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--engine',choices=('portable','cuda'),default='portable')
    ap.add_argument('--out',type=Path,required=True,help='New or empty output directory')
    args=ap.parse_args()
    reproduce(core.new_output(args.out),args.engine)
