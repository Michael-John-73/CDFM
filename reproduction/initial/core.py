"""Self-contained forward and inference pass without any archived forecasts or result tables.

The strict CUDA and independent NumPy paths need only measured covariates,
development outcomes, GRU parameters, order priorities, and the design. Final
error counts are opened only after prediction. Use --predict-only to omit them.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='2'
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    sys.path.insert(0,str(ROOT))
import numpy as np
import effects
import gru
import predict
import refit

def save_json(path, data):
    def convert(x):
        if isinstance(x,np.generic):
            return x.item()
        if isinstance(x,np.ndarray):
            return x.tolist()
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(data,default=convert,allow_nan=False,indent=2)+'\n',encoding='utf8')

def new_output(path):
    path=Path(path).resolve()
    if path==ROOT or path.is_relative_to(ROOT/'data') or path.is_relative_to(ROOT/'evidence'):
        raise ValueError('Choose a separate results folder')
    path.mkdir(exist_ok=True,parents=True)
    if any(path.iterdir()):
        raise FileExistsError('The output directory must be empty. Choose a fresh --out path.')
    return path

def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def fit_from_states(data,models,engine):
    """Fit on disjoint development data. Rebuild every required GRU covariate."""
    infer=gru.cuda_development if engine=='cuda' else gru.infer
    with np.load(data/'development.npz',allow_pickle=False) as z:
        # This route recomputes recurrent features from development states.
        a={k:z[k] for k in ('fit_start','fit_previous','fit_outcome','cal_start',
                             'cal_previous','cal_outcome','cal_changed')}
    a['fit_seed11']=refit._forward(infer,models,a['fit_start'],'GRU11')
    a['cal_recurrent']=np.stack([refit._forward(infer,models,a['cal_start'],'GRU'+str(seed))
                                 for seed in (11,23,37,53,71)],axis=-1)
    params,cal=refit._refit(a)
    direct=refit._forward(infer,models,a['cal_start'],'DIRECT_REFIT')
    cal['DIRECT_REFIT']=refit._calibrate(direct.ravel(),a['cal_outcome'].ravel().astype(np.float64))
    cal['SHUFFLE']=cal['U']
    return params,cal

def model_weights(data):
    with np.load(data/'models.npz',allow_pickle=False) as z:
        # No fitted logistic parameters or calibration values in this route.
        return {k:z[k] for k in z.files if k.startswith(('GRU','DIRECT_REFIT_'))}

def check_design(data):
    spec=json.loads((data/'design.json').read_bytes())
    predict.require(tuple(spec["paths"])==effects.PATHS and tuple(spec["sources"])==effects.SOURCES
        and spec['seeds']==[11,23,37,53,71] and spec['request_count']==160000
        and set(spec['methods'])==set(effects.METHODS),'Design mismatch')
    return tuple(spec["paths"])

def execute(data, out, engine, arrays=None, predict_only=False):
    """Calculate fresh fitted models, probabilities and within-queue ranks."""
    paths=check_design(data)
    models=model_weights(data)
    print('Fitting and calibrating from development states with',engine,flush=True)
    params,cal=fit_from_states(data,models,engine)
    save_json(out/'parameters.json',dict(params=params,calibration=cal))
    if arrays is None:
        arrays=predict.inputs(data)
    print('Computing six recurrent outputs per request and scoring nine policies',flush=True)
    fresh=predict.recurrent(models,arrays[0],paths,gru.cuda_infer if engine=='cuda' else gru.infer)
    raw,scores,ranks=predict.forward(paths,arrays,fresh,params,cal)
    predict.save_predictions(out,raw,scores,ranks,paths,arrays,fresh)
    checks=predict.digest_ranks(scores,ranks,arrays[3])
    save_json(out/'rank_digests.json',checks)
    if not predict_only:
        assess(data,out,scores,ranks)
    return raw,scores,ranks,fresh

def assess(data,out,scores,ranks):
    with np.load(data/'outcomes.npz',allow_pickle=False) as z:
        errors=z['final_errors']
        prev=z['previous_errors']
    predict.require(all(a.shape==predict.GRID and a.dtype.kind in 'iu' and
                        a.min()>=0 and a.max()<=256 for a in (errors,prev)),
                    'Evaluation records')
    y=errors>0
    tables,decisions=effects._contrasts(scores,ranks,y)
    for name,rows in tables.items():
        write_csv(out/(name+'.csv'),rows)
    hits={src:{m:int(((rank[i]<=10)&y[i]).sum()) for m,rank in ranks.items()}
          for i,src in enumerate(effects.SOURCES)}
    save_json(out/'decisions.json',dict(engine_scope='fresh GRU and logistic computation',
              decisions=decisions,caught=hits))
    print('Fresh decisions:',decisions,flush=True)
    return errors,prev

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine',choices=('numpy','cuda'),default='numpy')
    parser.add_argument('--out',required=True,type=Path,help='A new or empty folder for results')
    parser.add_argument('--predict-only',action='store_true',help='Do not open final outcomes')
    args=parser.parse_args()
    execute(ROOT/'data',new_output(args.out),args.engine,predict_only=args.predict_only)
