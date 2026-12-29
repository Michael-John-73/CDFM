"""Forward computation at the feature boundary. No truth file is read here."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import gru

GRID=(2,40,20,100)
QUANTILES=(0.,.1,.25,.5,.75,.9,1.)
LINEAR=('S','U','PRE_MIN','PRE_7','PRE_29')
def require(ok,context):
    if not ok:
        raise ValueError(context)

def summaries(distances):
    """Linear interpolation of sorted unsigned decoder distances with no payload bit order."""
    require(distances.shape[-1]==256 and np.isfinite(distances).all() and distances.min()>=0,
            'Invalid unsigned distances')
    require((distances[...,1:]>=distances[...,:-1]).all(),'Distances must be sorted')
    t=255*np.array(QUANTILES)
    lo=np.floor(t).astype(int)
    return (distances[...,lo]+(distances[...,np.ceil(t).astype(int)]-distances[...,lo])*(t-lo)).astype(np.float32)

def inputs(data):
    with np.load(data/'test_inputs.npz',allow_pickle=False) as f:
        x0=f['state0']
        prev=f['previous']
        change=f['bitdiff']
        require(x0.shape==(2,40,100,29) and prev.shape==GRID+(29,) and change.shape==GRID,'Input grid')
        require(np.isfinite(x0).all() and np.isfinite(prev).all() and change.dtype.kind=='u' and change.max()<=256,
                'State or changed bit count')
        for key,state in (('margins0',x0),('margins',prev)):
            vals=summaries(f[key])
            require(np.array_equal(state[...,7:14],vals),key+' does not reconstruct the recorded feature columns')
            state[...,7:14]=vals
    with np.load(data/'order.npz',allow_pickle=False) as f:
        tie,donor=f['tie'],f['donor']
    require(tie.shape==GRID and (np.sort(tie.reshape(2,-1))==np.arange(80000)).all(),'Tie priorities')
    require(donor.shape==GRID and (np.sort(donor,axis=-1)==np.arange(100)).all() and
            (donor!=np.arange(100)).all() and (donor%2==np.arange(100)%2).all(),'Cyclic reassignment')
    return x0,prev,change,tie,donor

def recurrent(models,states,paths,forward):
    """Return raw scalar features from the seed-specific models and the refitted GRU."""
    def apply(name):
        v=forward(models,states.reshape(-1,29),paths,name)
        return v.reshape(*states.shape[:-1],len(paths)).swapaxes(-2,-1)
    seeds=np.stack([apply('GRU'+str(i)) for i in (11,23,37,53,71)],axis=-1)
    return seeds,apply("DIRECT_REFIT")

def linear_parameters(root,models):
    params={m:{k:models[m+'_'+k] for k in ('mu','sd','beta')} for m in LINEAR}
    with (root/'evidence/calibration.csv').open(encoding='utf-8-sig',newline='') as f:
        cal={r['method']:(float(r['a']),float(r['b'])) for r in csv.DictReader(f)}
    require(cal['SHUFFLE']==cal['U'],'Control calibration mismatch')
    return params,cal

def path19(paths):
    return np.array([[len(p),*(p[-1]==c for c in 'ABC'),
                  *(op==c for op in p.ljust(5) for c in 'ABC')] for p in paths],dtype=np.float64)

def design(paths,x0,previous,seeds):
    """Columns 0:49 are S. U appends the seven pre-final margins to them."""
    a=np.empty(previous.shape[:-1]+(49,),np.float64)
    a[...,:19]=path19(paths)[:,None,:]
    a[...,19:48]=x0[...,None,:,:]
    a[...,48]=seeds[...,0]
    return a

def logistic(x,p):
    require(x.shape[-1]+1==len(p['beta']) and (p['sd']>0).all(),'Logistic design')
    z=(x-p['mu'])/p['sd']
    v=z@p['beta'][1:]+p['beta'][0]
    return 1/(1+np.exp(-v))

def calibrate(raw,cal):
    p={}
    for name,v in raw.items():
        a,b=cal[name]
        require(np.isfinite(a) and np.isfinite(b) and b>=1e-6 and np.isfinite(v).all() and
                v.min()>=0 and v.max()<=1,'Raw range or calibration '+name)
        t=np.clip(v,1e-12,1-1e-12)
        p[name]=1/(1+np.exp(-(a+b*np.log(t/(1-t)))))
    return p

def rank(p,tie):
    require(p.shape==tie.shape and np.isfinite(p).all(),'Scores and tie priority must align')
    return (np.lexsort((tie,-p),axis=-1).argsort(axis=-1)+1).astype(np.uint16)

def forward(paths,arrays,features,params,cal):
    x0,prev,change,tie,donor=arrays
    seeds,direct=features
    start=design(paths,x0,prev,seeds)
    margins=prev[...,7:14]
    shifted=np.take_along_axis(margins,donor[...,None],axis=-2)
    raw={'B3_MEAN':seeds.mean(axis=-1,dtype=np.float64),'DIRECT_REFIT':direct,
         'BIT_DIFF':change.astype(np.float64)/256,'S':logistic(start,params['S'])}
    for m,extra in [('U',margins),('PRE_MIN',margins[...,:1]),('PRE_7',margins),('PRE_29',prev),('SHUFFLE',shifted)]:
        base=start[...,:19] if m in ('PRE_MIN','PRE_7') else start
        raw[m]=logistic(np.concatenate((base,extra),axis=-1),params['U' if m=='SHUFFLE' else m])
    scores=calibrate(raw,cal)
    ranks={m:rank(x,tie) for m,x in scores.items()}
    return raw,scores,ranks

def digest_ranks(scores,ranks,tie):
    def digest(a):
        return hashlib.sha256(a.astype('<u2').tobytes()).hexdigest()
    d={}
    for name,p in scores.items():
        d['rank_'+name]=digest(ranks[name])
        d['mixed_'+name]=digest(rank(p.reshape(2,40,-1),tie.reshape(2,40,-1)))
    return d

def compare_recurrent(model_inputs,reference):
    differences={}
    for k,v,ref in zip(['seeds','direct'],model_inputs,reference,strict=True):
        require(v.shape==ref.shape and np.isfinite(v).all(),'Invalid GRU '+k)
        differences[k]=float(np.max(np.abs(v-ref)))
        require(differences[k]<2e-5,'GRU forward discrepancy '+k)
    return differences

def save_predictions(out,raw,scores,ranks,paths,arrays,features):
    """Store actual outputs before opening evaluation counts, including one worked 100-row queue."""
    np.savez_compressed(out/'predictions.npz',**{prefix+m:v for prefix,t in
          [('raw_',raw),('score_',scores),('rank_',ranks)] for m,v in t.items()})
    j=paths.index("CB")
    ix=np.s_[0,0,j]
    base=design(paths,arrays[0][0,0],arrays[1][0,0],features[0][0,0])[j]
    design56=np.column_stack((base,arrays[1][ix][:,7:14]))
    with (out/'worked_queue.csv').open('w',newline='',encoding='utf8') as fh:
        writer=csv.writer(fh)
        writer.writerow(['position',*[f'x{i+1}' for i in range(56)],'tie_priority',
                         'raw_S','q_S','rank_S','top10_S','raw_U','q_U','rank_U','top10_U'])
        for i,x in enumerate(design56):
            writer.writerow([i+1,*x,arrays[3][ix][i],
                             *(v for m in ('S','U') for v in (raw[m][ix][i],scores[m][ix][i],
                                                         ranks[m][ix][i],int(ranks[m][ix][i]<=10)))])
