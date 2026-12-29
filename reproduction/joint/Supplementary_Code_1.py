"""Post hoc joint logistic scoring and matched-budget mixed queues."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import sys, json, csv, hashlib, platform
from pathlib import Path
import numpy as np
import scipy
from scipy.special import expit,logit
from scipy.stats import t

import argparse
parser=argparse.ArgumentParser(description="Recreate the post hoc joint-score and mixed-queue comparisons.")
parser.add_argument('--reproduction',type=Path,required=True,help='CDFM reproduction directory')
parser.add_argument('--data',type=Path,default=Path(__file__).with_name("Supplementary_Data_1.csv"))
parser.add_argument('--out',type=Path,required=True,help='New, unused results directory')
args=parser.parse_args()
if not __debug__:raise RuntimeError('Integrity checks require the standard Python interpreter without -O.')
repo,out=args.reproduction,args.out
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(args.data)=='b927371451621eea5551495c29452074cab55e4bc72792610ebb14599bb55f31','The supplementary data file has changed.'
spec=json.loads((repo/'followup/design.json').read_bytes())
paths=spec['paths']
more={}
with args.data.open(encoding='utf8',newline='')as fd:
    reader=csv.DictReader(fd)
    for ds,B,n in [('fit',120,10),('COCO',160,20),('OI',40,20)]:
        c=np.empty((B,n,100),dtype=np.int16)
        pr=np.empty_like(c)
        for b,i,j in np.ndindex(c.shape):
            r=next(reader)
            assert (r['split'],int(r['block']),r['path'],int(r['position']))==(ds,b,paths[i],j)
            c[b,i,j]=int(r['changes'])
            if ds!='fit':pr[b,i,j]=int(r['priority'])
        more[ds,'count']=c
        if ds!='fit':
            more[ds,'priority']=pr
            assert np.array_equal(c,np.load(repo/'posthoc'/(ds+'__changes.npy')))
    assert next(reader,None) is None
out.mkdir(exist_ok=False,parents=True)
def load(prefix,k):
    if (prefix,k) in more:return more[prefix,k]
    if prefix in ('fit','cal'):
        suffix={'state':'start','margin':'previous','count':'changed','final':'outcome',
                'forecast':'seed11' if prefix=='fit' else 'recurrent'}[k]
        a=np.load(repo/'initial'/('development__'+prefix+'_'+suffix+'.npy'))
        if k=='margin':return a[...,7:14]
        if suffix=='recurrent':return a[...,0]
        return a
    suffix={'state':'state0','forecast':'b3','margin':'margin7','u':'u','pre':'pre_errors','final':'final_errors'}[k]
    a=np.load(repo/'posthoc'/(prefix+'__'+suffix+'.npy'))
    return (a>0) if k in ('pre','final') else a
def save_csv(name,rows):
    with (out/name).open('w',encoding='utf8',newline='')as f:
        wr=csv.DictWriter(f,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
path_enc=np.array([[len(p),*(int(c==p[-1]) for c in 'ABC'),*(int(z==c) for z in p.ljust(5) for c in 'ABC')]for p in paths],float)
def predictors(ds):
    state,forecast,margin,count=[load(ds,k)for k in ('state','forecast','margin','count')]
    x=np.empty((*count.shape,57))
    x[...,:19]=path_enc[None,:count.shape[1],None,:]
    x[...,19:48]=state[:,None]
    x[...,48]=forecast
    x[...,49:56]=margin
    x[...,56]=count
    assert np.isfinite(x).all()
    return x.reshape(-1,57)
def newton(x,y,penalty):
    theta=np.zeros(x.shape[1]);R=np.eye(theta.size)*penalty;R[0,0]=0
    for step in range(1,61):
        p=expit(x@theta)
        g=x.T@(p-y)/len(y)+R@theta
        h=(x.T @ (x*(p*(1-p))[:,None]))/len(y)+R
        d=np.linalg.solve(h,g)
        theta-=d
        if np.max(np.abs(d))<1.e-9:
            assert np.max(np.abs(g))<1.e-8
            return theta,step
    raise ArithmeticError("Fit failed")
def raw(x,model):
    k=len(model['mean'])
    return expit(((x[:,:k]-model['mean'])/model['sd'])@model['beta'][1:]+model['beta'][0])
def score(x,model):
    a,b=model['calibration']
    return expit(a+b*logit(raw(x,model).clip(1e-12,1-1e-12)))
xf,xc=predictors('fit'),predictors('cal')
yf,yc=(load(k,'final').ravel().astype(float) for k in ('fit','cal'))
assert xf.shape==(120000,57) and xc.shape==(20000,57)
mu=xf.mean(0);sd=xf.std(0);sd[sd<=1e-8]=1
design=np.column_stack((np.ones(len(xf)),(xf-mu)/sd))
models={}
for mode,size in [('U',56),('J',57)]:
    beta,steps=newton(design[:,:size+1],yf,.01)
    model=dict(mean=mu[:size],sd=sd[:size],beta=beta)
    z=logit(raw(xc,model).clip(1e-12,1-1e-12))
    ab,it=newton(np.column_stack((np.ones(len(z)),z)),yc,0)
    assert ab[1]>1e-6
    model.update(calibration=ab,fit_iterations=steps,calibration_iterations=it)
    models[mode]=model
    print(mode,'calibration',ab,'last slope',beta[-1],flush=True)
(out/'models.json').write_text(json.dumps(models,default=lambda v:v.tolist(),indent=2))
del xf,xc,design
policies=['D','U','DU','J']
def permutations(B,ds_num,rep):
    gen=np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261230,ds_num,rep])))
    pairs=np.stack([gen.permutation(1000) for b in range(B)])
    return (2*pairs[...,None]+np.arange(2)).reshape(B,20,100)
def select(ranks,queue,k):
    pos=np.take_along_axis(ranks[:,None,:],queue,axis=-1)
    idx=np.argpartition(pos,k-1,axis=2)[:,:,:k]
    return np.take_along_axis(queue,idx,axis=2).reshape(len(queue),200).astype(np.int16)
def rank(*priority):
    return np.lexsort(priority,axis=1).argsort(axis=1)
def predict(ds_index,ds,B):
    xx=predictors(ds)
    q=load(ds,'u').reshape(B,-1)
    err=float(np.max(np.abs(q-score(xx,models['U']).reshape(B,-1))))
    assert err<1e-10,err
    j=score(xx,models['J']).reshape(B,-1)
    c=load(ds,'count').reshape(B,-1).astype(int)
    tiebreak=load(ds,'priority').reshape(B,-1)
    assert np.all(np.sort(tiebreak,axis=1)==np.arange(2000))
    ranks=[rank(tiebreak,-c),rank(tiebreak,-q),rank(tiebreak,-q,-c),rank(tiebreak,-j)]
    perpath=np.stack([v.reshape(B,20,100).argsort(axis=2).argsort(axis=2)+1 for v in ranks[:3]],axis=1)
    for m,name in enumerate(['D','U','DU']):
        ordered=np.take_along_axis(perpath[:,m],tiebreak.reshape(B,20,100).argsort(-1),-1)
        assert hashlib.sha256(ordered.astype('<u2').tobytes()).hexdigest()==spec['fixed_rank_sha256'][ds][name]
    print(ds,'max U score residual',err,'original rank digests match',flush=True)
    queues=np.broadcast_to(np.arange(2000),(B,2000))
    def select_all(q,k):return np.stack([select(r,q,k)for r in ranks])
    for layout,ix in [('path',select_all(queues.reshape(B,20,100),10)[None]),
                      ('mixed',np.stack([select_all(permutations(B,ds_index,r),10) for r in range(100)])),
                      ('pooled',select_all(queues[:,None,:],200)[None])]:
        assert np.all(np.diff(np.sort(ix,axis=-1),axis=-1)>0)
        np.save(out/(ds+'_'+layout+'_selections.npy'),ix,allow_pickle=False)
    np.save(out/(ds+'_joint_score.npy'),j,allow_pickle=False)
    return err
sources=[('COCO',160),('OI',40)]
residual={ds:predict(i,ds,B) for i,(ds,B) in enumerate(sources)}
record={'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,
        'policy_order':policies,'max_U_residual':residual,'sha256':{f.name:sha(f) for f in sorted(out.iterdir())}}
(out/'prediction_checks.json').write_text(json.dumps(record,indent=2))
summary=[];comparisons=[];blocks=[];replicates=[]
for ds,B in sources:
    y=load(ds,'final').reshape(B,2000).astype(bool);pre=load(ds,'pre').reshape(B,2000).astype(bool)
    for layout in ('path','mixed','pooled'):
        ix=np.load(out/(ds+'_'+layout+'_selections.npy'))
        def num(mask):
            return np.take_along_axis(mask[None,None,:,:],ix,axis=-1).sum(axis=-1)
        total=num(y);new=num(y&~pre);persistent=num(y&pre)
        assert np.array_equal(new+persistent,total)
        subset=total.sum(axis=-1)
        avg=total.mean(axis=0)
        for i,k in enumerate(policies):
            row=dict(source=ds,layout=layout,policy=k,blocks=B,repeats=len(ix),checks=B*200,
                     detections=subset[:,i].mean(),new=new[:,i].sum(axis=-1).mean(),
                     persistent=persistent[:,i].sum(axis=-1).mean(),precision=avg[i].mean()/2,
                     low_total=subset[:,i].min(),high_total=subset[:,i].max())
            summary.append(row)
            for b in range(B):
                blocks.append(dict(source=ds,layout=layout,policy=k,block=b,total=avg[i,b],
                                   new=new[:,i,b].mean(),persistent=persistent[:,i,b].mean()))
            for r in range(len(ix)):
                replicates.append(dict(source=ds,layout=layout,policy=k,rep=r,total=subset[r,i],
                                      new=new[r,i].sum(),persistent=persistent[r,i].sum()))
            if k=='DU':continue
            effects=(avg[2]-avg[i])/2
            se=effects.std(ddof=1)/np.sqrt(B)
            half=t.ppf(.975,B-1)*se
            contrasts=(subset[:,2]-subset[:,i])/(2*B)
            comparisons.append(dict(source=ds,layout=layout,comparator=k,blocks=B,du_minus_pp=effects.mean(),
                                    lower=effects.mean()-half,upper=effects.mean()+half,
                                    min_pp=contrasts.min(),max_pp=contrasts.max()))
        print(ds,layout,'D/U/DU/J',subset.mean(0),'precision',avg.mean(1)/2,flush=True)
save_csv('summary.csv',summary);save_csv('paired.csv',comparisons);save_csv('blocks.csv',blocks);save_csv('reassignments.csv',replicates)


print('PASS: 24 policy rows and 18 paired differences in',out)
