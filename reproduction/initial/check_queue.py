"""Independent worked example. Requires only Python's standard library and generated outputs."""
import argparse
import csv
import json
import math
from pathlib import Path

def audit(path: Path):
    """Recalculate standardized forecasts, tie ranks and catches on all 100 requests."""
    with (path/'worked_queue.csv').open(encoding='utf8',newline='') as f:
        rows=list(csv.DictReader(f))
    with (path/'worked_outcomes.csv').open(encoding='utf8',newline='') as f:
        observations=list(csv.DictReader(f))
    model=json.loads((path/'parameters.json').read_bytes())
    if len(rows)!=100 or len(observations)!=100:
        raise ValueError("Expected one complete CB queue")
    diff=0.
    for name,width in [('S',49),('U',56)]:
        params=model['params'][name]
        a,b=model['calibration'][name]
        if len(params['beta'])!=width+1:
            raise ValueError('Parameter dimensions')
        probabilities=[]
        for i,row in enumerate(rows):
            x=[float(row['x'+str(j)]) for j in range(1,width+1)]
            normalized=[(v-m)/s for v,m,s in zip(x,params['mu'],params['sd'],strict=True)]
            logit=params['beta'][0]+math.fsum(v*w for v,w in zip(normalized,params['beta'][1:],strict=True))
            raw=1/(1+math.exp(-logit))
            clipped=min(1-1e-12,max(1e-12,raw))
            q=1/(1+math.exp(-a-b*math.log(clipped/(1-clipped))))
            diff=max(diff,abs(raw-float(row['raw_'+name])),abs(q-float(row['q_'+name])))
            probabilities.append(q)
        order=sorted(range(100),key=lambda i:(-probabilities[i],int(rows[i]['tie_priority'])))
        count=0
        for position,i in enumerate(order,1):
            if int(rows[i]['position'])!=i+1 or int(observations[i]['position'])!=i+1:
                raise ValueError('Mismatched input order')
            flag=int(position<=10)
            hit=flag*int(int(observations[i]['final_errors'])>0)
            if (position!=int(rows[i]['rank_'+name]) or flag!=int(rows[i]['top10_'+name])
                    or hit!=int(observations[i][name+'_hit'])):
                raise ValueError('Selection or hit mismatch')
            count+=hit
        print(name,'selected row numbers:',[i+1 for i in order[:10]],'failures:',count)
    if diff>1e-12:
        raise ArithmeticError(f'Probability mismatch: {diff}')
    print('100 requests, 200 independently calculated probabilities and ranks matched. Max error',diff)
    return diff

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    directory=parser.parse_args().results
    audit(directory/'fresh' if not (directory/'worked_queue.csv').exists() else directory)
