"""Reaggregate out-of-fold development results using the standard library."""
from collections import defaultdict
from pathlib import Path
import csv
from math import fsum


def check():
    models = ['S','S_min','S_median','S_six','U','S_full']
    totals = defaultdict(list)
    groups = {}
    seen = set()
    with (Path(__file__).parent/'ablation_blocks.csv').open(encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            model,panel=row['model'],row['panel']
            b,n,k,y = [int(row[x]) for x in ('block','requests','caught','failed')]
            e=float(row['squared_error'])
            key=(b,panel,model)
            if (model not in models or not 0<=b<120 or key in seen or b%5!=int(row['fold'])
                or n!={'O':600,'L':400}[panel] or not 0<=k<=n//10 or not k<=y<=n or not 0<=e<=n
                or groups.setdefault((b,panel),y)!=y):
                raise ValueError(key)
            seen.add(key)
            totals[model,panel].append((n,e,k))
    if len(seen)!=1440:
        raise ValueError('Incomplete block data')
    for m in models:
        for g in ['O','L']:
            n,e,k=zip(*totals[m,g])
            print(m,g,sum(n),f'{fsum(e)/sum(n):.6f}',sum(k))


if __name__ == "__main__":
    check()
