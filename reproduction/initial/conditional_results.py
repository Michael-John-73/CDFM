"""Reproduce the post hoc fixed-quota contrasts in Table 10.

Use the primary predictions.npz from the portable reproduction. The script
checks its rank digests before comparing the three policies within each block.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

SOURCES = ("COCO", "OI")
PANELS = {"All": slice(None), "O": slice(6), "OP": slice(10, 16),
          "L": slice(6, 10), "LP": slice(16, 20)}
POLICIES = ("U", "BIT_DIFF", "PRE_7")
T975 = 2.022690920036761


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(blocks: dict, **condition) -> list[dict]:
    """Pair 40 source blocks, retaining the paired messages and paths in each."""
    out = []
    for key in POLICIES[1:]:
        delta = blocks["U"] - blocks[key]
        assert delta.shape == (40,)
        mid = float(delta.mean())
        half = T975 * float(delta.std(ddof=1)) / np.sqrt(40)
        out.append(dict(**condition, comparator=key, blocks=40,
                        yield_u=blocks["U"].mean(), yield_comparator=blocks[key].mean(),
                        difference=mid, lower=mid-half, upper=mid+half))
    return out


def calculate(package: Path, predictions: Path, out: Path) -> None:
    data, evidence = package/"data",package/"evidence"
    out.mkdir(parents=True,exist_ok=True)
    design=json.loads((data/"design.json").read_bytes())
    assert design["paths"]=="BA CB AC ACB BAC CBA ABCA BCAB ABCAB BCABC AAB BAA BBC CBB CCA ACC ACBA BACB BACAB ACBBC".split()
    assert tuple(design["sources"]) == SOURCES
    checks=json.loads((data/"rank_checks.json").read_bytes())
    with np.load(predictions,allow_pickle=False) as p:
        ranks={k[5:]:p[k] for k in checks if k.startswith("rank_")}
    for name,rank in ranks.items():
        assert hashlib.sha256(rank.astype("<u2").tobytes()).hexdigest()==checks["rank_"+name]
    with np.load(data/"outcomes.npz",allow_pickle=False) as a:
        y,prev=a["final_errors"]>0,a["previous_errors"]>0
        assert not a["start_errors"].any() and y.shape==(2,40,20,100)
    top={(r["dataset"],r["method"],r["policy"]):r for r in read_csv(evidence/"policy_sensitivity.csv")}
    scores={(r["dataset"],r["method"],r["panel"]):r for r in read_csv(evidence/"panel_scores.csv")}
    overlap={(r["dataset"],r["comparator"]):r for r in read_csv(evidence/"overlap.csv") if r["policy"]=="top10"}
    quotas = []
    for i,source in enumerate(SOURCES):
        for name in POLICIES[1:]:
            u,other=ranks["U"][i]<=10,ranks[name][i]<=10
            v=overlap[source,name]
            assert int(v["caught_U_only"])==(u&~other&y[i]).sum()
            assert int(v["caught_comparator_only"])==(other&~u&y[i]).sum()
        for panel,sl in PANELS.items():
            final=y[i,:,sl]
            for q in ((5,10,20) if panel=="All" else (10,)):
                block={}
                for meth in POLICIES:
                    hit=final & (ranks[meth][i,:,sl]<=q)
                    if panel=="All":
                        record=top[source,meth,"top"+str(q)]
                        assert int(record["new"])==(hit & ~prev[i,:,sl]).sum()
                        assert int(record["persistent"])==(hit & prev[i,:,sl]).sum()
                    else:
                        record=scores[source,meth,panel]
                    assert hit.sum()==int(record["caught"])
                    block[meth]=hit.sum(axis=-1).mean(axis=1)*10
                quotas.extend(compare(block,source=source,panel=panel,checks=q,requests=final.size))
    save_rows(out/"quota_contrasts.csv",quotas)
    print(f"Verified {len(ranks)} rank arrays and {y.size:,} outcomes.")
    print(f"Saved {len(quotas)} paired fixed-quota comparisons.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package",type=Path,required=True)
    parser.add_argument("--predictions",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    calculate(args.package,args.predictions,args.output)
