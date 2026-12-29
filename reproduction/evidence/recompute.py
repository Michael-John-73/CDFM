"""Recompute the study summaries from block-level data using only Python 3.10+."""
from pathlib import Path
from collections import defaultdict, Counter
import csv, hashlib, math, statistics

root = Path(__file__).resolve().parent
def rows(name):
    with (root/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def require(value, what):
    if not value:
        raise ValueError(what)

for line in (root/"SHA256SUMS").read_text(encoding="ascii").splitlines():
    checksum, name = line.split("  ",1)
    require(Path(name).name == name, "Unexpected file name")
    require(hashlib.sha256((root/name).read_bytes()).hexdigest()==checksum,name)
key = lambda r: tuple(r[k] for k in ("dataset","panel","metric","comparator_slot","method_id"))
effects = defaultdict(dict)
for row in rows("block_effects.csv"):
    items = effects[key(row)]
    block = row["block_id"]
    require(block not in items and int(row["missing_count"])==0, "Missing or repeated observation")
    items[block] = float(row["numerator"]) / int(row["denominator"])
    require(abs(items[block] - float(row["effect"]))<1e-10, "Block effect")
test = rows("contrasts.csv")
require(len({key(x) for x in test})==len(test)==len(effects)==32,"Contrast grid")
counts = Counter()
for row in test:
    values = list(effects[key(row)].values())
    require(len(values)==40,"Expected 40 paired blocks")
    mean = statistics.mean(values)
    # Quantile of the Student t distribution at 0.975 with 39 degrees of freedom.
    radius = 2.022690920036761 * statistics.stdev(values) / math.sqrt(40)
    for name, value in (("lower", mean-radius), ("mean", mean), ("upper",mean+radius)):
        require(abs(value-float(row[name]))<1e-10, (key(row),name))
    hyp = row["hypothesis"]
    if hyp == "H11c":
        require(row["verdict"]=="DESCRIPTIVE_ONLY","Unexpected decision")
    else:
        require(row["verdict"]=="SUPPORTED" and mean-radius>float(row["margin"]),hyp)
    counts[hyp] += 1
require(counts==dict(H9=4,H10=4,H11a=8,H11b=8,H11c=8),"Hypothesis grid")
print("32 paired estimates and intervals reproduced: 24 confirmatory, 8 descriptive.")
for row in rows("state_replacement.csv"):
    n, v, mu = int(row["n"]), float(row["variance"]), float(row["mean"])
    z = math.log(4/0.0125)
    r = math.sqrt(2*v*z/n)+14*z/(3*(n-1))
    require(n==4640 and abs(mu-r-float(row["lower"]))<1e-12 and abs(mu+r-float(row["upper"]))<1e-12,"Prior interval")
quota = {(r["dataset"],r["method"]):r for r in rows("quota.csv")}
for k,r in quota.items():
    require(int(r["caught"])+int(r["missed"])==int(r["failures"]) and int(r["selected"])==8000,k)
for src in ("COCO","OI"):
    t = [r for r in rows("transitions.csv") if r["dataset"]==src]
    for method in ("S","U"):
        require(sum(int(r[method]) for r in t)==int(quota[src,method]["caught"]),"Transition total")
    print(src, "prior failure and success, change in detections:", [int(r["U"])-int(r["S"]) for r in t])
print("Prior intervals and fixed-quota totals checked.")

# This section runs after the original paired-contrast checks.
import json

def same(lhs, rhs, label):
    require(math.isclose(float(lhs), float(rhs), abs_tol=1e-10, rel_tol=1e-12), label)

def indexed(filename, fields, n):
    records = rows(filename + ".csv")
    data = {tuple(r[k] for k in fields.split()):r for r in records}
    require(len(records)==len(data)==n, filename)
    return data

def mix32(x):
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & 0xffffffff
    x = ((x ^ (x >> 15)) * 0x846CA68B) & 0xffffffff
    return x ^ (x >> 16)

def percentiles(samples):
    ordered = sorted(samples)
    for p in (0.025,0.975):
        z=(len(samples)-1)*p
        j=math.floor(z)
        yield ordered[j]+(z-j)*(ordered[j+1]-ordered[j])

# A single vector of 40 block indices travels through every contrast in a source.
for ds_id, ds in enumerate(("COCO","OI")):
    columns = [q for q in test if q["dataset"]==ds]
    block_order=sorted(effects[key(columns[0])])
    values=[[effects[key(column)][i] for i in block_order] for column in columns]
    base=mix32(mix32(mix32(20261213)^ds_id)^25)
    offsets=[mix32(i^0x9E3779B9) for i in range(40)]
    samples=[[] for _ in columns]
    for j in range(10000):
        rep=mix32(base^j)
        ix=[(mix32(rep^k)*40)>>32 for k in offsets]
        for out,v in zip(samples,values):
            out.append(sum(v[i] for i in ix)/40)
    for q,values in zip(columns,samples):
        for name,v in zip(("bootstrap_lower","bootstrap_upper"),percentiles(values)):
            same(v,q[name],(name,key(q)))
for r in indexed("power","pair_id scenario",50).values():
    n = int(r["simulations"])
    z = 1.959963984540054
    for h in ("H9","H10","H11a","H11b","H11c"):
        p = int(r[h+"_successes"])/n
        same(p,r[h+"_power"],"Pilot joint proportion")
        lower=(p+z*z/(2*n)-z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)
        same(lower,r[h+"_wilson_lower"],"Pilot Wilson lower bound")
print("Reproduced 32 bootstrap intervals and the Wilson lower bounds from pilot counts.")

schema=json.loads((root/"feature_schema.json").read_text(encoding="utf-8"))
col=schema["columns"]
require(len(col["S"])==49 and len(col["U"])==56 and col["S"]==col["U"][:49],"Input columns")
require(col["U"][49:]==col["PRE_7"][-7:]==col["PRE_29"][56:63],"Margin positions")
for k in ("tie","request"):
    data=json.dumps(schema["example"][k+"_input"],ensure_ascii=False,sort_keys=True,
                    allow_nan=False,separators=(",",":")).encode()
    require(hashlib.sha256(data).hexdigest()==schema["example"][k+"_sha256"],"Serialization")
for r in indexed("calibration","method",9).values():
    require(math.isfinite(float(r["a"])) and 1e-6<=float(r["b"])<math.inf,"Calibration")
for r in indexed("screening","dataset",2).values():
    require(int(r["eligible"])+int(r["excluded"])==int(r["candidates"]),"Screening")
pnl=indexed("panel_scores","dataset panel method",72)
pth=indexed("path_scores","dataset path method",360)
bins=indexed("reliability","dataset panel method bin",720)
policies=indexed("policy_sensitivity","dataset method policy",72)
bits=indexed("bit_errors","dataset",2)
for (ds,g,m),q in pnl.items():
    g_rows=[pth[ds,k,m] for k in schema["ordered_panels"][g]]
    b_rows=[bins[ds,g,m,str(i)] for i in range(10)]
    n=sum(int(r["n"]) for r in b_rows)
    require(n==int(q["n"])==4000*len(g_rows),"Panel sample size")
    require(sum(int(r["events"]) for r in b_rows)==int(q["failures"]),"Bin counts")
    for r in b_rows:
        if int(r["n"]):
            same(int(r["events"])/int(r["n"]),r["event_rate"],"Bin frequency")
            require(int(r["bin"])<=10*float(r["mean_prediction"])<=int(r["bin"])+1,"Bin location")
    for k,colname in (("raw_brier","sum_raw_sq_error"),("brier","sum_sq_error")):
        same(sum(float(r[colname]) for r in b_rows)/n,q[k],(ds,g,m,k))
    same(sum(int(r["n"])*float(r["mean_prediction"] or 0) for r in b_rows)/n,
         q["mean_prediction"],"Panel risk")
    for field in ("n","failures","selected","caught"):
        same(sum(int(r[field]) for r in g_rows),q[field],field)
    for field in ("event_rate","mean_prediction","raw_brier","brier"):
        same(sum(float(r[field])*int(r["n"]) for r in g_rows)/n,q[field],field)
for r in rows("policy_details.csv"):
    value=(pnl if r["level"]=="panels" else pth)[r["dataset"],r["key"],r["method"]]
    for field in ("n","brier","caught"):
        same(value[field],r[field],field)
for r in test:
    ds,g=r["dataset"],r["panel"]
    u=pnl[ds,g,"U"]
    c=pnl[ds,g,r["method_id"]]
    paired = (float(c["brier"])-float(u["brier"]) if r["metric"]=="brier"
              else 1000*(int(u["caught"])-int(c["caught"]))/int(u["n"]))
    same(paired,r["mean"],key(r))
for (ds,),r in bits.items():
    n=int(r["n"])
    require(int(r["unique_starts"])*20==n and int(r["start_failures"])==0,"Starting messages")
    require(n*256==int(r["final_bits"]) and int(r["bit_change_matches_pre_final_ber"])==n,"Bits")
    same(int(r["incorrect_bits"])/(n*256),r["ber"],"BER")
    require(int(r["success_failure"])+int(r["failure_failure"])==int(r["failures"]),"Positive events")
    require(int(r["success_success"])+int(r["failure_success"])+int(r["failures"])==n,"Transitions")
for (ds,m,k),r in policies.items():
    found=int(r["caught"])
    n=int(r["selected"])
    require(n==dict(top5=4000,top10=8000,top20=16000,mixed10=8000)[k],k)
    require(found+int(r["successful_selected"])==n and found==int(r["new"])+int(r["persistent"]),m)
    require(found+int(r["missed"])==int(bits[ds,]["failures"]),"Coverage")
    if k=="top10":
        require(found==sum(int(pnl[ds,g,m]["caught"]) for g in schema["ordered_panels"]),m)
        if (ds,m) in quota:
            same(found,quota[ds,m]["caught"],m)
for (ds,m,k),r in indexed("overlap","dataset comparator policy",64).items():
    both=int(r["caught_both"])
    require(both<=int(r["selected_both"])<=int(policies[ds,m,k]["selected"]),"Overlap")
    require(both+int(r["caught_U_only"])==int(policies[ds,"U",k]["caught"]),"U overlap")
    require(both+int(r["caught_comparator_only"])==int(policies[ds,m,k]["caught"]),"Other overlap")
    require(int(r["missed_both"])+int(r["caught_U_only"])==int(policies[ds,m,k]["missed"]),"Misses")
print("Checked input layout, example digests, panel and path scores, reliability, quotas and overlaps.")

import runpy
for check in ("check_ablation.py", "check_stress.py"):
    runpy.run_path(str(root / check), run_name="__main__")
