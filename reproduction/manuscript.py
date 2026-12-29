"""Rebuild the current manuscript tables and figures from verified numerical outputs."""
import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt

if not __debug__:
    raise RuntimeError("Verification requires Python without -O.")
results = Path(sys.argv[1]).resolve()
out = results / "manuscript"
if json.loads((results/"summary.json").read_bytes())["status"] != "PASS":
    raise ValueError("Run the complete measurement analysis first.")
out.mkdir(exist_ok=True)

def readcsv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

case = readcsv(results / "followup/quota.csv")
follow = [row for row in readcsv(results / "followup/contrasts.csv") if row["hypothesis"] in ("H12", "H13")]
main = readcsv(results / "primary/contrasts.csv")
assert len(main)==32 and sum(x['verdict']=='SUPPORTED' for x in main)==24 and sum(x['verdict']=='DESCRIPTIVE_ONLY' for x in main)==8
assert len(follow)==8 and all(x['status']=='SUPPORTED' and float(x['lower'])>float(x['margin']) for x in follow)
D={(x['dataset'],x['method'],int(x['quota']),x['scope']):x for x in case}
sources=['COCO','OI']
seen=['BA','CB','AC','ACB','BAC','CBA','ABCA','BCAB','ABCAB','BCABC','AAB','BAA','BBC','CBB','CCA','ACC','ACBA','BACB','BACAB','ACBBC']
six=['BA','AC','BAC','AAB','BAA','BBC']
remaining=[s for s in seen if s not in six]
num=lambda d,m,col='caught',q=10:int(D[d,m,q,'all'][col])
def gain(d,m,segment):
    return sum(int(D[d,'DU',10,'path_'+p]['caught'])-int(D[d,m,10,'path_'+p]['caught']) for p in segment)
for d in sources:
    for m in ['D','U','P','DU','DP']:
        for q in [5,10,20]:
            for col in ['new','persistent','caught','selected']:
                if q==10: assert sum(int(D[d,m,q,'path_'+p][col]) for p in seen)==num(d,m,col,q)
            assert num(d,m,'caught',q)==num(d,m,'new',q)+num(d,m,'persistent',q)
    print(d,[num(d,m) for m in ['D','U','DU']],[[gain(d,m,s) for s in [six,remaining]] for m in ['D','U']])
for r in follow:
    col={'E1':'caught','E2':'caught','E3':'new','E4':'persistent'}[r['endpoint']]
    d=r['source']
    assert abs((num(d,'DU',col)-num(d,r['comparator'],col))*1000/num(d,'D','requests')-float(r['mean']))<1e-10
mpl.rcParams.update({'pdf.fonttype':42,'font.size':9,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#6E7881','axes.labelcolor':'#182A38','text.color':'#182A38','xtick.color':'#374958','ytick.color':'#182A38','axes.linewidth':1.4,'xtick.major.width':1.4,'ytick.major.width':1.4,'lines.markeredgewidth':1.4,'xtick.labelsize':8,'ytick.labelsize':8.5})
blue='#005D8C'; orange='#B3460B'; ink='#142E44'; grey='#546576'
def save(fig,name):
    fig.savefig(out/name,bbox_inches='tight',pad_inches=.055,metadata={'CreationDate':None})
    plt.close(fig)
def interval(ax,y,x,a,b,color,sym):
    ax.plot([a,b],[y,y],color=color,lw=1.8,solid_capstyle='round',zorder=2)
    ax.plot(x,y,sym,ms=5,color=color,zorder=3)
def style(ax):
    ax.grid(axis='x',color='#DFE5E9',lw=1.4)
    ax.set_axisbelow(True)
    ax.tick_params(axis='y',length=0,pad=5)
fig,axs=plt.subplots(2,1,figsize=(5.65,3.55),height_ratios=[3,1],gridspec_kw={'hspace':.85,'left':.26,'right':.67,'bottom':.1,'top':.92})
for ax,items,lim,subtitle,cut in zip(axs,[['E1','E2','E3'],['E4']],[(-.2,6.7),(-.56,.2)],['a   Superiority','b   Noninferiority'],[0,-.5]):
    ax.set_title(subtitle,loc='left',fontsize=9.7,fontweight='bold',x=-.56,pad=7)
    ax.set(xlim=lim,ylim=(-.52,len(items)-.48))
    ax.set_yticks(range(len(items)),[{'E1':'Total vs D','E2':'Total vs U','E3':'New vs D','E4':'Persistent vs D'}[i] for i in items[::-1]])
    ax.axvline(cut,color='#262A2E',ls=(0,(3,2)),lw=1.4)
    if cut:ax.set_xticks([-.5,-.25,0,.2]);ax.axvline(0,color='#84909B',lw=1.4)
    else:ax.set_xticks([0,1,2,3,4,5,6])
    style(ax)
    for i,e in enumerate(items[::-1]):
        for d,shift,c,s in zip(sources,[.17,-.17],[blue,orange],['o','s']):
            r=next(z for z in follow if z['source']==d and z['endpoint']==e)
            x,a,b=[float(r[y]) for y in ['mean','lower','upper']]
            interval(ax,i+shift,x,a,b,c,s)
            ax.text(1.025,i+shift,f'{x:.3f}  [{a:.3f}, {b:.3f}]'.replace('-', '−'),ha='left',va='center',color=c,fontsize=8,transform=ax.get_yaxis_transform())
axs[0].text(1.025,1.06,'Gain [95% interval]',fontweight='bold',transform=axs[0].transAxes,fontsize=8)
axs[1].text(1.025,1.14,'●  COCO',color=blue,transform=axs[1].transAxes,fontsize=8)
axs[1].text(1.45,1.14,'■  Open Images',color=orange,transform=axs[1].transAxes,fontsize=8)
axs[1].set_xlabel('Additional failures per 1,000 requests',fontsize=8.5)
save(fig,'fig2_contrasts.pdf')
fig,axs=plt.subplots(1,2,figsize=(5.95,2.53),sharey=True)
fig.subplots_adjust(left=.14,right=.98,bottom=.22,top=.77,wspace=.22)
for ax,seg,ttl in zip(axs,[six,remaining],['a   Zero-change ties (6 paths)','b   Other 14 paths']):
    ax.set_title(ttl,loc='left',fontsize=9,fontweight='bold',pad=8)
    ax.set_xlim(-1.2,22.5);ax.set_xticks([0,5,10,15,20])
    style(ax)
    ax.axvline(0,color='#83919A',lw=1.4)
    for i,m in enumerate(['U','D']):
        for d,offset,col in zip(sources,[.167,-.167],[blue,orange]):
            delta=gain(d,m,seg)
            x=delta*1000/(len(seg)*num(d,'D','requests')/20)
            ax.barh(i+offset,x,.26,color=col)
            ax.text(max(x,0)+.45,i+offset,f'{x:.3f}'.rstrip('0').rstrip('.').replace('-','−'),va='center',fontsize=8,color=col)
    ax.set_yticks([0,1],['vs U','vs D']);ax.set_ylim(-.48,1.48)
fig.text(.56,.02,'Additional failures per 1,000 requests in each path set',ha='center',fontsize=8.4)
fig.text(.35,.95,'■  COCO',color=blue,fontsize=8.5);fig.text(.56,.95,'■  Open Images',color=orange,fontsize=8.5)
save(fig,'fig3_paths.pdf')
fig,axs=plt.subplots(1,2,figsize=(5.95,3.6),gridspec_kw={'width_ratios':[1,1.2]})
fig.subplots_adjust(left=.15,right=.97,bottom=.24,top=.86,wspace=.55)
for ax,metric,panels,cut,title,xlab,xlim in zip(axs,['brier','caught'],[['O','L'],['O','L','OP','LP']],[.005,5],['a   Brier loss reduction','b   Audit yield gain'],['Reduction in mean loss','Gain per 1,000 requests'],[(0,.079),(0,27)]):
    style(ax);ax.set_xlim(*xlim)
    labels=[]
    for d in sources:
        for p in panels:
            i=len(labels); labels.append(d+'  '+p.replace('P','′'))
            for slot,off,c,s in zip(['S','strong'],[-.165,.165],[blue,orange],['o','s']):
                row=next(z for z in main if z['dataset']==d and z['metric']==metric and z['panel']==p and z['comparator_slot']==slot)
                interval(ax,i+off,*[float(row[k]) for k in ['mean','lower','upper']],c,s)
    ax.set_yticks(range(len(labels)),labels)
    ax.set_ylim(len(labels)-.45,-.55)
    ax.axhline(len(panels)-.5,c='#B5C1CD',lw=1.4)
    ax.axvline(cut,c=ink,lw=1.4,ls='--')
    ax.set_title(title,loc='left',fontweight='bold',fontsize=9.4,pad=10)
    ax.set_xlabel(xlab,fontsize=8.4)
fig.text(.12,.04,'●  Start model S',color=blue,fontsize=8.5)
fig.text(.47,.04,'■  Selected recurrent comparator',color=orange,fontsize=8.5)
save(fig,'fig4_panels.pdf')

def export(name, rows):
    with (out/name).open("w", encoding="utf-8", newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

article=json.loads((results/"article.json").read_bytes())
assert article["status"]=="PASS"
table1=[]
table2=[]
by_path=[]
s10=[]
precision={}
for dataset in sources:
    result=article["sources"][dataset]
    policies=result["table_6"]["policies"]
    selected=num(dataset,"D","selected")
    for model in ("D","U","P","DU","DP"):
        item=D[dataset,model,10,"all"]
        table1.append({field:item[field] for field in ("dataset","method","selected","caught","new","persistent")})
    for model in ("D","DS","Dd0","DP","DU"):
        item=policies[model]
        table2.append(dict(dataset=dataset,method=model,failures=item["total"],groups=item["groups"]))
    for label,segment in [("six",six),("fourteen",remaining)]:
        for model in ("D","U"):
            diff=gain(dataset,model,segment)
            denom=len(segment)*num(dataset,"D","requests")//20
            by_path.append(dict(dataset=dataset,paths=label,comparator=model,net=diff,
                                requests=denom,gain_per_1000=1000*diff/denom))
    for path, item in result["table_13"].items():
        s10.append(dict(dataset=dataset,path=path,estimate_and_interval=item["printed"]))
    def difference(model):
        return (policies["DU"]["total"]-policies[model]["total"])*100/selected
    precision[dataset]={"checks":selected,"combined_pct":num(dataset,"DU")*100/selected,
                        "vs_count_pp":difference("D"),"vs_margin_pp":difference("U"),
                        "vs_start_tiebreaker_post_hoc_pp":difference("DS")}
    assert (policies["DU"]["total"]-policies["DS"]["total"])=={"COCO":465,"OI":86}[dataset]
    assert sum(gain(dataset,"D",seg) for seg in (six,remaining))==num(dataset,"DU")-num(dataset,"D")
export("table1.csv",table1)
export("table2.csv",table2)
# Keep the labels in the frozen evidence and publish the article labels alongside them.
article_labels = {"H12": "H1", "H13": "H2"}
export("figure2.csv", [dict(row, protocol_id=row["hypothesis"],
                             hypothesis=article_labels[row["hypothesis"]]) for row in follow])
export("figure3.csv",by_path)
export("figure4.csv", [{("protocol_id" if k == "hypothesis" else k): v for k, v in row.items()}
                        for row in main if row["verdict"] == "SUPPORTED"])
export("table_S10.csv",s10)
(out/"precision.json").write_text(json.dumps(precision,indent=2)+"\n",encoding="utf-8")
print("Verified the 24 initial and 8 independent contrasts. Exported Tables 1, 2, S10 and Figures 2-4.")


def component_tests():
    """Reconstruct the one-sided component tests from paired block differences."""
    import numpy as np
    from scipy.stats import t

    rows = []
    for study, contrasts, keys, unit in (
        ("followup", follow, ("source", "endpoint"), "block"),
        ("primary", [r for r in main if r["verdict"] != "DESCRIPTIVE_ONLY"],
         ("dataset", "panel", "metric", "comparator_slot", "method_id"), "block_id"),
    ):
        effects = readcsv(results / study / "block_effects.csv")
        for contrast in contrasts:
            block = [r for r in effects if all(r[k] == contrast[k] for k in keys)]
            n = int(contrast["blocks"])
            if len(block) != n or len({r[unit] for r in block}) != n:
                raise ValueError(f"Incomplete or duplicated paired blocks: {contrast}")
            x = np.array([float(r["effect"]) for r in block], dtype=np.float64)
            sd = x.std(ddof=1)
            if not np.isfinite(x).all() or not sd > 0:
                raise ValueError("A paired test requires finite data and positive variance.")
            mean, margin = x.mean(), float(contrast["margin"])
            se = sd / np.sqrt(n)
            statistic = (mean - margin) / se
            p = t.sf(statistic, n - 1)
            radius = t.ppf(0.975, n - 1) * se
            expected = [float(contrast[k]) for k in ("mean", "sd", "lower", "upper")]
            np.testing.assert_allclose([mean, sd, mean - radius, mean + radius],
                                       expected, rtol=0, atol=1e-10)
            if (p < 0.025) != (float(contrast["lower"]) > margin):
                raise ValueError("Component P value disagrees with the fixed lower bound.")
            rows.append(dict(
                study=study, protocol_id=contrast["hypothesis"],
                article_hypothesis=article_labels.get(contrast["hypothesis"], ""),
                source=contrast[keys[0]], panel_or_endpoint=contrast[keys[1]],
                outcome=contrast.get("measure", contrast.get("metric")),
                comparator=contrast.get("comparator", contrast.get("method_id")),
                blocks=n, df=n-1, mean=mean, sd=sd, margin=margin,
                t_statistic=statistic, raw_p_one_sided=p,
                lower_95=mean-radius, upper_95=mean+radius, zero_blocks=int((x == 0).sum())))
    if len(rows) != 32:
        raise ValueError("Expected 8 independent and 24 initial component tests.")
    return rows


export("table_S14.csv", component_tests())
print("Verified 32 one-sided component tests and exported Supplementary Table S14.")

