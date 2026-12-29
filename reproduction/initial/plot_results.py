"""Rebuild Figs. 3 and 4 using the newly generated CSV files."""
from pathlib import Path
import csv
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

parser=argparse.ArgumentParser()
parser.add_argument('--evidence',type=Path,required=True,help='Result directory written by reproduce.py')
parser.add_argument('--output',type=Path,required=True,help='Directory for the two vector plots')
args=parser.parse_args()
args.output.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'pdf.fonttype':42, 'font.family':'DejaVu Sans', 'font.size':7.3,
                     'axes.spines.top':False, 'axes.spines.right':False, 'axes.linewidth':.6,
                     'xtick.major.width':.55, 'ytick.major.width':.55,'xtick.major.size':2.5,
                     'ytick.major.size':2.5, 'axes.edgecolor':'#38434A','text.color':'#132535',
                     'xtick.color':'#263642','ytick.color':'#263642','axes.labelcolor':'#132535'})
blue,brick='#006ea8','#9c441a'
def read(file):
    with (args.evidence/file).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def save(fig,name):
    fig.savefig(args.output/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)

rows=read('stress_intervals.csv')
fig,ax=plt.subplots(figsize=(3.48,2.14))
fig.subplots_adjust(left=.28,right=.965,bottom=.23,top=.85)
ax.set_xlim(-16,24)
ax.set_ylim(-.55,3.6)
ax.axvline(0,color='#49565f',lw=.85)
ax.axhline(1.5,color='#d0d5dc',lw=.6)
ax.set_xticks([-10,0,10,20])
ax.grid(axis='x',linestyle=':',color='#c0cad0',lw=.6)
ax.set_yticks([3,2,1,0],['COCO vs. S','OI vs. S','COCO vs. D','OI vs. D'])
ax.tick_params(axis='y',length=0)
ax.spines['left'].set_visible(False)
for ep,label,m,color,off in [('persistent','Persistent','o',blue,.15),('new','New','s',brick,-.15)]:
    r=[next(t for t in rows if t['comparator']==c and t['dataset']==d and t['endpoint']==ep)
       for c in ('S','BIT_DIFF') for d in ('COCO','OI')]
    x,lo,hi=([float(t[k]) for t in r] for k in ('delta_per_1000','lower','upper'))
    ax.errorbar(x,np.arange(3,-1,-1)+off,xerr=[np.subtract(x,lo),np.subtract(hi,x)],
                fmt=m,ms=3.9,color=color,elinewidth=1.1,capsize=2,lw=0,label=label)
ax.set_xlabel('Additional failures per 1,000 requests',labelpad=2)
fig.legend(loc='upper center',ncol=2,frameon=False,handlelength=1.1,columnspacing=1.5)
save(fig,'audit_transition_intervals')

rows=read('reliability.csv')
fig,axes=plt.subplots(2,2,figsize=(3.48,3.34),sharex=True,sharey=True)
fig.subplots_adjust(left=.17,right=.975,bottom=.135,top=.85,wspace=.17,hspace=.32)
for ax,p,label in zip(axes.flat,('O','L','OP','LP'),('O','L','O′','L′')):
    ax.set_title(label,pad=2,weight='bold',fontsize=8)
    ax.plot([0,1],[0,1],color='#6b757f',linestyle=':',lw=1.15,label='Ideal')
    for d,name,marker,col,sty in [('COCO','COCO','o',blue,'-'),('OI','Open Images','s',brick,'--')]:
        g=[r for r in rows if r['method']=='U' and r['dataset']==d and r['panel']==p and int(r['n'])]
        ax.plot([float(r['mean_prediction']) for r in g],[float(r['event_rate']) for r in g],
                linestyle=sty,marker=marker,color=col,markerfacecolor='white' if d=='OI' else col,
                markersize=3.05,lw=1,label=name,markeredgewidth=.75)
    ax.set_xticks([0,.5,1],['0','0.5','1'])
    ax.set_yticks([0,.5,1],['0','0.5','1'])
    ax.set(xlim=(-.025,1.025),ylim=(-.025,1.025))
    ax.grid(linestyle=':',lw=.45,color='#ced7df')
fig.text(.535,.018,'Mean predicted probability',ha='center')
fig.text(.008,.495,'Observed failure rate',rotation='vertical',va='center')
axes[0,0].legend(loc='upper center',bbox_to_anchor=(.5,1),bbox_transform=fig.transFigure,
                 frameon=False,ncol=3,handlelength=1.55,columnspacing=1.05,handletextpad=.4)
save(fig,'audit_reliability')
