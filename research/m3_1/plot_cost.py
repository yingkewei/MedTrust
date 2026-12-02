"""Plot actual measured cost components; never turn replay budgets into speed."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--title',required=True)
    a=p.parse_args();data=json.loads(a.input.read_text(encoding='utf-8'))
    if data.get('simulated') is not False or data.get('status')!='passed':raise ValueError('Verified real cost report required')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=[n for n in ('F11C','F21','F21C','D2C','D2NC') if n in data['costs']]
    costs=data['costs'];x=list(range(len(names)))
    gen=[costs[n]['mean_generation_s'] for n in names]
    perturb=[costs[n]['mean_perturbation_s'] for n in names]
    nli=[costs[n]['mean_total_nli_s'] for n in names]
    other=[max(0,costs[n]['mean_e2e_s']-g-p-r) for n,g,p,r in zip(names,gen,perturb,nli)]
    fig,(left,right)=plt.subplots(1,2,figsize=(11,4.7),gridspec_kw={'width_ratios':[1.6,1]})
    bottom=[0.]*len(names)
    for values,label,color in [(gen,'Generation + token probabilities','#4477AA'),(perturb,'Image perturbation','#66CCEE'),(nli,'All NLI (probe included)','#EEAA33'),(other,'I/O, scoring, routing','#999999')]:
        left.bar(x,values,bottom=bottom,label=label,color=color)
        bottom=[a+b for a,b in zip(bottom,values)]
    left.set_xticks(x,names);left.set_ylabel('Measured seconds / image');left.set_ylim(0,max(bottom)*1.24)
    for i,total in enumerate(bottom):left.text(i,total+.3,f'{total:.2f}',ha='center',fontsize=9)
    left.legend(fontsize=8,loc='upper left',bbox_to_anchor=(0,1.33),ncol=2)
    left.set_title('Real end-to-end cost components')
    counts=[costs[n]['candidates']/costs[n]['n'] for n in names]
    right.bar(x,counts,color=['#4477AA' if n.startswith('F') else '#228833' for n in names])
    right.set_xticks(x,names,rotation=25);right.set_ylim(0,24);right.set_ylabel('Generated candidates / image')
    right.set_title('Candidate count is not latency')
    for i,count in enumerate(counts):right.text(i,count+.3,f'{count:.2f}',ha='center',fontsize=9)
    fig.suptitle(a.title,fontsize=12)
    fig.text(.5,.015,'Observed shared-GPU timing; evaluator and warmup excluded. No independent medical efficacy claim.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.04,1,.90));a.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.output,dpi=180);plt.close(fig)
    print('WROTE_REAL_COST_FIGURE',a.output.name)


if __name__=='__main__':main()
