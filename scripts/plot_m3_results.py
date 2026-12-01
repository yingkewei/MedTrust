"""Static scientific figures from verified M3 aggregate results only."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--comparison',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    from medtrust.runtime_paths import configure_runtime
    configure_runtime(Path(__file__).resolve().parents[1])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    r=json.loads(a.comparison.read_text())
    if r['simulated'] is not False or set(r['conditions'])!={'B0','B1','B2','R0','R1','R2'}:
        raise ValueError('Complete actual six-condition aggregates required')
    a.output_dir.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for i,(name,m) in enumerate(r['conditions'].items()):
        curve=m['risk_coverage_curve']
        axes[0].plot([x['coverage'] for x in curve],[x['risk'] for x in curve],
            label=name,linestyle=('-','--','-.',':','--','-')[i],linewidth=1.7,alpha=.85)
    axes[0].set(xlabel='Coverage of underlying answers',ylabel='Cumulative GREEN proxy error rate',
        title='Risk-coverage curves (not clinical risk)',xlim=(0,1),ylim=(0,1))
    axes[0].legend(ncol=3,fontsize=9);axes[0].grid(alpha=.2)
    names=list(r['conditions']);values=[r['conditions'][n]['real_latency_mean_ms']/1000 for n in names]
    axes[1].bar(names,values,color=['#3978ad','#e28b32','#70a494','#8061a6','#b46c83','#547f8d'])
    axes[1].set(ylabel='Measured mean wall time (seconds)',title='Warmed online latency; loading excluded')
    for i,v in enumerate(values):axes[1].text(i,v,f'{v:.2f}',ha='center',va='bottom',fontsize=9)
    axes[1].set_ylim(0,max(values)*1.15);axes[1].grid(axis='y',alpha=.2)
    n=r['conditions']['B0']['n']
    fig.suptitle(f'M3 frozen internal image test: n={n}, one seed, GREEN proxy labels',fontsize=12)
    fig.savefig(a.output_dir/'m3-risk-and-latency.png',dpi=180)
    fig.savefig(a.output_dir/'m3-risk-and-latency.pdf')
    plt.close(fig)


if __name__=='__main__':main()
