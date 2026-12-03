"""Static figures from passed aggregate reports, never case answers/images."""
import argparse
import json
from pathlib import Path


def plot(metrics,review,destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    assert metrics['status']==review['status']=='passed'
    assert metrics['simulated'] is False and review['simulated'] is False
    destination.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
    names=['DIRECT','F11C','F21C','D2NC','D2C']
    colors=['#64748b','#0d9488','#2563eb','#d97706','#9333ea']
    x=list(range(len(names)));fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].bar([v-.19 for v in x],[review['methods'][n]['mean_inference_core_s'] for n in names],width=.38,label='Inference core',color=colors)
    axes[0].bar([v+.19 for v in x],[review['methods'][n]['mean_service_wall_s'] for n in names],width=.38,label='HTTP request wall',color=colors,alpha=.4,hatch='//')
    axes[0].set_xticks(x,names);axes[0].set_ylabel('Mean seconds / image');axes[0].legend(fontsize=8)
    axes[0].set_title('Real online measurements (one seed)')
    axes[1].bar(x,[metrics['methods'][n]['nli_forwards']/metrics['images'] for n in names],color=colors)
    axes[1].set_xticks(x,names);axes[1].set_ylabel('Actual NLI forwards / image');axes[1].set_title('NLI work is measured, not estimated')
    fig.suptitle(f"Official-test conservative groups: n={metrics['images']}, seed42; shared hardware")
    fig.tight_layout();fig.savefig(destination/'m4_confirmatory_cost.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for method,color in zip(names[1:],colors[1:]):
        item=metrics['methods'][method];cal=item['calibrated']
        if cal:
            curve=cal['tie_analysis']['expected_tie_rcc']
            axes[1].plot([r['coverage'] for r in curve],[r['risk'] for r in curve],label=method,color=color)
        raw=item.get('raw_single_budget')
        if raw:
            curve=raw['tie_analysis']['expected_tie_rcc']
            axes[0].plot([r['coverage'] for r in curve],[r['risk'] for r in curve],label=method,color=color)
    for column,key in ((0,'raw'),(1,'calibrated')):
        curve=metrics['methods']['SE'][key]['tie_analysis']['expected_tie_rcc']
        axes[column].plot([r['coverage'] for r in curve],[r['risk'] for r in curve],label='SE (F21C shared run)',color='#64748b',linestyle='--')
    for ax,title in zip(axes,('Raw fixed-budget ranking','Frozen validation-mapped ranking')):
        ax.axhline(metrics['error_proxy_count']/metrics['images'],color='#999999',linewidth=.8,linestyle=':')
        ax.set(xlim=(0,1),ylim=(0,1.03),xlabel='Hypothetical retained coverage',ylabel='GREEN proxy error fraction',title=title)
        ax.legend(fontsize=8)
    fig.suptitle('Risk-coverage: uniform expectation within score ties; actual acceptance remains separate')
    fig.tight_layout();fig.savefig(destination/'m4_confirmatory_rcc.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));selected=names[1:]
    at11=[metrics['methods'][n]['stopped_at11'] for n in selected]
    at21=[metrics['images']-v for v in at11]
    ax.bar(selected,at11,label='11 candidates',color='#0d9488');ax.bar(selected,at21,bottom=at11,label='21 candidates',color='#2563eb')
    ax.set(ylabel='Image groups',title='Actual online stop budgets (not an inferred speedup)');ax.legend()
    fig.tight_layout();fig.savefig(destination/'m4_confirmatory_budget.png');plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--metrics',type=Path,required=True);p.add_argument('--review',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();plot(json.loads(a.metrics.read_text()),json.loads(a.review.read_text()),a.output)
