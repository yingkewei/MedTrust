"""Scientific aggregate figures. Existing Matplotlib only, no medical imagery."""
import argparse
import json
from pathlib import Path
import statistics as st


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();data=json.loads(a.input.read_text());a.out.mkdir(parents=True,exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
    colors=['#087e8b','#d1495b','#8367c7'];seeds=['42','20261201','20261202'];budgets=list(range(3,22,2))
    def save(fig,name):
        fig.savefig(a.out/(name+'.png'),bbox_inches='tight');fig.savefig(a.out/(name+'.svg'),bbox_inches='tight');plt.close(fig)
    s=data['sensitivity'];u=data['uncertainty']
    fig,axes=plt.subplots(1,3,figsize=(13,3.6),layout='constrained')
    for ax,key,label in zip(axes,['auroc','auprc_average_precision','aurc_tie_expected'],['AUROC ↑','Average precision ↑','Tie-expected AURC ↓']):
        for seed,color in zip(seeds,colors):
            vals=[s['cohorts']['validation'][seed]['budgets'][str(b)]['ranking'][key] for b in budgets]
            ax.plot(budgets,vals,'o-',color=color,label='seed '+seed,markersize=4)
        ax.axvline(11,color='#888888',linestyle='--',linewidth=1);ax.set(xticks=budgets,xlabel='Total candidates',ylabel=label);ax.grid(alpha=.15)
    axes[0].legend(fontsize=8);fig.suptitle('Reused validation30: exact offline subset replay (same images across seeds)')
    save(fig,'m5_1_budget_performance')
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for seed,color in zip(seeds,colors):
        vals=[]
        for b in budgets:
            vals.append(s['cohorts']['validation'][seed]['budgets'][str(b)]['mean_absolute_risk_drift_vs_F11'])
        axes[0].plot(budgets,vals,'o-',color=color,label='seed '+seed,markersize=4)
    stability=[u['cohorts']['validation']['budgets'][str(b)]['between_seed_rank_correlations'] for b in budgets]
    axes[1].errorbar(budgets,[st.mean(v) for v in stability],yerr=[st.stdev(v) for v in stability],fmt='o-',color='#087e8b',capsize=3)
    axes[0].set(xlabel='Total candidates',ylabel='Mean absolute raw VASE drift vs F11');axes[0].legend(fontsize=8)
    axes[1].set(xlabel='Total candidates',ylabel='Between-seed Spearman correlation',title='Mean ± SD of three seed pairs (not CI)')
    for ax in axes:ax.set_xticks(budgets);ax.grid(alpha=.15)
    fig.suptitle('Offline risk drift and seed stability: reused validation30')
    save(fig,'m5_1_budget_stability')
    fig,axes=plt.subplots(1,3,figsize=(13,3.6),layout='constrained')
    for ax,seed in zip(axes,seeds):
        for budget,color in zip((3,5,7,9,11),('#999999','#d1495b','#e09f3e','#8367c7','#087e8b')):
            curve=s['cohorts']['validation'][seed]['budgets'][str(budget)]['ranking']['risk_coverage_tie_expected']
            ax.plot([(i+1)/len(curve) for i in range(len(curve))],curve,label=f'F{budget}',color=color)
        ax.axhline(.2,color='black',linestyle=':',linewidth=1)
        ax.set(title='seed '+seed,xlabel='Hypothetical ranking coverage',ylabel='GREEN error-proxy risk',ylim=(0,1));ax.grid(alpha=.15)
    axes[0].legend(fontsize=8);fig.suptitle('Tie-expected risk–coverage; actual acceptance coverage remains zero')
    save(fig,'m5_1_risk_coverage')
    print('SCIENTIFIC_FIGURES_WRITTEN')


if __name__=='__main__':main()
