"""Binned raw-score CDFs from public aggregate counts; no raw sample inputs."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();d=json.loads(a.input.read_text())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    for ax,key in zip(axes,('VASE','SE')):
        for budget,color,style in zip((3,5,7,9,11,21),('#888888','#d1495b','#e09f3e','#8367c7','#087e8b','#222222'),(':','--','-.',':','-','--')):
            hist=d['pooled_validation_score_histograms'][str(budget)][key];cumulative=[0.];n=sum(hist['counts'])
            for count in hist['counts']:cumulative.append(cumulative[-1]+count/n)
            ax.step(hist['edges'],cumulative,where='post',label=f'F{budget}',color=color,linestyle=style)
        ax.set(xlabel='Raw '+key,ylabel='Binned cumulative fraction',ylim=(0,1.02));ax.grid(alpha=.15)
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(fontsize=8);fig.suptitle('Score distributions: validation30 × 3 repeated seeds (not 90 independent images)')
    a.out.mkdir(parents=True,exist_ok=True)
    for ext in ('png','svg'):fig.savefig(a.out/('m5_1_score_distributions.'+ext),dpi=180,bbox_inches='tight')
    print('SCORE_DISTRIBUTION_FIGURE_WRITTEN')


if __name__=='__main__':main()
