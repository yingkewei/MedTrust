"""Scientific figures of actual online costs and risk tradeoffs, aggregate only."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();data=json.loads(a.input.read_text(encoding='utf-8'));methods=data['cohorts']['validation']['methods']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    order=['F5','F7','F9','F11_BATCH5','F11_MATCH23','LITE5'];labels=['F5','F7','F9','F11 batch5','F11 2+3','Lite5→11']
    colors=['#e09f3e','#8367c7','#087e8b','#222222','#777777','#d1495b'];markers=['o','^','v','s','P','D']
    styles={n:(label,color,marker) for n,label,color,marker in zip(order,labels,colors,markers) if n in methods}
    def save(fig,name):
        a.out.mkdir(parents=True,exist_ok=True)
        for ext in ('png','svg'):fig.savefig(a.out/(name+'.'+ext),dpi=180,bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
    for ax,key,title in zip(axes,('auroc','auprc_average_precision','aurc_tie_expected'),('AUROC ↑','Average precision ↑','Tie-expected AURC ↓')):
        for i,(name,(label,color,marker)) in enumerate(styles.items()):
            item=methods[name];x=item['cost']['mean_seconds'];y=item['ranking'][key]
            ax.scatter(x,y,color=color,marker=marker,s=55,zorder=3)
            ax.annotate(label,(x,y),xytext=(5,7 if i%2 else -13),textcoords='offset points',fontsize=8,color=color)
        ax.set(xlabel='Actual mean core latency (seconds)',ylabel=title);ax.grid(alpha=.15);ax.margins(x=.18,y=.22)
    fig.suptitle('Real online validation30, seed42: descriptive point estimates\nFixed raw risks; Lite frozen development-CDF ranks. Paired uncertainty is reported in tables.')
    save(fig,'m5_1_online_tradeoff')
    fig,axes=plt.subplots(1,2,figsize=(12,4.2),layout='constrained')
    all_order=['DIRECT',*styles];all_labels=['Direct',*[styles[n][0] for n in styles]]
    all_colors=['#bbbbbb',*[styles[n][1] for n in styles]]
    bars=axes[0].bar(range(len(all_order)),[methods[n]['cost']['mean_seconds'] for n in all_order],color=all_colors)
    axes[0].bar_label(bars,fmt='%.2f',padding=3,fontsize=8)
    axes[0].set_xticks(range(len(all_order)),all_labels,rotation=25,ha='right');axes[0].set(ylabel='Mean measured core seconds',title='Includes all samples and selected budgets')
    compared=[n for n in styles if n!='F11_BATCH5'];comp_labels=[styles[n][0] for n in compared]
    means=[methods[n]['relative_to_F11_batch5']['mean_saved_seconds'] for n in compared]
    intervals=[methods[n]['relative_to_F11_batch5']['saved_seconds_95'] for n in compared]
    axes[1].barh(range(len(compared)),means,color=[styles[n][1] for n in compared],alpha=.75)
    for i,(mean,bounds) in enumerate(zip(means,intervals)):
        axes[1].plot(bounds,[i,i],color='black',linewidth=1.3);axes[1].plot(bounds,[i,i],'|',color='black')
    axes[1].axvline(0,color='black',linewidth=.8);axes[1].set_yticks(range(len(compared)),comp_labels)
    axes[1].set(xlabel='Paired mean seconds saved vs original F11',title='95% image bootstrap, 2000 draws; shared hardware')
    fig.suptitle('Actual online costs: reused validation30, seed42; load/warmup/HTTP/GREEN excluded')
    save(fig,'m5_1_online_cost')
    print('ONLINE_SCIENTIFIC_FIGURES_WRITTEN')


if __name__=='__main__':main()
