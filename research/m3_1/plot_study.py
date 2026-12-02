"""Plot preserved real study aggregates, with fitting-data limitations visible."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();data=json.loads(a.input.read_text())
    assert data['status']=='passed' and data['simulated'] is False
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    methods=['F11C','F21C','probe_js0.02_d0.0_s0.0','simple_r0.5_s0.8']
    labels=['F11C','F21C','D2C probe','D2NC no probe']
    colors=['#4477AA','#EEAA33','#228833','#CC6677']
    fig,(left,right)=plt.subplots(1,2,figsize=(11,4.8))
    for offset,name,color,label in [(-.18,methods[2],colors[2],labels[2]),(.18,methods[3],colors[3],labels[3])]:
        values=[data['methods'][name]['validation'][str(seed)]['budget']['max_absolute_full_risk_delta'] for seed in data['seeds']]
        left.bar([i+offset for i in range(3)],values,width=.34,label=label,color=color)
    left.axhline(.1,color='#555555',linestyle='--',label='Development screen (max drift)')
    left.set_xticks(range(3),[str(s) for s in data['seeds']]);left.set_xlabel('Generation seed')
    left.set_ylim(0,1.02);left.set_ylabel('Max |VASE at11 - VASE at21| among stops')
    left.set_title('Early stability can miss later risk drift');left.legend(fontsize=8)
    for name,label,color in zip(methods,labels,colors):
        curve=data['methods'][name]['validation']['42']['calibrated_ties']['expected_tie_rcc']
        right.plot([r['coverage'] for r in curve],[r['risk'] for r in curve],label=label,color=color)
    right.axhline(.2,color='#555555',linestyle='--',label='Original proxy-error target')
    right.set(xlim=(0,1),ylim=(0,1),xlabel='Descriptive coverage',ylabel='Expected GREEN proxy error rate')
    right.set_title('Seed42: PAV fitted on these same30 images');right.legend(fontsize=8,loc='upper left')
    fig.suptitle('M3.1 development-selected rules: validation research diagnostics',fontsize=12)
    fig.text(.5,.015,'Random tie order expectation; no accepted cutoff. No independent test or medical correctness claim.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.04,1,.94));a.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.output,dpi=180);plt.close(fig)
    print('WROTE_STUDY_DIAGNOSTIC',a.output.name)


if __name__=='__main__':main()
