"""Complete saved-prefix replay using the separately obtained real NLI rows."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.m3_1.analyze import DEV,EVIDENCE,read,replay,summarize,write
from medtrust.upstream.vase import VaseSource


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--supplement',type=Path,required=True)
    p.add_argument('--public-output',type=Path,required=True)
    p.add_argument('--private-output',type=Path,required=True)
    a=p.parse_args();new=read(a.supplement)
    assert new['status']=='passed' and new['simulated'] is False and new['failures']==[]
    assert len(new['completed'])==360
    old=read(ROOT/'outputs/m3/retrieved/outputs/m3/supplemental-nli.json')
    supplemental=dict(simulated=False,fingerprint=new['fingerprint'],relations=old['relations']+new['relations'])
    datasets={'development':(DEV/'baseline',DEV/'green.json'),
              'validation':(EVIDENCE/'validation/collection',EVIDENCE/'validation-green.json'),
              'reported_internal40_historical_only':(EVIDENCE/'R1/collection',EVIDENCE/'internal-test-green.json')}
    cluster=VaseSource(ROOT/'external/VASE').cluster_function();public={};private={}
    for name,(directory,gpath) in datasets.items():
        records=[read(f) for f in sorted(directory.glob('train-*.json'))]
        labels={r['sample_id']:int(r['green_score']<1) for r in read(gpath)['results']}
        rows,transitions,missing,equivalence=replay(records,labels,cluster,supplemental=supplemental)
        assert not missing,(name,missing)
        public[name]=summarize(rows,transitions,missing,equivalence)
        private[name]=dict(rows=rows,transitions=transitions,missing=missing)
    report=dict(schema='medtrust.m3.1.completed_replay.v1',simulated=False,complete_prefixes=360,
        new_real_nli_forward_calls=new['actual_forward_calls'],new_nli_forward_ms=sum(r['elapsed_ms'] for r in new['relations']),
        nli_model_fingerprint=new['fingerprint'],labels_used_only_for_historical_diagnostics=True,
        old_internal_for_rule_selection=False,online_generation_calls=0,online_latency='not_measured',cohorts=public,
        sampling_provenance='M2 development20 and M3 original validation/internal candidates all batch1 Stream; V2 batch5 is separately measured')
    write(a.public_output,report);write(a.private_output,private)
    print('COMPLETE_PREFIXES',360,'NEW_ACTUAL_NLI_FORWARDS',new['actual_forward_calls'])


if __name__=='__main__':main()
