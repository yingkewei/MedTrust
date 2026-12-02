"""Descriptive paired probe overhead on saved REAL online cases, no inference."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics as st


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run=json.loads((a.run_dir/'run.json').read_text())
    assert run['status']=='passed' and run['completed']==120 and run['failures']==0 and run['seeds']==[42]
    groups={};hashes=[];rows={}
    for name in ('D2C','D2NC'):
        rows[name]={}
        for path in sorted((a.run_dir/'seed-42'/name).glob('train-*.json')):
            data=path.read_bytes();r=json.loads(data)
            assert r['status']=='passed' and r['simulated'] is False
            rows[name][r['sample_id']]=r
            hashes.append([name,r['sample_id'],hashlib.sha256(data).hexdigest()])
    assert set(rows['D2C'])==set(rows['D2NC']) and len(rows['D2C'])==30
    for sid,r in rows['D2C'].items():
        other=rows['D2NC'][sid];n=r['generated_candidates'];m=other['generated_candidates']
        name=f'same{n}' if n==m else 'different_budget'
        groups.setdefault(name,[]).append((r,other))
    output=dict(status='passed',simulated=False,independent_test=False,
        source_run_sha256=hashlib.sha256((a.run_dir/'run.json').read_bytes()).hexdigest(),
        case_hash_chain=hashlib.sha256(json.dumps(sorted(hashes),separators=(',',':')).encode()).hexdigest(),
        contributing_records=len(hashes),unit='image',seed=42,groups={},
        interpretation='Posthoc descriptive grouping by actual route; not randomized causal isolation or medical efficacy.')
    for name,pairs in groups.items():
        output['groups'][name]=dict(n=len(pairs),
            mean_probe_minus_noprobe_s=st.mean((x['elapsed_ms']-y['elapsed_ms'])/1000 for x,y in pairs),
            probe_minus_noprobe_nli=sum(x['nli_actual_calls']-y['nli_actual_calls'] for x,y in pairs))
    a.output.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print(json.dumps(output))


if __name__=='__main__':main()
