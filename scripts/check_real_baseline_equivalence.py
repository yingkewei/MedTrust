"""Compare saved real candidates against the pinned original score block."""
import argparse,ast,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-dir',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    import torch
    from medtrust.upstream.vase import VaseSource,assigned_name
    source=VaseSource(Path('external/VASE'))
    tree=source.trees['main_hall_det.py']
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main_pred_hallscore')
    body=next(n.body for n in ast.walk(fn) if isinstance(n,ast.For) and any(assigned_name(x)=='num_support_samples' for x in n.body))
    start=next(i for i,n in enumerate(body) if assigned_name(n)=='num_support_samples')
    end=next(i for i,n in enumerate(body) if assigned_name(n)=='ViSeEnt')
    omitted={'token_ids','scores','filtered_log_logits','token_ids_noisy','scores_noisy','filtered_log_logits_noisy'}
    block=[n for n in body[start:end+1] if assigned_name(n) not in omitted]
    checked=0; max_error=0.0
    for sample in json.loads(a.manifest.read_text())['samples']:
        data=json.loads((a.baseline_dir/(sample['sample_id']+'.json')).read_text())
        assert data['status']=='passed' and data['simulated'] is False
        def values(group): return [torch.tensor(v) for c in data['generation'][group]['chunks'] for v in c['token_logprobs']]
        ns=source.algorithms()
        ns.update(semantic_ids=data['semantic_ids'],num_samples=10,
                  filtered_log_logits=values('original'),filtered_log_logits_noisy=values('perturbed'))
        exec(compile(ast.Module(body=block,type_ignores=[]),'pinned_original_score_block','exec'),ns)
        for original,project in [('RadFlag','RadFlag'),('SeEnt','SE'),('ViSeEnt','VASE')]:
            error=abs(ns[original]-data['scores'][project]); max_error=max(max_error,error)
            assert error<1e-6,(sample['sample_id'],original,error)
        torch.testing.assert_close(ns['ViSeDist'],torch.tensor(data['scores']['vase_distribution']))
        checked+=1
    result={'status':'passed','simulated':False,'test_type':'real_saved_candidate_score_equivalence',
            'checked_samples':checked,'max_score_absolute_error':max_error,'upstream_commit':source.commit}
    a.output.write_text(json.dumps(result,indent=2)); print(json.dumps(result))


if __name__=='__main__': main()
