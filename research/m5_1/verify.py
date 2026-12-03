"""Token/LP/perturbation and risk equality for matched online profiles only."""
from pathlib import Path
from research.m5_1.audit import read


def verify(directory):
    directory=Path(directory);run=read(directory/'run.json')
    if run['status']!='passed' or run['failures']:
        raise ValueError('Incomplete/failed GPU run')
    comparisons=0;score_comparisons=0;max_fixed=0.;maxlp=0.
    keys=('text','token_ids','logprobs','selected_all_token_logprobs','special_token_ids',
          'actual_seed','config_seed','sampling_key','perturbation_seed','image_sha256')
    for seed_dir in sorted(directory.glob('seed-*')):
        records={d.name:{p.stem:read(p) for p in d.glob('train-*.json')} for d in seed_dir.iterdir() if d.is_dir()}
        for name,items in records.items():
            for sid,r in items.items():
                if r['simulated'] is not False or r['status']!='passed':raise ValueError('Real passed record required')
                if r.get('answer_action')!='unverified':raise ValueError('Compute stop cannot accept an answer')
                full=records.get('F11_MATCH23',{}).get(sid)
                if full is None:continue
                if r['candidates']['p0']!=full['candidates']['p0']:raise ValueError('Primary drift across profiles')
                if name in ('F5','FORCE5','FORCE11','LITE5','LITE5_NOCACHE','F11_MATCH23'):
                    for cid,candidate in r['candidates'].items():
                        other=full['candidates'][cid]
                        if any(candidate[k]!=other[k] for k in keys):raise ValueError('Matched-profile candidate mismatch')
                        comparisons+=1
                    final=r['stages'][-1]
                    reference=full['stages'][-1] if r['generated_candidates']==11 else records.get('F5',{}).get(sid,{}).get('stages',[None])[-1]
                    if reference:
                        if final['semantic_ids']!=reference['semantic_ids'] or final['raw_risk']!=reference['raw_risk']:
                            raise ValueError('Same-budget cluster/score mismatch')
                        score_comparisons+=1
                for stage in r.get('stages',[]):
                    if stage['fixed_absolute_differences']:
                        max_fixed=max(max_fixed,*stage['fixed_absolute_differences'].values())
    if max_fixed>1e-6:raise ValueError('Preserved scoring tolerance exceeded')
    return dict(status='passed',simulated=False,candidate_comparisons_including_reference_self=comparisons,
                score_comparisons=score_comparisons,maximum_logprob_difference=maxlp,
                maximum_fixed_py_difference=max_fixed,cross_batch_token_equivalence_claimed=False)
