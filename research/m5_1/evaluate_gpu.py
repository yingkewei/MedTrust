"""Offline analysis of completed real GPU records, labels never enter inference."""
import argparse
from collections import Counter
from pathlib import Path
import random
import statistics as st
import sys

SOURCE=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(SOURCE),str(SOURCE/'src')]
from research.m5_1.audit import read,write,sha
from research.m5_1.replay import ranking,describe
from research.m5_1.routing import harmonize,calibrate_validation,adjacent_fixed_control
from research.m5_1.uncertainty import compact_metrics,interval
from medtrust.upstream.vase import VaseSource


def paired_bootstrap(records,reference,repeats=2000):
    ids=sorted(records)
    if set(ids)!=set(reference):raise ValueError('Unpaired online methods')
    rng=random.Random(20261203);seconds=[];reductions=[];metric_deltas={k:[] for k in ('auroc','ap','aurc')}
    for _ in range(repeats):
        draw=[rng.choice(ids) for _ in ids]
        a=st.mean(records[s]['elapsed_ms'] for s in draw);b=st.mean(reference[s]['elapsed_ms'] for s in draw)
        seconds.append((b-a)/1000);reductions.append(1-a/b)
        if all(records[s].get('ranking_score') is not None for s in draw):
            m=compact_metrics([(records[s]['ranking_score'],records[s]['error_proxy']) for s in draw])
            r=compact_metrics([(reference[s]['ranking_score'],reference[s]['error_proxy']) for s in draw])
            if m['auroc'] is not None:
                for key in metric_deltas:metric_deltas[key].append(m[key]-r[key])
    return dict(mean_saved_seconds=st.mean((reference[s]['elapsed_ms']-records[s]['elapsed_ms'])/1000 for s in ids),
        saved_seconds_95=interval(seconds),latency_reduction_95=interval(reductions),
        ranking_delta_95={k:interval(v) for k,v in metric_deltas.items()},
        valid_ranking_bootstrap_draws={k:len(v) for k,v in metric_deltas.items()},replicates=repeats,seed=20261203)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--study-root',type=Path,required=True)
    p.add_argument('--upstream',type=Path,required=True)
    a=p.parse_args();base=a.root/'outputs/m5_1'
    policy=read(base/'routing-r01/selection.json');maps={int(k):v for k,v in policy['calibration_maps']['42'].items()}
    labeldata=read(a.study_root/'green-r01/labels.json')
    labels={(r['cohort'],r['seed'],r['sample_id']):r for r in labeldata['results']}
    aug=VaseSource(a.upstream).metrics()['compute_aug'];report=dict(schema='medtrust.m5.1.gpu_results.v1',simulated=False,
        status='complete',cohorts={},labels_sha256=sha(a.study_root/'green-r01/labels.json'),
        caveats=['Performance matrix seed42 only; other seeds have six-image engineering pilots.',
            'Repeated development/validation evidence; not independent confirmation.',
            'Shared GPU server; paired intervals do not establish isolated hardware causality.',
            'Core timing excludes HTTP, load, warmup, audit writes and GREEN.'])
    historical_primary_checks=historical_primary_exact=historical_fixed_checks=historical_fixed_exact=historical_fixed_scores_exact=0
    for cohort in ('development','validation'):
        directory=base/f'online-{cohort}-r01'
        if not directory.exists() or read(directory/'run.json')['status']!='passed':
            report['status']='incomplete';continue
        methods={}
        for folder in sorted((directory/'seed-42').iterdir()):
            if not folder.is_dir():continue
            records={p.stem:read(p) for p in sorted(folder.glob('train-*.json'))}
            for sid,row in records.items():
                historical=read(a.study_root/f'collection-{cohort}/seed-42/D2C_FORCE21'/(sid+'.json'))
                # Main response sampling is profile independent. Otherwise GREEN must rerun.
                old_primary=historical['candidates']['p0'];primary=row['candidates']['p0']
                if (row['primary_answer']!=historical['primary_answer'] or primary['image_sha256']!=old_primary['image_sha256']
                        or row['image_bytes_sha256']!=historical['image_bytes_sha256']):
                    raise ValueError('New primary input differs; cannot reuse GREEN label')
                historical_primary_checks+=1;historical_primary_exact+=primary==old_primary
                if folder.name=='F11_BATCH5':
                    for cid,candidate in row['candidates'].items():
                        historical_fixed_checks+=1;historical_fixed_exact+=candidate==historical['candidates'][cid]
                    saved=next(s for s in historical['stages'] if s['candidate_ids']==row['stages'][-1]['candidate_ids'])
                    historical_fixed_scores_exact+=(saved['semantic_ids']==row['stages'][-1]['semantic_ids'] and saved['raw_risk']==row['stages'][-1]['raw_risk'])
                label=labels[cohort,42,sid]
                row.update(error_proxy=label['error_proxy'],green_score=label['green_score'],sample_id=sid)
                if row['stages']:
                    final=row['stages'][-1];budget=row['generated_candidates']
                    row.update(raw_risk=final['raw_risk'],budget=budget,stop_budget=budget,
                        unharmonized_raw_risk=final['raw_risk'],ranking_score=harmonize(final['raw_risk'],maps[budget]) if folder.name.startswith('LITE') else final['raw_risk'])
                else:row['ranking_score']=None
            methods[folder.name]=records
        reference=methods['F11_BATCH5'];summary={}
        for name,records in methods.items():
            rows=list(records.values());times=sorted(r['elapsed_ms']/1000 for r in rows)
            scored=[dict(r,raw_risk=r['ranking_score']) for r in rows if r['ranking_score'] is not None]
            metrics=ranking(scored,aug) if scored else None
            cost=dict(n=len(rows),mean_seconds=st.mean(times),median_seconds=st.median(times),p90_seconds=times[int(.9*(len(times)-1))],
                mean_candidates=st.mean(r['generated_candidates'] for r in rows),total_candidates=sum(r['generated_candidates'] for r in rows),
                generate_calls=sum(r['telemetry']['completed_generate_calls'] for r in rows),
                nli_actual_forward=sum(r['nli_actual_calls'] for r in rows),
                stop_histogram=dict(Counter(r['generated_candidates'] for r in rows)),
                cache_requests=sum((r.get('cache') or {}).get('requests',0) for r in rows),
                cache_hits=sum((r.get('cache') or {}).get('hits',0) for r in rows),
                clustering_passes=sum(len(r['stages']) for r in rows),
                model_peak_allocated_mib=max(r['telemetry']['peak_allocated_mib'] for r in rows),
                model_peak_reserved_mib=max(r['telemetry']['peak_reserved_mib'] for r in rows),
                nli_peak_allocated_mib=max((r['nli_peak_allocated_mib'] for r in rows if r['nli_peak_allocated_mib'] is not None),default=None),
                nli_peak_reserved_mib=max((r['nli_peak_reserved_mib'] for r in rows if r['nli_peak_reserved_mib'] is not None),default=None),
                mean_generation_seconds=st.mean(r['telemetry']['generation_ms']/1000 for r in rows),
                mean_prepare_seconds=st.mean(r['telemetry']['prepare_ms']/1000 for r in rows),
                mean_perturbation_seconds=st.mean(r['telemetry']['perturbation_ms']/1000 for r in rows),
                mean_nli_features_seconds=st.mean(sum(s['nli_and_features_ms'] for s in r['stages'])/1000 for r in rows),
                mean_fixed_scoring_seconds=st.mean(sum(s['fixed_scoring_ms'] for s in r['stages'])/1000 for r in rows))
            chunks=[ch for r in rows for call in r['telemetry']['generation_calls'] if call['status']=='passed' for ch in call['generation']['chunks']]
            cost.update(effective_output_tokens=sum(len(v) for r in rows for v in (c['logprobs'] for c in r['candidates'].values())),
                output_token_slots_including_padding=sum(len(v) for ch in chunks for v in ch['token_ids']),
                observed_decode_steps=sum(len(ch['token_ids'][0]) for ch in chunks),
                mean_chunk_preprocessing_seconds=sum(ch['preprocessing_ms'] for ch in chunks)/len(rows)/1000,
                mean_generate_and_score_seconds=sum(ch['generate_and_score_ms'] for ch in chunks)/len(rows)/1000)
            relative=paired_bootstrap(records,reference)
            relative['mean_latency_reduction']=1-cost['mean_seconds']/st.mean(r['elapsed_ms']/1000 for r in reference.values())
            relative['mean_candidate_reduction']=1-cost['mean_candidates']/11
            summary[name]=dict(cost=cost,ranking=metrics,relative_to_F11_batch5=relative,
                ranking_source='development-only budget CDF of float64 risk' if name.startswith('LITE') else 'single-budget float64 raw VASE' if metrics else 'no primary risk score',
                raw_score_distribution=describe([r['raw_risk'] for r in rows if r['ranking_score'] is not None]),
                development_cdf_boundary_fraction=st.mean(harmonize(r['raw_risk'],maps[r['budget']]) in (0.,1.) for r in rows if r['ranking_score'] is not None) if metrics else None,
                raw_ranking_by_stop_budget={str(b):ranking([dict(r,raw_risk=r['unharmonized_raw_risk']) for r in rows if r.get('budget')==b],aug) for b in sorted({r['budget'] for r in rows if r.get('budget')})},
                live_answer_action='unverified',strict_policy_requirement='refuse_without_valid_acceptance_threshold; no M5 UI integration')
            if scored and cohort=='validation':summary[name]['pav']=calibrate_validation(scored,42,name,aug)
        if 'LITE5' in methods:
            lite=methods['LITE5'];total=sum(r['generated_candidates'] for r in lite.values())
            # Random allocations use actual online fixed candidates and real measured per-image costs.
            rng=random.Random(20261203);ids=sorted(lite);stops=sum(r['generated_candidates']==5 for r in lite.values())
            metrics=[];random_times=[];adjacent=[];adjacent_times=[]
            low=max(b for b in (5,7,9,11) if b<=total/len(ids));high=min(b for b in (5,7,9,11) if b>=total/len(ids))
            n_high=0 if high==low else round((total-low*len(ids))/(high-low))
            def fixed_name(b):return 'F11_BATCH5' if b==11 else f'F{b}'
            for _ in range(200):
                stop_ids=set(rng.sample(ids,stops));high_ids=set(rng.sample(ids,n_high));random_rows=[];fixed_rows=[];rt=[];ft=[]
                for sid in ids:
                    record=methods['F5' if sid in stop_ids else 'F11_MATCH23'][sid]
                    b=record['generated_candidates'];random_rows.append(dict(record,raw_risk=harmonize(record['raw_risk'],maps[b])));rt.append(record['elapsed_ms']/1000)
                    b=high if sid in high_ids else low;record=methods[fixed_name(b)][sid]
                    fixed_rows.append(dict(record,raw_risk=harmonize(record['raw_risk'],maps[b])));ft.append(record['elapsed_ms']/1000)
                metrics.append(ranking(random_rows,aug));adjacent.append(ranking(fixed_rows,aug));random_times.append(st.mean(rt));adjacent_times.append(st.mean(ft))
            report['cohorts'][cohort]=dict(methods=summary,random_allocation_same_candidate_budget={
                'ranking':{k:describe([m[k] for m in metrics]) for k in ('auroc','auprc_average_precision','aurc_tie_expected')},
                'measured_fixed_path_mean_seconds':describe(random_times),
                'timing_limit':'Fixed11 single clustering omits dynamic preliminary clustering; allocation timing diagnostic only.'},
                adjacent_fixed_same_candidate_budget=dict(low=low,high=high,n_high=n_high,
                    ranking={k:describe([m[k] for m in adjacent]) for k in ('auroc','auprc_average_precision','aurc_tie_expected')},
                    measured_fixed_path_mean_seconds=describe(adjacent_times)))
            target=summary['LITE5']['cost']['mean_seconds']
            fixed_costs=sorted((summary[name]['cost']['mean_seconds'],name) for name in ('F5','F7','F9','F11_BATCH5'))
            lower=[item for item in fixed_costs if item[0]<=target];upper=[item for item in fixed_costs if item[0]>=target]
            if lower and upper:
                lo,hi=lower[-1],upper[0];probability=0. if hi[0]==lo[0] else (target-lo[0])/(hi[0]-lo[0])
                scored=[];costs=[];candidate_counts=[];rng=random.Random(20261204)
                for _ in range(200):
                    chosen=[];seconds=[];budgets=[]
                    for sid in ids:
                        name=hi[1] if rng.random()<probability else lo[1];row=methods[name][sid];b=row['generated_candidates']
                        chosen.append(dict(row,raw_risk=harmonize(row['raw_risk'],maps[b])));seconds.append(row['elapsed_ms']/1000);budgets.append(b)
                    scored.append(ranking(chosen,aug));costs.append(st.mean(seconds));candidate_counts.append(st.mean(budgets))
                report['cohorts'][cohort]['expected_latency_matched_fixed_mixture']=dict(low_method=lo[1],high_method=hi[1],
                    high_probability=probability,target_observed_Lite_seconds=target,expected_fixed_seconds=(1-probability)*lo[0]+probability*hi[0],
                    simulated_mean_seconds=describe(costs),simulated_mean_candidates=describe(candidate_counts),
                    ranking={k:describe([m[k] for m in scored]) for k in ('auroc','auprc_average_precision','aurc_tie_expected')},
                    interpretation='Offline label-blind random fixed-budget mixture matched in expected measured seconds on this reused cohort. Actual fixed-run timings are reused; this is not another online experiment or independent confirmation.')
            else:report['cohorts'][cohort]['expected_latency_matched_fixed_mixture']=None
        else:report['cohorts'][cohort]=dict(methods=summary)
    for name in ('pilot-verification','pilot-other-seeds-verification','online-development-verification','online-validation-verification'):
        path=base/(name+'.json')
        if path.exists():report[name]=read(path)
    report['pilots']={}
    for name in ('pilot-r01','pilot-other-seeds-r01'):
        directory=base/name
        if not directory.exists():continue
        state=read(directory/'run.json')
        pilot=dict(status=state['status'],completed=state['completed'],failures=state['failures'],seeds={})
        for seed in state['seeds']:
            pilot['seeds'][str(seed)]={}
            for method in state['methods']:
                rows=[read(p) for p in (directory/f'seed-{seed}'/method).glob('train-*.json')]
                if not rows or any(r['status']!='passed' for r in rows):continue
                pilot['seeds'][str(seed)][method]=dict(n=len(rows),mean_seconds=st.mean(r['elapsed_ms']/1000 for r in rows),
                    median_seconds=st.median(r['elapsed_ms']/1000 for r in rows),mean_candidates=st.mean(r['generated_candidates'] for r in rows),
                    generate_calls=sum(r['telemetry']['completed_generate_calls'] for r in rows),nli_forward=sum(r['nli_actual_calls'] for r in rows),
                    actual_budget_histogram=dict(Counter(r['generated_candidates'] for r in rows)))
        report['pilots'][name]=pilot
    report['historical_baseline_reproducibility']=dict(primary_record_checks=historical_primary_checks,
        exact_primary_token_LP_seed_image_records=historical_primary_exact,
        original_F11_candidate_checks=historical_fixed_checks,exact_original_F11_candidates=historical_fixed_exact,
        exact_original_F11_cluster_risk_samples=historical_fixed_scores_exact,
        GREEN_reuse='same frozen input identity, actual primary text and prepared image; token/LP identity recorded separately')
    report['offline_fixed_float32_audit']=audit_offline_float32(base,a.study_root,a.upstream,aug)
    write(a.out,report);print('GPU_AGGREGATE',report['status'])


def audit_offline_float32(base,study,upstream,aug):
    """CPU re-score saved subsets with untouched fixed.py, including tie effects."""
    import torch
    from medtrust.scoring.fixed import score_candidates
    torch.set_num_threads(1)
    library=VaseSource(upstream).algorithms()
    rows=read(base/'offline-r01/subset-rows-private.json');pool={};out=[];maximum=0.
    for row in rows:
        key=(row['cohort'],row['seed'],row['sample_id'])
        if key not in pool:pool[key]=read(study/f"collection-{key[0]}"/f"seed-{key[1]}"/'D2C_FORCE21'/(key[2]+'.json'))['candidates']
        candidates=pool[key];ids=row['candidate_ids'];n=(row['budget']-1)//2
        fixed=score_candidates(row['semantic_ids'],[torch.tensor(candidates[c]['logprobs']) for c in ids[1:n+1]],
            [torch.tensor(candidates[c]['logprobs']) for c in ids[n+1:]],library)
        maximum=max(maximum,abs(fixed['VASE']-row['VASE']),abs(fixed['SE']-row['SE']))
        out.append(dict(cohort=key[0],seed=key[1],sample_id=key[2],budget=row['budget'],
            green_score=row['green_score'],error_proxy=row['error_proxy'],raw_risk=fixed['VASE'],SE=fixed['SE']))
    if maximum>1e-6:raise ValueError('Offline fixed.py mathematical equivalence failed')
    cohorts={};changed=0
    for cohort in ('development','validation'):
        cohorts[cohort]={}
        for seed in (42,20261201,20261202):
            budgets={}
            for budget in range(3,22,2):
                original=[r for r in rows if r['cohort']==cohort and r['seed']==seed and r['budget']==budget]
                fixed=[r for r in out if r['cohort']==cohort and r['seed']==seed and r['budget']==budget]
                f=ranking(fixed,aug);o=ranking(original,aug)
                delta={key:f[key]-o[key] for key in ('auroc','auprc_average_precision','aurc_tie_expected')}
                changed+=any(abs(v)>1e-12 for v in delta.values())
                budgets[str(budget)]=dict(untouched_fixed_float32=f,metric_delta_vs_float64=delta)
            cohorts[cohort][str(seed)]=budgets
    write(base/'fixed-float32-rows-private.json',out)
    return dict(status='passed',subsets=len(out),maximum_absolute_score_difference=maximum,
        budget_cohort_seed_cells_with_ranking_changes=changed,cohorts=cohorts,
        caution='Numerical score tolerance does not imply identical ties or ranking. Primary exploratory float64 orchestration and untouched float32 scores are both retained; no GPU latency inferred.')


if __name__=='__main__':main()
