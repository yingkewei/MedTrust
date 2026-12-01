"""Official VASE AUROC/AUG semantics, using actual offline GREEN labels only."""
import argparse,json,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-dir',type=Path,required=True)
    p.add_argument('--green-results',type=Path,required=True)
    p.add_argument('--upstream',type=Path,default=Path('external/VASE'))
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from medtrust.upstream.vase import VaseSource
    green=json.loads(a.green_results.read_text(encoding='utf-8'))
    if green.get('simulated') is not False or green.get('test_type')!='real_green_offline_development':
        raise ValueError('Actual GREEN results are required; no rule-label substitution')
    rows=[]
    failures=[]
    warnings=[]
    for r in green.get('results',[]):
        if r['status'] not in ('passed','parse_warning'):
            failures.append(r['sample_id'])
            continue
        if r['status']=='parse_warning': warnings.append(r['sample_id'])
        pred=json.loads((a.baseline_dir/(r['sample_id']+'.json')).read_text(encoding='utf-8'))
        if pred['status']!='passed' or pred['simulated'] is not False: raise ValueError('Invalid baseline result')
        rows.append((r,pred))
    if not rows: raise ValueError('No valid real paired predictions/GREEN scores')
    greens=np.array([r['green_score'] for r,_ in rows],dtype=np.float64)
    labels=(greens<1.0).astype(np.int64)
    aug=VaseSource(a.upstream).metrics()['compute_aug']
    report={'test_type':'real_development_metrics','simulated':False,'requested':green['requested'],
            'valid_pairs':len(rows),'failed_green_ids':failures,'missing_predictions':green['missing_predictions'],
            'parse_warning_ids':warnings,'official_parser_zero_scores_retained':True,
            'error_positive_rule':'GREEN < 1.0','error_count':int(labels.sum()),'green_mean':float(greens.mean()),
            'AUG_definition':'101 coverage points; ascending risk; GREEN mean; zero at zero selected; trapezoid',
            'scope':'frozen train-image-disjoint development only; no final-test performance claim','methods':{}}
    for method in ('SE','VASE','RadFlag'):
        scores=np.array([pred['scores'][method] for _,pred in rows],dtype=np.float64)
        if not np.isfinite(scores).all(): raise ValueError('Nonfinite baseline score')
        risk=(scores-scores.min())/(scores.max()-scores.min()+1e-8)
        if method=='RadFlag': risk=1.0-risk
        report['methods'][method]={'auroc':float(roc_auc_score(labels,risk)) if len(set(labels))==2 else None,
                                   'auroc_na_reason':None if len(set(labels))==2 else 'only_one_error_class',
                                   'aug':float(aug(risk,greens)),
                                   'raw_direction':'higher_is_risk' if method!='RadFlag' else 'higher_is_confidence',
                                   'evaluation_direction':'higher_is_risk'}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(report,allow_nan=False))


if __name__=='__main__': main()
