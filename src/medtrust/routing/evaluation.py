"""Comparable calibrated risks only; offline metrics never imply online speed."""
import math


def evaluate_risks(records, accepted_ids):
    if not records or len({r['sample_id'] for r in records})!=len(records): raise ValueError('Unique evaluated images required')
    if any(type(r['error']) is not int or r['error'] not in (0,1) or not math.isfinite(r['risk']) for r in records):
        raise ValueError('Comparable finite risks and binary proxy labels required')
    positives=[r['risk'] for r in records if r['error']]
    negatives=[r['risk'] for r in records if not r['error']]
    auroc=sum((a>b)+0.5*(a==b) for a in positives for b in negatives)/(len(positives)*len(negatives)) if positives and negatives else None
    ap=None
    if positives and negatives:
        tp=total=0; ap=0.0
        for value in sorted({r['risk'] for r in records},reverse=True):
            group=[r for r in records if r['risk']==value]
            new=sum(r['error'] for r in group); tp+=new; total+=len(group)
            ap+=(new/len(positives))*(tp/total)
    cumulative=0; curve=[]
    for k,r in enumerate(sorted(records,key=lambda r:(r['risk'],r['sample_id'])),1):
        cumulative+=r['error']
        curve.append({'coverage':k/len(records),'risk':cumulative/k})
    accepted=[r for r in records if r['sample_id'] in accepted_ids]
    if not set(accepted_ids)<={r['sample_id'] for r in records}: raise ValueError('Unknown acceptance ID')
    return {'auroc':auroc,'auprc_average_precision':ap,'aurc_discrete_mean':sum(r['risk'] for r in curve)/len(curve),
            'risk_coverage_curve':curve,'coverage':len(accepted)/len(records),
            'accepted_error_rate':sum(r['error'] for r in accepted)/len(accepted) if accepted else None,
            'n':len(records),'error_positive_count':len(positives),'single_class':not positives or not negatives}
