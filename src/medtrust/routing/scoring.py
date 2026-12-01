"""RA-VASE stage features; stable float64 orchestration, separately validated.

The fixed M2 torch implementation is untouched. The length-normalized weighting
and amplified softmax follow the pinned VASE operations; no raw-logit substitution.
"""
import math


def _distribution(logprobs, ids):
    means=[]
    for values in logprobs:
        if not values or not all(math.isfinite(v) and v<=0 for v in values): raise ValueError('Invalid effective token logprobs')
        means.append(sum(values)/len(values))
    peak=max(means)
    weights=[math.exp(x-peak) for x in means]
    denominator=sum(weights)
    return {k:sum(w for w,i in zip(weights,ids) if i==k)/denominator for k in sorted(set(ids))}


def _entropy(distribution):
    return -sum(p*math.log(p) for p in distribution if p>0)


def stage_features(ids, original, perturbed):
    n,m=len(original),len(perturbed)
    if not n or len(ids)!=1+n+m or ids[0]!=0: raise ValueError('Invalid ordered stage candidates')
    distribution=_distribution(original,ids[1:1+n])
    se=_entropy(distribution.values())
    support=ids[1:1+n].count(0)/n
    result={'SE':se,'support':support,'mean_token_logprob':sum(sum(x)/len(x) for x in original)/n,
            'mean_effective_length':sum(map(len,original))/n,'n_original':n,'n_perturbed':m,
            'VASE':None,'normalized_SE':se/math.log(n) if n>1 else 0.0}
    if m:
        noisy=_distribution(perturbed,ids[1+n:])
        vector=[2*distribution.get(k,0)-noisy.get(k,0) for k in range(max(ids)+1)]
        weights=[math.exp(v-max(vector)) for v in vector]
        result['VASE']=_entropy([v/sum(weights) for v in weights])
    # This scalar is a development candidate; each stage needs its own calibration.
    result['raw_risk']=(1-support+result['normalized_SE'])/2 if not m else result['VASE']
    return result
