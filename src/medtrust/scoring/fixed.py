"""VASE scoring orchestration; entropy/aggregation come from pinned source."""
# Alignment/score orchestration adapted from Merrical/VASE main_hall_det.py,
# commit 1e821a5d45d2d37d673e2055b3a6ed71d07815b8.
# Copyright (c) 2025 Zehui Liao. MIT; see licenses/VASE-MIT.txt.


def validate_budget(primary: int, original: int, perturbed: int) -> None:
    if any(type(x) is not int for x in (primary,original,perturbed)) or (primary,original,perturbed)!=(1,10,10):
        raise ValueError('The fixed official baseline requires 1 primary + 10 original + 10 perturbed')


def score_candidates(semantic_ids, original_logprobs, perturbed_logprobs, library):
    import torch
    n=len(original_logprobs)
    if not n or len(perturbed_logprobs)!=n or len(semantic_ids)!=1+2*n or semantic_ids[0]!=0:
        raise ValueError('Invalid globally clustered candidate groups')
    for values in list(original_logprobs)+list(perturbed_logprobs):
        if values.ndim!=1 or not values.numel() or not bool(torch.isfinite(values).all()):
            raise ValueError('Empty/nonfinite token log probabilities cannot be scored')
    entropy,distribution=library['get_sentence_semantic_entropy_w_semantic_ids'](original_logprobs,semantic_ids[1:n+1])
    _,noisy=library['get_sentence_semantic_entropy_w_semantic_ids'](perturbed_logprobs,semantic_ids[n+1:])
    aligned=torch.zeros(max(semantic_ids)+1,device='cpu')
    aligned_noisy=torch.zeros_like(aligned)
    aligned[torch.unique(torch.tensor(semantic_ids[1:n+1]))]=distribution
    aligned_noisy[torch.unique(torch.tensor(semantic_ids[n+1:]))]=noisy
    amplified=torch.softmax(aligned+1.0*(aligned-aligned_noisy),dim=-1)
    vase=-torch.sum(amplified*torch.log(amplified+1e-10)).item()
    result={'RadFlag':semantic_ids[1:n+1].count(0)/n,'SE':entropy.item(),'VASE':vase,
            'original_distribution':distribution.tolist(),'perturbed_distribution':noisy.tolist(),
            'aligned_original_distribution':aligned.tolist(),'aligned_perturbed_distribution':aligned_noisy.tolist(),
            'vase_distribution':amplified.tolist(),'alpha':1.0}
    if not all(__import__('math').isfinite(result[k]) for k in ('RadFlag','SE','VASE')):
        raise ValueError('Upstream numerical computation produced a nonfinite score')
    return result
