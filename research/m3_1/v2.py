"""Versioned CPU-testable V2 contracts. Never import labels into online control.

The old src tree is deliberately untouched: its frozen calibration hashes all
Python files under src. This prototype is not an installed/validated release.
"""
from dataclasses import dataclass, asdict
import hashlib
import json
import math
from pathlib import Path

from medtrust.randomness import derive_seed, SeedStream
from medtrust.provenance import source_fingerprint


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Chunk:
    group: str
    start: int
    count: int
    candidate_ids: tuple
    config_seed: int
    sampling_key: str
    actual_seed: int
    perturbation_seeds: tuple


class SamplingPlan:
    """Stage-independent chunks: a boundary may not split a predeclared chunk.

    Use separate profiles for V1-shaped 3→11→21 and two-stage 11→21. A fixed
    method must use the SAME profile as its dynamic comparator, even if a
    larger batch would be faster. Changing batch shape cannot preserve tokens.
    """
    def __init__(self, sample_id, seed, *, batch=5, stages=((5, 5), (10, 10))):
        if not sample_id or type(seed) is not int or seed < 0 or type(batch) is not int or not 1 <= batch <= 10:
            raise ValueError('Invalid sample, seed or batch')
        self.sample_id, self.seed, self.batch = sample_id, seed, batch
        self.stages = tuple(tuple(x) for x in stages)
        previous = (0, 0)
        if not self.stages or self.stages[-1] != (10, 10):
            raise ValueError('Final budget must be 10 original and 10 perturbed')
        for stage in self.stages:
            if (len(stage) != 2 or any(type(x) is not int or not 0 <= x <= 10 for x in stage)
                    or any(x < y for x, y in zip(stage, previous)) or stage == previous):
                raise ValueError('Stages must increase within the official maximum budget')
            previous = stage
        self.chunks = [self._chunk('primary', 0, 1)]
        for axis, group in enumerate(('original', 'perturbed')):
            boundaries = sorted({0, *(s[axis] for s in self.stages)})
            for begin, end in zip(boundaries, boundaries[1:]):
                for start in range(begin, end, batch):
                    self.chunks.append(self._chunk(group, start, min(batch, end-start)))

    def _chunk(self, group, start, count):
        prefix = {'primary': 'p', 'original': 'o', 'perturbed': 'v'}[group]
        ids = tuple(f'{prefix}{i}' for i in range(start, start+count))
        # No method, stop decision, global call counter or stage in the key.
        key = f'm3.1:{self.sample_id}:{group}:{start}:{count}'
        seed = derive_seed(self.seed, key)
        actual = SeedStream(seed).next(f'{key}:batch={count}:offset=0')
        perturb = tuple(derive_seed(self.seed, f'm3.1:{self.sample_id}:image:{i}')
                        for i in range(start, start+count)) if group == 'perturbed' else ()
        return Chunk(group, start, count, ids, seed, key, actual, perturb)

    def pending(self, n, m, completed=()):
        if (n, m) not in self.stages:
            raise ValueError('Unplanned generation boundary')
        expected = {'p0', *(f'o{i}' for i in range(n)), *(f'v{i}' for i in range(m))}
        done = set(completed)
        all_ids = {cid for c in self.chunks for cid in c.candidate_ids}
        if not done <= all_ids or not done <= expected:
            raise ValueError('Unknown or future completed candidates')
        selected = []
        for chunk in self.chunks:
            ids = set(chunk.candidate_ids)
            if ids <= expected:
                if ids & done and not ids <= done:
                    raise ValueError('Partial chunk completion is not replayable')
                if not ids <= done:
                    selected.append(chunk)
        return tuple(selected)


def experiment_fingerprint(config, *, data_freeze_sha256, active_seed=None, protocol_sha256=None):
    if len(data_freeze_sha256) != 64 or any(c not in '0123456789abcdef' for c in data_freeze_sha256):
        raise ValueError('Data/protocol freeze hash required')
    if active_seed is not None and active_seed not in config['seeds']:
        raise ValueError('Active seed is outside the registered protocol')
    here = Path(__file__).resolve().parent
    protocol_sha256 = protocol_sha256 or hashlib.sha256(
        (here.parents[1]/'docs/M3_1_EXPERIMENT_PROTOCOL.md').read_bytes()).hexdigest()
    if len(protocol_sha256) != 64 or any(c not in '0123456789abcdef' for c in protocol_sha256):
        raise ValueError('Protocol SHA256 required')
    # Hash runtime dependencies, not offline plots/review tools: adding a report
    # must not silently invalidate a calibrated online policy. V1 is untouched.
    runtime_files=('__init__.py','v2.py','engine.py','sampler.py','runtime.py','run_gpu.py','calibration.py')
    return canonical_hash({'schema': 'medtrust.m3.1.fingerprint.v3', 'configuration': config,
                           'data_freeze_sha256': data_freeze_sha256, 'protocol_sha256': protocol_sha256,
                           'active_seed': active_seed,
                           'v1_source': source_fingerprint(),
                           'research_init': hashlib.sha256((here.parent/'__init__.py').read_bytes()).hexdigest(),
                           'v2_runtime_source': {name: hashlib.sha256((here/name).read_bytes()).hexdigest()
                                                 for name in runtime_files}})


def weighted_distribution(candidates, partition):
    """Length-normalized likelihood weighting, same as the existing scorer."""
    if not candidates:
        raise ValueError('Empty distribution')
    means = []
    for cid, logprobs in candidates.items():
        if cid not in partition or not logprobs or any(not math.isfinite(x) or x > 0 for x in logprobs):
            raise ValueError('Invalid effective log probabilities or partition')
        means.append((cid, sum(logprobs)/len(logprobs)))
    peak = max(x for _, x in means)
    denominator = sum(math.exp(x-peak) for _, x in means)
    result = {}
    for cid, x in means:
        label = partition[cid]
        result[label] = result.get(label, 0.) + math.exp(x-peak)/denominator
    return result


def js_divergence(p, q):
    if any(not math.isfinite(v) or v < 0 for d in (p, q) for v in d.values()):
        raise ValueError('Invalid mass')
    if not all(math.isclose(sum(d.values()), 1., abs_tol=1e-9) for d in (p, q)):
        raise ValueError('Normalized distributions required')
    result = 0.
    for k in p.keys() | q.keys():
        a, b = p.get(k, 0.), q.get(k, 0.)
        mid = (a+b)/2
        if a: result += .5*a*math.log(a/mid)
        if b: result += .5*b*math.log(b/mid)
    return max(0., result)


def aligned_change(previous, current, old_partition, current_partition):
    """Project both weighted sets into the CURRENT subset's exact partition.

    Current includes previous; its IDs must have been recomputed from just
    current, not sliced from a later/full run. ID numbers need not align. JS
    describes mass drift conditional on this partition, not semantic truth.
    Pairwise co-clustering flips expose splits/overwrites hidden by projection.
    """
    if not previous or not set(previous) <= set(current):
        raise ValueError('Expected nonempty nested candidate sets')
    old = sorted(previous)
    if any(k not in old_partition or k not in current_partition for k in old):
        raise ValueError('Missing partition membership')
    pairs = [(a, b) for i, a in enumerate(old) for b in old[i+1:]]
    flips = sum((old_partition[a] == old_partition[b]) !=
                (current_partition[a] == current_partition[b]) for a, b in pairs)
    return {'js': js_divergence(weighted_distribution(previous, current_partition),
                                weighted_distribution(current, current_partition)),
            'old_pair_flips': flips, 'old_pairs': len(pairs),
            'old_pair_flip_fraction': flips/len(pairs) if pairs else 0.}


def stability_signals(old, current, pool):
    """Use only two already available prefixes. No labels or future candidates."""
    result = {'absolute_risk_delta': abs(old['raw_risk']-current['raw_risk']) if old['VASE'] is not None else None,
              'support_delta': abs(old['support']-current['support']),
              'logprob_delta': abs(old['mean_token_logprob']-current['mean_token_logprob'])}
    fractions = []
    for prefix, name in [('o', 'original'), ('v', 'perturbed')]:
        previous = {cid: pool[cid]['logprobs'] for cid in old['candidate_ids'] if cid.startswith(prefix)}
        now = {cid: pool[cid]['logprobs'] for cid in current['candidate_ids'] if cid.startswith(prefix)}
        if previous and now:
            change = aligned_change(previous, now, old['partition'], current['partition'])
            result['js_'+name] = change['js']
            result[name+'_pair_flips'] = change['old_pair_flips']
            result[name+'_pairs'] = change['old_pairs']
            fractions.append(change['old_pair_flip_fraction'])
        else:
            result['js_'+name] = None
    oldids = old['candidate_ids']
    pairs = [(a, b) for i, a in enumerate(oldids) for b in oldids[i+1:]]
    result['all_old_pair_flips'] = sum((old['partition'][a] == old['partition'][b]) !=
                                     (current['partition'][a] == current['partition'][b]) for a, b in pairs)
    result['max_pair_flip_fraction'] = max([*fractions,
        result['all_old_pair_flips']/len(pairs) if pairs else 0.])
    return result


@dataclass(frozen=True)
class StabilityRule:
    js_original: float
    js_perturbed: float
    absolute_risk_delta: float
    support_delta: float
    logprob_delta: float
    max_pair_flip_fraction: float = 0.

    def __post_init__(self):
        if any(not math.isfinite(x) or x < 0 for x in asdict(self).values()):
            raise ValueError('Finite nonnegative limits required')


def compute_decision(signals, rule, *, final_stage=False):
    """Stop is purely a compute decision; it never returns an answer decision."""
    if final_stage:
        return 'stop_max_budget'
    if rule is None:
        return 'continue_unfrozen_rule'
    limits = asdict(rule)
    if any(k not in signals or signals[k] is None or not math.isfinite(signals[k]) for k in limits):
        return 'continue_missing_signal'
    if any(signals[k] < 0 for k in limits):
        raise ValueError('Stability magnitudes must be nonnegative')
    return 'stop_stable' if all(signals[k] <= v for k, v in limits.items()) else 'continue_unstable'


def answer_decision(raw_risk, calibration, *, fingerprint, stop_stage):
    """Independent refusal; the budget controller cannot turn this into accept.

    Calibration is versioned by experiment AND stopping policy/path. This
    function consumes a validation-frozen left-step map; it never fits labels.
    """
    if not math.isfinite(raw_risk):
        raise ValueError('Finite raw score required')
    if calibration is None:
        return {'raw_ranking_score': raw_risk, 'calibrated_risk': None, 'answer_action': 'unverified'}
    if (calibration.get('fingerprint') != fingerprint or calibration.get('source_split') != 'validation'
            or calibration.get('stop_stage') != stop_stage or calibration.get('frozen') is not True):
        raise ValueError('Calibration provenance or stopping-stratum mismatch')
    knots, values = calibration['risk_knots'], calibration['error_frequencies']
    if (not knots or len(knots) != len(values) or any(not math.isfinite(x) for x in knots)
            or list(knots) != sorted(set(knots)) or any(not math.isfinite(x) or not 0 <= x <= 1 for x in values)
            or list(values) != sorted(values)):
        raise ValueError('Invalid monotone calibration map')
    index = max([i for i, x in enumerate(knots) if raw_risk >= x], default=0)
    threshold = calibration.get('raw_accept_threshold')
    if threshold is not None and not math.isfinite(threshold):
        raise ValueError('Invalid acceptance cutoff')
    return {'raw_ranking_score': raw_risk, 'calibrated_risk': values[index],
            'answer_action': 'accept' if threshold is not None and raw_risk <= threshold else 'refuse'}
