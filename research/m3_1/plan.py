"""Print multi-seed chunk identities and fingerprints; never load a model."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from research.m3_1.v2 import SamplingPlan, experiment_fingerprint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT/'configs/m3_1_v2.json')
    p.add_argument('--data-freeze', type=Path, default=ROOT/'outputs/m3/phase2_retrieved/frozen/freeze.json')
    p.add_argument('--sample-id', required=True)
    p.add_argument('--seed', type=int, action='append')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    import hashlib
    config = json.loads(a.config.read_text(encoding='utf-8'))
    expected = dict(primary_temperature=.1, auxiliary_temperature=1., top_p=.9, max_new_tokens=200, top_k=50)
    if config['sampling'] != expected or config['score_mode'] != 'stream':
        raise ValueError('V2 sampler currently supports the preserved official generation profile only')
    digest = hashlib.sha256(a.data_freeze.read_bytes()).hexdigest()
    runs = []
    for seed in a.seed or config['seeds']:
        fp = experiment_fingerprint(config, data_freeze_sha256=digest, active_seed=seed)
        plan = SamplingPlan(a.sample_id, seed, batch=config['auxiliary_batch_size'], stages=config['generation_stages'])
        completed = set(); stages = []
        for n, m in plan.stages:
            chunks = plan.pending(n, m, completed)
            completed.update(cid for c in chunks for cid in c.candidate_ids)
            stages.append(dict(budget=[n, m], new_chunks=[asdict(c) for c in chunks]))
        runs.append(dict(active_seed=seed, fingerprint=fp, stages=stages))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(dict(status='plan_only_no_model_calls', runs=runs), indent=2)+'\n', encoding='utf-8')
    print('PLANNED', len(runs), 'seeds; no model calls;', a.output.name)


if __name__ == '__main__': main()
