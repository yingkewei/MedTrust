"""Read-only verification of historical source and private experiment evidence."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
STUDY = ROOT/'outputs/m3_1/real_20261202/retrieved-snapshot-02'
SEEDS = (42, 20261201, 20261202)
OUT = ROOT/'outputs/m5_1'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_inputs():
    labeldata = read(STUDY/'green-r01/labels.json')
    if labeldata['status'] != 'passed':
        raise ValueError('Incomplete real GREEN labels')
    labels = {}
    for row in labeldata['results']:
        key = (row['cohort'], row['seed'], row['sample_id'])
        if key in labels:
            raise ValueError('Duplicate label grain')
        labels[key] = row
    cohorts = {}
    for name, expected in (('development', 20), ('validation', 30)):
        cohorts[name] = {}
        image_sets = []
        for seed in SEEDS:
            rows = [read(p) for p in sorted((STUDY/f'collection-{name}'/f'seed-{seed}'/'D2C_FORCE21').glob('train-*.json'))]
            if len(rows) != expected or len({r['sample_id'] for r in rows}) != expected:
                raise ValueError('Incomplete or duplicated collection')
            for row in rows:
                if row['status'] != 'passed' or row['simulated'] is not False or row['seed'] != seed:
                    raise ValueError('Invalid real provenance')
                if set(row['candidates']) != {'p0', *(f'o{i}' for i in range(10)), *(f'v{i}' for i in range(10))}:
                    raise ValueError('Incomplete candidate pool')
                label = labels[(name, seed, row['sample_id'])]
                if hashlib.sha256((row['question']+'\0'+row['primary_answer']).encode()).hexdigest() != label['question_answer_sha256']:
                    raise ValueError('Label does not match actual question/primary answer')
                if label['error_proxy'] != int(label['green_score'] < 1):
                    raise ValueError('GREEN proxy disagreement')
            image_sets.append({r['image_bytes_sha256'] for r in rows})
            if len(image_sets[-1]) != expected:
                raise ValueError('Duplicate images within a seed')
            cohorts[name][seed] = rows
        if any(s != image_sets[0] for s in image_sets):
            raise ValueError('Different image cohorts across seeds')
    if {r['image_bytes_sha256'] for r in cohorts['development'][42]} & {r['image_bytes_sha256'] for r in cohorts['validation'][42]}:
        raise ValueError('Cross-role image overlap')
    return cohorts, labels


def verify_manifest(root, manifest):
    data = read(manifest)
    files = data.get('files', data)
    bad = []
    for name, entry in files.items():
        path = root/name
        digest = entry['sha256'] if isinstance(entry, dict) else entry
        if not path.is_file() or sha(path) != digest:
            bad.append(name)
    return dict(files=len(files), mismatches=bad)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--publication-docs', action='store_true',
                        help='Allow the user-authorized README publication navigation edit')
    args = parser.parse_args()
    from medtrust.provenance import source_fingerprint
    inventory = OUT/'starting-tracked-hashes.json'
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    current = {p: sha(ROOT/p) for p in tracked if p}
    if not inventory.exists():
        write(inventory, current)
    previous = read(inventory)
    # Publication additionally permits README navigation, never historical algorithms.
    changes = [p for p, digest in previous.items() if sha(ROOT/p) != digest]
    allowed = {'docs/IMPLEMENTATION_STATUS.md', 'docs/07_ROADMAP.md'}
    if args.publication_docs:
        allowed.add('README.md')
    disallowed = [p for p in changes if p not in allowed]
    evidence = {'m31': verify_manifest(STUDY, STUDY/'snapshot-manifest.json')}
    m4 = ROOT/'outputs/m4/evidence-r01'
    manifests = list(m4.glob('*manifest*.json'))
    for p in manifests:
        if p.name == 'evidence-file-manifest.json' or isinstance(read(p).get('files'), dict):
            evidence['m4:'+p.name] = verify_manifest(m4, p)
    cohorts, labels = load_inputs()
    report = dict(schema='medtrust.m5.1.audit.v1', source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip(),
        historical_source_fingerprint=source_fingerprint(), historical_tracked_files=len(previous),
        changed_tracked_files=changes, disallowed_changes=disallowed, evidence=evidence,
        real_runs=sum(len(rows) for seeds in cohorts.values() for rows in seeds.values()),
        real_candidates=3150, independent_images=50, seeds=list(SEEDS),
        cohort_sizes={k:{str(s):len(r) for s,r in v.items()} for k,v in cohorts.items()},
        labels_joined=sum(len(rows) for seeds in cohorts.values() for rows in seeds.values()),
        official117_used_for_search=False, internal40_used_for_search=False)
    report['status'] = 'passed' if not disallowed and not any(v['mismatches'] for v in evidence.values()) and source_fingerprint()=='2cd0f7e52a3c08641fff4f61d0e77f50ba9bd08002bf4d74b695340c5915f311' else 'failed'
    write(OUT/'audit.json', report)
    print(json.dumps(report, ensure_ascii=False))
    if report['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
