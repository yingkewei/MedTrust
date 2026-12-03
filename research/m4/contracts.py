"""Small public request/result contract; no model imports or label access."""
import math

METHODS=('DIRECT','F11C','F21C','D2NC','D2C')
FIELDS={'image_base64','question','method','strict','seed','research_only','sample_id','trace'}


def validate_request(payload):
    if not isinstance(payload,dict) or set(payload)-FIELDS:raise ValueError('Unexpected request fields')
    if payload.get('research_only') is not True:raise ValueError('Only licensed deidentified research images are supported')
    q=payload.get('question')
    if not isinstance(q,str) or not q.strip() or len(q)>2000:raise ValueError('Provide a question of1–2000 characters')
    if not q.isascii():raise ValueError('This version supports English questions')
    if payload.get('method') not in METHODS:raise ValueError('Unknown analysis mode')
    if type(payload.get('strict')) is not bool or type(payload.get('seed',42)) is not int or payload.get('seed',42)!=42:raise ValueError('Locked seed42 and explicit refusal mode required')
    if not isinstance(payload.get('image_base64'),str) or not payload['image_base64']:raise ValueError('Upload a PNG/JPEG image')
    if 'sample_id' in payload:
        import re
        if not re.fullmatch(r'(?:official|train|warmup|live)[A-Za-z0-9_-]{1,100}',payload['sample_id']):raise ValueError('Invalid research sample identity')
    if type(payload.get('trace',False)) is not bool:raise ValueError('Invalid trace flag')
    return dict(payload,question=q,seed=42)


def validate_manifest(manifest):
    fields={'sample_id','image_group','test_row','image_path','question','image_rgb_sha256','image_bytes_sha256'}
    if (set(manifest)!={'schema','split','frozen','dataset_revision','samples'} or
        manifest['schema']!='medtrust.m4.official_inputs.v1' or manifest['split']!='official_test_confirmatory' or manifest['frozen'] is not True):
        raise ValueError('Expected reference-free frozen confirmation inputs')
    samples=manifest['samples']
    if not samples or any(set(r)!=fields for r in samples):raise ValueError('Reference fields or missing inputs in manifest')
    if any(len({r[k] for r in samples})!=len(samples) for k in ('sample_id','image_group','image_rgb_sha256')):raise ValueError('Duplicated image group in confirmation')
    return manifest


def present(raw,strict,versions):
    """Allowlist only. Strict responses contain no answer text, even nested."""
    if raw.get('simulated') is not False:raise ValueError('A real presentation requires a real backend record')
    stage=raw['stages'][-1] if raw.get('stages') else {}
    signals={name:stage.get(key) for name,key in [('SE','SE'),('VASE','VASE'),('RadFlag','support')]}
    for value in signals.values():
        if value is not None and not math.isfinite(value):raise ValueError('Nonfinite risk signal')
    accepted=raw.get('answer_action')=='accept'
    result=dict(schema='medtrust.m4.analysis.v1',simulated=False,method=raw['condition'],
        final_answer=raw['primary_answer'] if accepted else None,
        candidate_answer=raw['primary_answer'] if not strict else None,
        answer_status='accepted_under_frozen_proxy_policy' if accepted else 'refused' if strict else 'unverified_candidate',
        notice='Research proxy policy; never a diagnosis or medical correctness probability.',
        raw_signals=signals,signal_directions={'SE':'higher_risk','VASE':'higher_risk','RadFlag':'higher_support'},
        calibrated_proxy_risk=raw.get('calibrated_risk'),policy_action=raw.get('answer_action','unverified'),
        strict=strict,candidates=[],clusters=raw.get('cluster_summary',[]),
        generated_candidates=raw['generated_candidates'],generation_calls=raw['telemetry']['completed_generate_calls'],
        nli_forwards=raw['nli_actual_calls'],elapsed_ms=raw['elapsed_ms'],
        medgemma_peak_mib=raw['telemetry'].get('peak_allocated_mib'),nli_peak_mib=raw.get('nli_peak_allocated_mib'),
        stages=[dict(count=s['candidate_count'],stop_reason=s['budget_action'],SE=s['SE'],VASE=s['VASE'],support=s['support']) for s in raw.get('stages',[])],
        versions=versions,policy_fingerprint=raw.get('policy_fingerprint'),
        calibration_notice='Validation proxy mapping, not a clinical confidence score; None cutoff never accepts.')
    if not strict:
        partition=stage.get('partition',{})
        result['candidates']=[dict(id=cid,text=c['text'],cluster=partition.get(cid),group=cid[0]) for cid,c in raw['candidates'].items()]
    if strict and not accepted:result['notice']='Refused: frozen risk policy has no acceptable cutoff or required calibration is unavailable.'
    return result
