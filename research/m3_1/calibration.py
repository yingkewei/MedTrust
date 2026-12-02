"""Validation-only, one-seed/image calibration for a fixed V2 stopping policy."""
from dataclasses import asdict
from medtrust.routing.calibration import fit_cutoff
from research.m3_1.v2 import canonical_hash


def fit_policy(rows, *, policy_fingerprint, validation_manifest_sha256, max_error=.2,labels_sha256=None):
    if max_error != .2 or not policy_fingerprint or len(validation_manifest_sha256) != 64:
        raise ValueError('The locked 20 percent target and validation provenance are required')
    if len({r['sample_id'] for r in rows}) != len(rows) or len({r['seed'] for r in rows}) != 1:
        raise ValueError('Fit one seed at a time; repeated images do not add independent calibration evidence')
    if any(r['split'] != 'validation' or r['stop_count'] not in (11,21) for r in rows):
        raise ValueError('Calibration can use only actual validation stopping strata')
    stages = {}
    for count, index in ((11,1),(21,2)):
        selected = [r for r in rows if r['stop_count'] == count]
        if not selected:
            stages[str(count)] = None
            continue
        fitted = fit_cutoff([dict(risk=r['raw_risk'],error=r['error']) for r in selected],stage=index,
                            fingerprint=policy_fingerprint,source_split='validation',max_error=max_error)
        stages[str(count)] = dict(stop_stage=count,fingerprint=policy_fingerprint,source_split='validation',
            frozen=True,raw_accept_threshold=fitted.threshold,risk_knots=list(fitted.risk_knots),
            error_frequencies=list(fitted.error_frequencies),n_validation_images=len(selected),
            n_accepted=fitted.n_accepted,error_upper_bound=fitted.error_upper_bound)
    return dict(schema='medtrust.m3.1.calibration.v3',source_split='validation',frozen=True,
        fingerprint=policy_fingerprint,validation_manifest_sha256=validation_manifest_sha256,
        calibration_rows_sha256=canonical_hash(sorted(rows,key=lambda r:r['sample_id'])),labels_sha256=labels_sha256,
        max_error_proxy=max_error,stages=stages,
        guarantee='Pointwise Wilson diagnostic after selection; not simultaneous or clinical assurance',
        seed=rows[0]['seed'],independent_unit='image',test_labels_used=False)
