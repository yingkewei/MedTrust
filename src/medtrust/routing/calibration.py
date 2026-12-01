"""Validation-only empirical cutoffs with conservative finite-sample guard."""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class StageCalibration:
    stage: int
    threshold: float | None
    fingerprint: str
    n_accepted: int
    error_upper_bound: float
    source_split: str='validation'
    risk_knots: tuple=()
    error_frequencies: tuple=()

    def calibrated_risk(self, risk):
        if not self.risk_knots: return None
        index=0
        while index+1<len(self.risk_knots) and risk>=self.risk_knots[index+1]: index+=1
        return self.error_frequencies[index]


def wilson_upper(errors, total):
    if total<=0: return 1.0
    z=1.959963984540054
    p=errors/total
    return (p+z*z/(2*total)+z*math.sqrt(p*(1-p)/total+z*z/(4*total*total)))/(1+z*z/total)


def fit_cutoff(rows, *, stage, fingerprint, source_split, max_error=0.2):
    if source_split!='validation': raise ValueError('Production cutoffs can only use independent validation data')
    if not 0<max_error<1 or not fingerprint or stage not in (1,2,3): raise ValueError('Invalid calibration specification')
    if any(type(r['error']) is not int or r['error'] not in (0,1) or not math.isfinite(r['risk']) for r in rows):
        raise ValueError('Invalid calibration record')
    ordered=sorted(rows,key=lambda r:r['risk'])
    chosen=(None,0,1.0)
    for threshold in sorted({r['risk'] for r in ordered}):
        selected=[r for r in ordered if r['risk']<=threshold]
        if any(r['error'] not in (0,1) or not math.isfinite(r['risk']) for r in selected): raise ValueError('Invalid calibration record')
        upper=wilson_upper(sum(r['error'] for r in selected),len(selected))
        if upper<=max_error: chosen=(threshold,len(selected),upper)
    # Weighted pool-adjacent-violators on tied raw-risk groups. These are
    # validation error frequencies, not established diagnostic probabilities.
    blocks=[]
    for value in sorted({r['risk'] for r in ordered}):
        group=[r for r in ordered if r['risk']==value]
        blocks.append(([value],sum(r['error'] for r in group),len(group)))
        while len(blocks)>1 and blocks[-2][1]/blocks[-2][2]>blocks[-1][1]/blocks[-1][2]:
            b=blocks.pop(); a=blocks.pop()
            blocks.append((a[0]+b[0],a[1]+b[1],a[2]+b[2]))
    mapping={v:errors/count for values,errors,count in blocks for v in values}
    knots=tuple(sorted(mapping))
    return StageCalibration(stage,chosen[0],fingerprint,chosen[1],chosen[2],'validation',knots,tuple(mapping[v] for v in knots))


def route(stage, risk, calibration, fingerprint):
    if stage not in (1,2,3) or not math.isfinite(risk): raise ValueError('Invalid stage risk')
    if calibration is not None:
        if calibration.stage!=stage or calibration.fingerprint!=fingerprint or calibration.source_split!='validation':
            raise ValueError('Calibration identity mismatch')
        if calibration.threshold is not None and risk<=calibration.threshold: return 'accept'
    return 'abstain' if stage==3 else 'escalate'
