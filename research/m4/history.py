"""Read aggregate experiment summaries only, never references or model traces."""
import hashlib,json
from pathlib import Path


def confirmation_summary(root):
    try:return _confirmation_summary(root)
    except (OSError,ValueError,KeyError,TypeError):return '聚合报告不可用或校验失败，未显示实验结果。',[]


def _confirmation_summary(root):
    path=Path(root)/'outputs/m4/confirmation-r01/metrics.json'
    origin='本机已完成运行'
    if not path.exists():
        published=Path(__file__).resolve().parents[2]/'docs/m4_confirmatory_results.json'
        if not published.exists():return '独立确认性实验尚未完成；未生成正式结果。',[]
        package=json.loads(published.read_text(encoding='utf-8'))
        if package['status']!='passed' or package['simulated'] is not False:return '已发布报告未通过完整性检查。',[]
        report=package['metrics'];review=package['service_and_integrity']
        digest=hashlib.sha256(json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        if digest!=package['metrics_canonical_sha256'] or review['frozen_metrics_sha256']!=package['source_metrics_sha256']:return '已发布报告指纹不一致。',[]
        origin='仓库已发布冻结汇总（未在本机重跑）'
    else:
        report=json.loads(path.read_text())
        review_path=path.with_name('review.json')
        if not review_path.exists():return '核心指标已生成，HTTP墙钟及完整证据校验尚未完成。',[]
        review=json.loads(review_path.read_text())
        if review['frozen_metrics_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest():return '指标与服务计时校验指纹不一致。',[]
    if report.get('status')!='passed' or report.get('simulated') is not False:return '确认性结果尚未通过完整性检查。',[]
    if review.get('status')!='passed' or review.get('simulated') is not False:return '服务计时与完整性检查尚未通过。',[]
    rows=[]
    for method in ('DIRECT','SE','F11C','F21C','D2NC','D2C'):
        item=report['methods'][method];risk=item.get('calibrated') or item.get('raw_single_budget') or {}
        rows.append([method,item.get('n',report['images']),risk.get('auroc'),risk.get('auprc_average_precision'),
            item['mean_e2e_s'],review['methods']['F21C' if method=='SE' else method]['mean_service_wall_s'],
            item.get('nli_forwards'),item['actual_coverage']])
    return (origin+' · '+str(report['images'])+'图像组 · seed42 · GREEN代理；SE共享F21C成本，Direct主风险指标N/A。'),rows
