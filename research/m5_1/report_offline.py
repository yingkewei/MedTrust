"""Publish aggregate offline evidence only; no raw sample rows/answers/labels."""
from pathlib import Path
import shutil
import math
import statistics as st
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.m5_1.audit import read,write,sha,SEEDS


def main():
    base=ROOT/'outputs/m5_1';docs=ROOT/'docs'
    s=read(base/'retrieved/offline-r01/sensitivity.json');u=read(base/'uncertainty.json');r=read(base/'routing-r02/routing.json')
    s['raw_score_precision']='float64 orchestration; untouched fixed.py float32 results separately audited'
    s['report_aggregation_source_sha256']=sha(Path(__file__))
    rows=read(base/'retrieved/offline-r01/subset-rows-private.json')
    lookup={(v['cohort'],v['seed'],v['sample_id'],v['budget']):v for v in rows}
    for cohort,seeds in s['cohorts'].items():
        for seed,result in seeds.items():
            for budget,value in result['budgets'].items():
                current=[v for v in rows if v['cohort']==cohort and v['seed']==int(seed) and v['budget']==int(budget)]
                value['mean_absolute_risk_drift_vs_F11']=st.mean(abs(v['raw_risk']-lookup[cohort,int(seed),v['sample_id'],11]['raw_risk']) for v in current)
    edges=[i*math.log(21)/30 for i in range(31)]
    s['pooled_validation_score_histograms']={}
    for budget in range(3,22,2):
        selected=[v for v in rows if v['cohort']=='validation' and v['budget']==budget]
        fields={}
        for key in ('VASE','SE'):
            counts=[0]*30
            for row in selected:counts[min(29,max(0,int(row[key]/edges[-1]*30)))]+=1
            fields[key]=dict(edges=edges,counts=counts,n_repeated_seed_observations=len(selected),independent_images=30)
        s['pooled_validation_score_histograms'][str(budget)]=fields
    write(docs/'m5_1_budget_sensitivity.json',s);write(docs/'m5_1_uncertainty.json',u)
    write(docs/'m5_1_routing_analysis.json',r)
    audit=read(base/'audit.json');write(docs/'m5_1_integrity_audit.json',audit)
    lines=['# M5.1 候选数量敏感性分析','',
        '2026-12-03。复用开发20、验证30图的三个真实seed候选；50张独立图像，150条完整运行，不是150张独立图像。全部1,500个对称预算子集分别重聚类完成，未新增MedGemma生成。',
        '', '主表沿用既有RA-VASE的float64公式编排；未修改的fixed.py原float32数值及精确并列指标另行复核，数值等效不自动意味着排序指标完全相同。',
        '', '## 完整性与低预算行为','',
        '29个初始缺失子集经真实DeBERTa补齐，实际新增68次FP32 forward；“首个缺失关系数”不等于全部补缺数。450个已有检查点语义ID完全一致，float64原始风险最大差0。原始fixed.py的GPU数值对照另见GPU报告。',
        '', 'F3C原图SE恒为0，VASE只有4种取值；各cohort/seed中95%—100%图像属于并列组。它可有粗粒度排序信息，但不支持精细风险区分。完整原始/SE分布、精确和12位同分、簇数、支持度和Token特征均保留在聚合JSON。',
        '', '上句4值描述精确算术及本轮float64编排。未修改fixed.py的float32复核在验证seed42出现5个机器数值，源于约5.96e−8量级的并列分裂；原始数值和指标差保留，详见GPU报告的精度复核，不能把机器数值变多当成新增语义信息。',
        '', '## 验证30图：三seed均值与seed间标准差','',
        '以下SD描述相同30图重复采样的seed变化，不是独立样本标准误，也不是置信区间。AUROC/AP越高越好，AURC越低越好。',
        '', '| 候选 | AUROC均值±SD | AP均值±SD | 同分期望AURC均值±SD | 相对F11的平均AUROC差95%图像配对区间 |',
        '|---|---:|---:|---:|---|']
    table=[]
    for budget in range(3,22,2):
        values=u['cohorts']['validation']['budgets'][str(budget)];m=values['seed_metric_mean_sd'];ci=values['paired_mean_delta_vs_F11_95_image_cluster_bootstrap']['auroc']
        lines.append(f"| F{budget}C | {m['auroc']['mean']:.4f}±{m['auroc']['sd']:.4f} | {m['ap']['mean']:.4f}±{m['ap']['sd']:.4f} | {m['aurc']['mean']:.4f}±{m['aurc']['sd']:.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] |")
        table.append(dict(budget=budget,**values))
    write(docs/'m5_1_budget_table.json',table)
    lines+=['','![预算与风险排序](assets/m5_1_budget_performance.png)','',
        '未发现所有seed共有的单一饱和点：seed42的F9优于F11部分指标，seed20261201的F7表现强，seed20261202在F13达到更高AUROC。预算增加不保证单调改善。图像bootstrap区间反映小样本不确定性，未对多预算探索校正，不能宣称统计等效。','',
        '## 完整逐seed指标表','']
    for cohort,title in [('development','开发20'),('validation','验证30')]:
        lines += [f'### {title}','','| seed | 候选 | AUROC | AP | 上游AUG | 同分期望AURC | 不同VASE数 | 并列图像比例 |','|---|---:|---:|---:|---:|---:|---:|---:|']
        for seed in SEEDS:
            for budget,item in s['cohorts'][cohort][str(seed)]['budgets'].items():
                m=item['ranking'];lines.append(f"| {seed} | {budget} | {m['auroc']:.4f} | {m['auprc_average_precision']:.4f} | {m['aug_green']:.4f} | {m['aurc_tie_expected']:.4f} | {m['unique_scores']} | {m['tied_image_fraction']:.3f} |")
    lines+=['','## 原始分数分布','','![VASE与SE分布](assets/m5_1_score_distributions.png)','',
        '使用相同分箱展示验证30图×3seed的90条重复观测，并非90个独立图像。两类原始分数都随预算改变分布，F3的SE集中于0；因此动态跨预算不能直接共用原始阈值。分箱计数与描述统计保留在JSON。','',
        '## 稳定性与样本差异','','![风险漂移与seed稳定性](assets/m5_1_budget_stability.png)','',
        '风险漂移、同簇关系翻转、新簇、排序改善/变差逐图计算，聚合见JSON。追加采样有时改善、无变化、有时降低风险识别，不能将发现新簇等同得到医学信息。','',
        '回顾性“最低精确稳定预算”定义为：此预算及其后每个前缀直到11，原始风险差≤1e−12且旧候选同簇关系不翻转。它使用未来候选，仅作异质性诊断，不能直接用于在线停止。各seed直方图保留在uncertainty JSON。','',
        '![各seed风险覆盖曲线](assets/m5_1_risk_coverage.png)','',
        '## 结论边界','','证据支持继续比较低预算固定方法与有限的5→11候选策略，尚不支持“11个候选普遍多余”。离线子集来自原batch5抽样，实际batch1/2/3/4会改变RNG和生成，不能从上述候选比例推算实际延迟。验证数据重复接触、GREEN代理、患者独立性未知均限制泛化。','',
        '数据：[完整敏感性](m5_1_budget_sensitivity.json)、[配对不确定性](m5_1_uncertainty.json)、[汇总表](m5_1_budget_table.json)。私有逐图行、Token和标签不发布。']
    (docs/'M5_1_BUDGET_SENSITIVITY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    lines=['# M5.1 样本追加价值与路由分析','','2026-12-03。未来F11/F21只作回顾性风险参照，GREEN独立对照；F11不是医学真值。','',
        '## 追加计算价值','','逐图计算追加前后对异类GREEN图像的成对排序质量变化：正确序1、同分0.5、反序0。正差表示该图的风险排序得到改善，负差表示变差；它依赖当前评价cohort，是离线诊断，不能作为当前预算可见特征。另记录新簇、风险/相对秩变化及旧同簇翻转。','',
        '| 验证seed | 追加预算 | 排序改善图数 | 变差图数 | 质量不变图数 | 发现新簇图数 | 原始风险绝对漂移均值 |','|---|---|---:|---:|---:|---:|---:|']
    for seed in SEEDS:
        for name in ('5_to_11','7_to_11','9_to_11','11_to_21'):
            t=s['cohorts']['validation'][str(seed)]['transitions'][name]
            lines.append(f"| {seed} | {name} | {t['improved_images']} | {t['worsened_images']} | {t['unchanged_pair_quality']} | {t['new_cluster_images']} | {t['drift']['mean']:.4f} |")
    lines+=['','## 当前信号规则与公平对照','','84条开发单信号规则中仅2条通过所有seed的探索筛选，均为“当前原图辅助平均有效Token长度达到开发中位数则停止”。长回答可能与题型和模型风格相关，不能解释为更正确，也不是医学机制。VASE/SE/支持/分歧/LP/簇数的追加价值关联保留在JSON；没有据验证集搜索新规则。','',
        '动态全局排序使用逐seed/预算开发CDF，而固定方法下表保留其原始排序；随机分配和相邻固定预算混合采用相同CDF。CDF是尺度协调，不是错误概率。','',
        '| 方案 | seed | 平均候选 | AUROC | AP | AURC | 同预算随机5/11平均AUROC | 同均值相邻固定混合平均AUROC |','|---|---|---:|---:|---:|---:|---:|---:|']
    for item in r['selected']:
        for seed,v in item['validation'].items():
            m=v['dynamic']['ranking'];lines.append(f"| {item['rule']['initial']}→11 | {seed} | {v['dynamic']['mean_candidates']:.3f} | {m['auroc']:.4f} | {m['auprc_average_precision']:.4f} | {m['aurc_tie_expected']:.4f} | {v['random_same_budget']['auroc']['mean']:.4f} | {v['adjacent_fixed_same_mean_budget']['metrics']['auroc']['mean']:.4f} |")
    lines+=['','5→11的AUROC相对F11三seed变化+0.0046/−0.0069/+0.0023，但AP在两seed下降约0.026；同预算相邻固定混合在seed20261201略强，未建立稳定动态优势。7→11在seed42损失AUROC0.0463、增加AURC0.0384，超过探索容限，因此不扩大7→11 GPU实验。','',
        '## 风险校准与拒答','','逐seed/停止层完整验证PAV全部接受阈值None，20%目标不变，实际接受覆盖0、接受错误率N/A。5→11的验证PAV按图像交叉拟合AUROC约0.5208/0.7245/0.7060，明显弱于原CDF诊断；拟合内提升不能代表泛化。交叉折映射本身也不一致且训练量很小，因此不能借此宣称完成可靠校准。','',
        '## 独立判断','','5→11值得有限工程pilot，但现有证据不支持将长度规则作为已验证可靠算法；7→11不值得继续扩大。实际较小batch候选会变化，只有在线比较才能判断是否有应用收益。若简单固定预算更优，将保留动态失败并优先固定方案，不为模块数量强行集成。','',
        '完整规则网格、当前信号关联、PAV拟合/交叉拟合及等候选预算控制见[路由JSON](m5_1_routing_analysis.json)。随机对照200次的分布是分配变化，不是独立图像置信区间；匹配候选数不代表匹配GPU耗时。']
    (docs/'M5_1_ROUTING_ANALYSIS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(base/'plot-input.json',dict(sensitivity=s,uncertainty=u))
    print('OFFLINE_REPORTS_WRITTEN')


if __name__=='__main__':main()
