"""Render completed aggregate GPU evidence; refuses incomplete or unverified backup."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.m5_1.audit import read,write


def f(value):return 'N/A' if value is None else f'{value:.4f}'
def ci(values):return 'N/A' if values is None else f'[{values[0]:.4f}, {values[1]:.4f}]'
def pct_ci(values):return 'N/A' if values is None else f'[{100*values[0]:.2f}%, {100*values[1]:.2f}%]'


def main():
    base=ROOT/'outputs/m5_1';retrieved=base/'retrieved-final';docs=ROOT/'docs'
    data=read(retrieved/'gpu-results.json');backup=read(base/'evidence-local-verification.json')
    resources=read(retrieved/'final-resource-check.json');state=read(retrieved/'gpu-state.json')
    if data['status']!='complete' or backup['status']!='passed' or resources['status']!='passed' or resources['project_gpu_processes']:
        raise ValueError('Complete real results, verified backup and released project GPUs required')
    data['evidence_backup']=dict(sha256=backup['sha256'],verified_files=backup['files'],status='passed')
    data['resource_release']=dict(status='passed',project_gpu_processes=0,other_projects_stopped=False)
    data['base_commit']='8f9ef5bf9fe92772e0a644d74422ea21bf28502b'
    data['actual_online_source_zip_sha256']=(base/'source-r02.sha256').read_text().strip()
    data['version_binding']=read(base/'version-metadata-public.json')
    data['additional_paired_diagnostics']=read(base/'paired-diagnostics.json')
    data['current_runtime_equivalence']={k:v for k,v in backup.items() if k.startswith('current_')}
    write(docs/'m5_1_gpu_results.json',data)
    names={'DIRECT':'Direct','F5':'F5C','F7':'F7C','F9':'F9C','F11_BATCH5':'F11C batch5','F11_MATCH23':'F11C 2+3','LITE5':'Lite 5→11'}
    order=list(names)
    full_runs=sum(v['cost']['n'] for c in data['cohorts'].values() for v in c['methods'].values())
    pilot_runs=sum(p['completed'] for p in data['pilots'].values())
    lines=['# M5.1 真实GPU结果','','2026-12-03。复用既有模型、包与精度；源快照、规则、数据和计时边界预先封存。历史产品后端及M0—M4不改。','',
        '## 实际矩阵与工程核验','',f'六图pilot及另外两seed同六图核验合计{pilot_runs}次；开发20/验证30的seed42性能矩阵{full_runs}次。均为重复图像上的真实运行，不是新增独立病例。三个seed完整在线性能矩阵没有开展。','',
        '| 核验 | 匹配候选比较（含参照自检） | 同预算评分比较 | LP最大差 | fixed.py最大差 |','|---|---:|---:|---:|---:|']
    for key in ('pilot-verification','pilot-other-seeds-verification','online-development-verification','online-validation-verification'):
        v=data[key];lines.append(f"| {key} | {v['candidate_comparisons_including_reference_self']} | {v['score_comparisons']} | {v['maximum_logprob_difference']:.1f} | {v['maximum_fixed_py_difference']:.3g} |")
    lines+=['','固定/动态匹配2+3计划下逐项检查Token、有效及全部已选LP、特殊Token的null位置、实际种子、扰动SHA及同预算分数。不同batch形状仅主回答一致；没有宣称其辅助Token相同。强制停止/继续仅验证工程路径，缓存消融仅在六图pilot，不计作独立算法收益。','',
        '额外历史复核：350次主回答记录的Token/LP/seed/图像全部与原采集一致；原batch5 F11的550条候选及50张图的簇/风险全部一致。GREEN精确复用，新增GREEN forward为0。当前online.py、run_gpu.py、verify.py与实际r02快照逐字节一致，停止规则和子集评分函数AST一致；新增离线报告/校验不冒充新的GPU运行。','',
        f"pilot实际平均延迟下降{state['pilot_real_latency_reduction']*100:.2f}%，大于0才扩大Lite；仍未达到20%参考目标。所有在线输出unverified，未加载有效接受阈值；未进行M5界面集成。",'',
        '## 真实在线成本','',
        '核心计时包含prepare/I/O、生成/Stream概率、扰动、NLI/重复聚类、评分、fixed.py对照与路由；排除加载、暖机、审计写盘、GREEN及HTTP。P90使用排序后floor(0.9×(n−1))的观测值。以下成本是当前共同研究运行器的实测，不能与M4 HTTP墙钟混算。','']
    for cohort,title in [('development','开发20'),('validation','验证30')]:
        methods=data['cohorts'][cohort]['methods']
        lines += [f'### {title}，seed42','','| 方法 | 均值秒 | 中位秒 | P90秒 | 平均候选 | Generate总调用 | NLI实际forward | 重聚类次数 |','|---|---:|---:|---:|---:|---:|---:|---:|']
        for name in order:
            if name not in methods:continue
            c=methods[name]['cost'];lines.append(f"| {names[name]} | {c['mean_seconds']:.4f} | {c['median_seconds']:.4f} | {c['p90_seconds']:.4f} | {c['mean_candidates']:.3f} | {c['generate_calls']} | {c['nli_actual_forward']} | {c['clustering_passes']} |")
        lines += ['','| 相对原batch5 F11C | 平均节省秒 | 配对bootstrap95%区间 | 平均延迟下降 | 下降比例95%区间 |','|---|---:|---|---:|---|']
        for name in order:
            if name not in methods or name=='F11_BATCH5':continue
            v=methods[name]['relative_to_F11_batch5'];lines.append(f"| {names[name]} | {v['mean_saved_seconds']:.4f} | {ci(v['saved_seconds_95'])} | {100*v['mean_latency_reduction']:.2f}% | {pct_ci(v['latency_reduction_95'])} |")
    lines+=['','![真实在线延迟](assets/m5_1_online_cost.png)','',
        '![真实成本与风险权衡](assets/m5_1_online_tradeoff.png)','',
        '配对bootstrap2000次、seed20261203，仅重采样同一cohort图像；共享硬件与方法轮换不等于独占随机硬件试验。完整生成预处理、generate+采分、扰动、NLI/特征、fixed对照及allocated/reserved显存见JSON；分项存在嵌套，不重复求和。首阶段NLI可能在末阶段被缓存复用，不能把首阶段NLI时间全部当成额外开销。有效Token与含特殊/填充槽位、观测解码步数也分别保存。解码步数不是额外独立插桩的全部MedGemma内部forward计数。各法在共同模型/allocator暖机后运行，reserved显存不是该方法冷启动的最小容量，Direct的NLI前向为0但共同研究进程已加载NLI。','',
        '### 验证集分项与峰值显存','',
        '| 方法 | 生成均值秒 | NLI/特征均值秒 | MedGemma峰值allocated/reserved MiB | NLI峰值allocated/reserved MiB | 缓存命中/请求 | 观测解码步数 | 有效输出Token |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in order:
        if name not in data['cohorts']['validation']['methods']:continue
        c=data['cohorts']['validation']['methods'][name]['cost']
        memory=f"{c['model_peak_allocated_mib']:.2f}/{c['model_peak_reserved_mib']:.2f}"
        nli='N/A' if c['nli_peak_allocated_mib'] is None else f"{c['nli_peak_allocated_mib']:.2f}/{c['nli_peak_reserved_mib']:.2f}"
        lines.append(f"| {names[name]} | {c['mean_generation_seconds']:.4f} | {c['mean_nli_features_seconds']:.4f} | {memory} | {nli} | {c['cache_hits']}/{c['cache_requests']} | {c['observed_decode_steps']} | {c['effective_output_tokens']} |")
    lines += ['',
        '## 风险排序与批处理差异','',
        '固定方法使用单预算float64原始VASE；Lite使用事先冻结的开发预算CDF协调分数，原始风险按停止预算另列。CDF来自原batch5子集，真实小batch分布变化可能使映射迁移失效，不能把该值称错误概率。验证PAV完整拟合及按图像交叉拟合另列，不替代主表。','',
        '| 验证30方法 | AUROC | AP | 上游AUG | 同分期望AURC | 相对F11 AUROC差95%区间 |','|---|---:|---:|---:|---:|---|']
    methods=data['cohorts']['validation']['methods'];ref=methods['F11_BATCH5']['ranking']
    for name in order:
        if name not in methods:continue
        item=methods[name];m=item['ranking']
        lines.append(f"| {names[name]} | {f(m['auroc']) if m else 'N/A'} | {f(m['auprc_average_precision']) if m else 'N/A'} | {f(m['aug_green']) if m else 'N/A'} | {f(m['aurc_tie_expected']) if m else 'N/A'} | {ci(item['relative_to_F11_batch5']['ranking_delta_95']['auroc'])} |")
    lines+=['','原batch5与2+3固定11的辅助随机流、回答长度及分数可能不同，因此两者质量/耗时差不能全部归因于分块。Lite与匹配2+3固定11才隔离路由，原batch5则回答实际应用是否值得。F21C和D2NC沿用M4历史参考，未冒称本轮配对运行。F3仅数学/离线与六图pilot；Lite7离线未通过验证筛选，未扩展GPU。','',
        '验证集Lite相对匹配2+3固定11节省3.4211秒/图，配对95%区间[2.1057,4.8233]秒，平均下降约30.23%；这是实际匹配计划下的计算节省。但原batch5基线明显更快，Lite相对它仅下降7.07%，区间包含无加速。匹配计划下AUROC/AP/AURC差的区间仍很宽，不能据点估计相近宣布风险非劣效。','',
        '## 同候选预算与同预期秒数对照','']
    cohort=data['cohorts']['validation']
    if 'LITE5' in methods:
        lite=methods['LITE5'];m=lite['ranking'];rnd=cohort['random_allocation_same_candidate_budget'];adj=cohort['adjacent_fixed_same_candidate_budget']
        lines+=['| 分配方式 | AUROC | AP | AURC |','|---|---:|---:|---:|',
            f"| Lite真实路由 | {m['auroc']:.4f} | {m['auprc_average_precision']:.4f} | {m['aurc_tie_expected']:.4f} |",
            f"| 随机5/11，同总候选，200次均值 | {rnd['ranking']['auroc']['mean']:.4f} | {rnd['ranking']['auprc_average_precision']['mean']:.4f} | {rnd['ranking']['aurc_tie_expected']['mean']:.4f} |",
            f"| 固定{adj['low']}/{adj['high']}混合，同总候选，200次均值 | {adj['ranking']['auroc']['mean']:.4f} | {adj['ranking']['auprc_average_precision']['mean']:.4f} | {adj['ranking']['aurc_tie_expected']['mean']:.4f} |"]
        matched=cohort.get('expected_latency_matched_fixed_mixture')
        if matched:
            lines.append(f"| 同预期实测秒数的固定预算混合，200次均值 | {matched['ranking']['auroc']['mean']:.4f} | {matched['ranking']['auprc_average_precision']['mean']:.4f} | {matched['ranking']['aurc_tie_expected']['mean']:.4f} |")
        lines+=['','随机/混合分配只用于离线诊断，复用真实固定运行候选与对应测时，不是额外完成的在线方法。相同候选不保证相同秒数；随机5/11固定路径也没有Lite的初级重聚类开销。同预期秒数混合根据当前cohort实测成本确定独立随机概率，不按GREEN选样；这是回顾性公平性诊断，不是新的确认性成功。其200次分配分布不等于图像置信区间。']
    else:lines+=['pilot已触发动态止损，未扩大Lite；固定预算结果继续完整保留。']
    a=data['offline_fixed_float32_audit']
    lines+=['','## 原fixed.py的float32独立复核','',
        f"CPU对1,500个既有子集使用未修改的fixed.py重新评分，最大分数差{a['maximum_absolute_score_difference']:.3g}；{a['budget_cohort_seed_cells_with_ranking_changes']}/60个cohort/seed/预算单元存在精确并列或排序指标变化。float64主分析与原float32结果同时保留，不能从1e−6数值等效推断排名指标必然完全一致。每个单元的AUROC/AP/AURC差和原始float32指标见JSON。此复核不产生GPU加速数据。",'',
        'F3在精确算术下至多4个VASE值；float64验证seed42也是4值，但原float32出现5个机器数值，其中0.5242666006与0.5242666602仅相差约5.96e−8。该单元AUROC差0.002315、AP差0.013889是并列分裂的数值影响，不能解释为多出一种有效语义信息；没有通过事后舍入挑选更好指标。','',
        '## 校准、失败、资源与结论限制','',
        '原20%错误代理目标不变；实际线上未接受答案。完整验证PAV是拟合内结果，5折映射不同且样本少；None阈值继续保留，接受覆盖0、接受错误率N/A。即使排序曲线在某覆盖点经验错误率较低，也不代表通过接受约束。所有模型运行/失败计数及版本保留在私有原始证据，CPU合成夹具不算真实实验。','',
        '本轮已保留的非模型失败包括：首次部分重放遇到缺失对照键、F3单测期望数更正、分析脚本文件名遮蔽标准库、SFTP未完成时读取JSON、首次绘图缺少直接转移键；均修复后用原记录重算，没有改模型输出或据此挑快重跑。','',
        '全部结果与证据取回后SSH会话断开；最后两张在线图改用本机已有Matplotlib环境生成，没有安装包或重跑GPU，所有图表已视觉检查。待执行的远端绘图任务已取消。服务器保留实际r02运行源码及原始证据；本地新增最终整理文档/图表未在断线后另行同步，正式交付位于本工作区，不影响已核验的GPU释放。','',
        f"私有证据本地备份{backup['files']}个文件逐一SHA通过，ZIP SHA为 `{backup['sha256']}`。结束后本项目GPU进程0、显存释放核验通过；未停止其他项目进程，原权重/环境/历史结果保留。公开只含聚合结果；研究完成后已获用户明确授权发布GitHub，私有原始证据不随源码公开。",'',
        '医学人工核对仍未完成、GREEN是代理、验证被反复使用、患者独立性未知。本轮不构成新的独立确认，旧官方117不能回收为Lite全新测试。最终是否值得保留动态策略见[独立结论](M5_1_FINAL_CONCLUSION.md)。完整[GPU聚合JSON](m5_1_gpu_results.json)。']
    (docs/'M5_1_GPU_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    final=['# M5.1 独立结论与剩余事项','','2026-12-03。以下判断对应封存策略与真实复用开发/验证实验，不预设Lite有效。','',
        '## 已核实事实','',f'- 全部1,500个对称预算子集精确重聚类，补齐真实NLI68次；{pilot_runs}次六图多seed工程运行与{full_runs}次在线性能运行完成。',
        '- 计算停止与答案接受分离；没有训练、量化、RAG、Agent、新数据/模型下载或产品后端修改。',
        '- F3的SE退化，候选增加不单调改善风险识别，未得到跨seed统一饱和点。',
        '- 原20%目标不放宽，None接受阈值和零接受覆盖保留。','',
        '## Lite相对强固定基线','']
    if 'LITE5' in methods:
        lite=methods['LITE5'];m=lite['ranking'];cost=lite['cost'];relative=lite['relative_to_F11_batch5']
        diff={k:m[k]-ref[k] for k in ('auroc','auprc_average_precision','aurc_tie_expected')}
        goals=dict(candidate_target=relative['mean_candidate_reduction']>=.2,latency_target=relative['mean_latency_reduction']>=.2,
            auroc_screen=diff['auroc']>=-.03,ap_screen=diff['auprc_average_precision']>=-.03,aurc_screen=diff['aurc_tie_expected']<=.03)
        write(docs/'m5_1_success_screen.json',dict(exploratory_point_estimate_screen=goals,not_statistical_noninferiority=True,
            new_independent_confirmation=False,validation_delta=diff,actual_UI_integration=False))
        final += [f"验证30、seed42：Lite平均候选{cost['mean_candidates']:.3f}，相对F11少{relative['mean_candidate_reduction']*100:.2f}%；真实平均核心耗时从{methods['F11_BATCH5']['cost']['mean_seconds']:.4f}秒变为{cost['mean_seconds']:.4f}秒，下降{relative['mean_latency_reduction']*100:.2f}%，配对95%区间{pct_ci(relative['latency_reduction_95'])}。",
            '',f"AUROC/AP/AURC变化分别为{diff['auroc']:+.4f}/{diff['auprc_average_precision']:+.4f}/{diff['aurc_tie_expected']:+.4f}；AUROC差区间{ci(relative['ranking_delta_95']['auroc'])}。AURC增加代表变差。这些是冻结CDF后的探索排序，不能称医学可靠性或统计等效。",'',
            '| 预设探索条件 | 是否达到点估计条件 |','|---|---|']
        for key,title in [('candidate_target','平均候选下降20%'),('latency_target','平均实际延迟下降20%'),('auroc_screen','AUROC损失≤0.03'),('ap_screen','AP损失≤0.03'),('aurc_screen','AURC增加≤0.03')]:final.append(f"| {title} | {'是' if goals[key] else '否'} |")
        final+=['','即便点估计通过，也没有完成统计非劣效或新独立确认。不能将拟合内PAV提升、全拒答或固定/动态不同batch随机流的差异解释为算法成功。']
    else:final+=['真实pilot的分块开销已抵消Lite收益，按预先止损规则停止扩大动态路线；固定预算完整结果保留。']
    final+=['','## 独立判断与机会成本','','本轮不支持把Lite作为优于强固定基线的最终算法：平均候选少29.09%，但生成调用90→118，生成总耗时没有同比下降；NLI实际forward826→447，仍只换得7.07%的整体核心均值下降。主要瓶颈是批处理/随机流下的生成成本，不是候选数本身。验证集相同总候选的固定7/9混合平均AUROC0.7709高于Lite0.7477、AURC0.4036低于Lite0.4331，但AP0.7801低于Lite0.8293；不存在所有指标一致胜出。','',
        'Lite的正面证据也保留：在匹配2+3固定11条件下，平均核心耗时下降约30.23%，绝对节省区间为[2.1057,4.8233]秒；其AP和AURC点估计较原batch5 F11有所改善。因此不能说路由完全无计算价值。缺口是未建立相对原始高效F11及简单低预算的稳定可靠性—成本优势，风险差区间也未排除有意义损失。','',
        '工程结论较有把握：候选计划、Token/LP/扰动、缓存和原始评分已用真实GPU验证，实际测时与候选节省分开。算法泛化和医学可靠性仍不确定，当前数据不足以支持复杂路由器、多阶段探针或强行集成Lite。保留原F11C/F21C/D2NC界面和后端，新的固定低预算与Lite代码留作研究，不改变现有默认。','',
        '下一步优先固定预算。F5C/F7C在验证集分别节省29.86%/21.06%核心均值，但开发集AP相对F11分别下降约0.0403/0.0509，超出探索容限，不能仅看验证点估计就替换默认。F9C是较保守的风险排序优化候选：开发/验证的三个排序指标点估计均在预设损失范围内，验证AUROC0.8056、AURC0.3738，接近Lite的耗时。但相对F11的AUROC差区间约[-0.0317,0.2249]，尚未证明非劣效；相对Lite的AUROC/AP/AURC区间也都跨0，且AP点估计略低。保留F9C为后续独立确认的优先候选；F11C仍是主要效率对照和原快速模式，既有完整默认F21C及其余模式不改。不把任何单seed小样本配置称普遍最优。','',
        '## 主要不确定性与可改变结论的新证据','','关键变量包括批内最长输出、分块调用开销与随机流、不同预算/真实batch的风险分布、精确并列的数值精度、共享GPU负载、GREEN短VQA适用性，以及反复使用的50图。seed专属开发阈值也不能证明有一个跨seed普遍参数。','',
        '可能改变判断的是：按真实分块重新冻结开发映射与接受策略后，在未接触、获许可、尽可能患者独立的新数据上开展预声明多seed配对评估，并有医学人工核对。旧117只可作已接触基准的回顾性比较，不能成为新独立确认。SLAKE等来源尚需许可、患者/图像重叠、任务与GREEN适用性审查，本轮没有下载或使用。','',
        '不继续投入复杂动态模块或扩大服务器实验，先审阅现有真实证据。当前剩余是新的独立确认和医学审阅条件，不是等待阶段性方案批准；本轮所有已授权可执行工作及资源收尾已完成，研究完成后用户已另行明确授权发布GitHub供独立分析；发布不代表外部GPT已经认可结论。','',
        '证据入口：[预算敏感性](M5_1_BUDGET_SENSITIVITY.md)、[路由分析](M5_1_ROUTING_ANALYSIS.md)、[真实GPU结果](M5_1_GPU_RESULTS.md)、[协议/复现](M5_1_EXPERIMENT_PROTOCOL.md)。']
    (docs/'M5_1_FINAL_CONCLUSION.md').write_text('\n'.join(final)+'\n',encoding='utf-8')
    print('FINAL_RESEARCH_REPORTS_WRITTEN','pilot',pilot_runs,'online',full_runs)


if __name__=='__main__':main()
