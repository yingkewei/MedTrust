# 04 自主扩展设计（拟验证假设）

## 基础与贡献边界

VASE 的核心是通过弱图像变换放大视觉输入影响后进行语义不确定性估计。SE、VASE、已有 RadFlag、GREEN 不属于本项目原创贡献。简单包装 MedGemma 或给 VASE 增加 GUI 也不是算法创新。本项目拟贡献可评测的动态推理策略与额外局部敏感性检查，并实现系统化集成；是否具有论文级新颖性尚需独立文献检索。

## A. Risk-Adaptive Inference（P0，核心）

假设：简单样本无需固定高预算多次生成；难样本需要增加采样和视觉核查。初始候选预算 n0=3，最大 nmax=10，均为待验证候选值（与官方基线实际参数分开记录）。用低预算语义熵或候选一致性、可用置信信号判断是否继续采样。低风险结束，中高风险在预算内追加候选并执行完整 VASE；最终风险超阈值、模型异常或证据明显不充分时拒答。

可用的语义熵概念为 H=-sum_k p_k log(p_k)，p_k 代表语义等价类概率；实际语义聚类和概率估计遵循所选上游实现。不可把自行实现的简单字符串熵标记为官方 SE/VASE。

M1 核查补充：固定上游实际为1条主回答、10条原图候选、10条扰动图候选。后续动态策略必须分别管理 `n_original` 和 `n_perturbed`，总生成量为 `n_primary+n_original+n_perturbed`；两组追加采样、图像处理和模型调用都计入预算。上文3/10是未验证设计值，不能解释为官方完整21条流程的总预算。本轮只记录此要求，不实现动态路由。

路由伪代码（设计草案）：

```text
candidates = generate(n0)
s0 = cheap_risk(candidates)  # 与上游接口及 score direction 对齐
if valid(s0) and s0 <= t_low:
    return accept_or_abstain(candidate, calibrated_cheap_policy)
while budget_remaining and need_more_evidence:
    append_new_candidates()
    evaluate_vase_if_required()
    stop_when_policy_allows_or_budget_exhausted()
if available_final_risk and calibrated_final_risk <= t_accept:
    return selected_candidate
return abstain_with_reason
```

低预算与高预算分数必须独立校准；不直接用同一未校准阈值比较。复用候选仅在采样配置、图像与 scorer 兼容时允许；记录真实计算代价。如果上游一次性批量评分无法拆分，先实现“两阶段 3 vs 10 预算”而非复杂逐次停止，重复计算也应计入耗时。

## B. Local Counterfactual Consistency（P1）

VASE 已使用弱图像变换，因此额外扩展不只是重复模糊/噪声。针对空间区域，提出低分辨率网格遮挡或局部弱模糊并检测原答案的稳定性。控制全局扰动强度、随机区域/同尺寸对照，避免改变有效医学语义。对目标局部区域与等面积其他区域进行反事实比较，计算候选语义一致性下降、答案变化或条件 logprob 差（若可用）。

具体首版：2×2 或 3×3 网格；仅在高风险样本启用；记录图像处理参数、区域坐标、答案相似度、额外耗时。绘制敏感性区域叠加图，标注“模型扰动敏感性，不是病灶定位或医学证据”。避免全遮挡造成分布外输入后误作可靠性证明。图像不变但错误的回答、图像轻微扰动导致正确回答变化，均可能出现，不能仅靠一致性确认正确。

探索将局部信号与 VASE 组合：验证集上将方向统一为 higher_is_risk、校准尺度后，用简单固定权重或轻量 logistic regression；无足够校准数据则不学习复杂融合模型。原始分数单独保留，比较 VASE 与 VASE+局部信号的 AUROC/AUPRC、覆盖率、计算开销。若 GEMeX 有合法可用定位标注，可独立评估区域重叠（IoU/pointing game）；无标注则仅报告敏感性，不宣传定位精度。

## C. Risk-aware response & audit（P0）

根据验证集阈值输出 answer/abstain/error；风险等级不是诊断概率。候选答案选择固定规则（先使用首个生成答案，或在验证集明确语义簇选择策略，所有基线保持一致）。二次生成不保证降低幻觉；避免“重试直到回答看起来正确”。记录每次调用、分数、终止原因；高风险拒答显示需要人工复核，不直接建议具体诊疗。

## P2 可选扩展

在完成 P0/P1 和评测之后择一：GEMeX 定位测试、LLaVA-Med 跨模型验证、医学图文 RAG。RAG 只能使用合法独立检索库，不得检索测试参考答案；专家工具不作为第一版必需功能。
