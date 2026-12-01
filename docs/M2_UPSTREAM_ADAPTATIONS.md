# M2上游复用与必要适配

2026-11-30验证更新：四组真实MedGemma full/stream配对、20例完整基线和GREEN已通过；真实候选原始评分块对照最大差0。下文“暂不安排GPU/待验证”记录此前实施边界，最新结果以M2_GPU_RESULTS.md为准。

固定VASE commit为`1e821a5d45d2d37d673e2055b3a6ed71d07815b8`。本文件记录代码事实与适配边界，不代表已完成真实模型复现。

## 来源与加载

`src/medtrust/upstream/vase.py`按完整文件SHA256检查单独取得的上游快照，Windows CRLF仅归一为LF。选择编译原始AST定义，不执行整模块import或`main_pred_hallscore`：

- `main_hall_det.py`：AddGaussianNoise、AddPoissonNoise、get_messages、get_sequence_log_logits，以及主函数中的两组transform赋值。
- `SeEntLib/uncertainty/uncertainty_measures/semantic_entropy.py`：BaseEntailment、EntailmentDeberta、get_semantic_ids、logsumexp_by_id_pt、predictive_entropy_rao_pt。
- `SeEntLib/demo.py`：get_sentence_semantic_entropy_w_semantic_ids。
- `hall_det_eval.py`：compute_aug。

这些函数体不改写。NLI所需定义不依赖顶层导入的OpenAI、evaluate或通用LLM类，因此不执行无关导入，不建立付费API客户端。没有安装OpenAI来掩盖导入问题，也没有给sys.modules塞假OpenAI模块。上游保留原始许可，未把其完整源码再分发到公开src目录。

数值参考路径直接执行原主流程从num_support_samples到ViSeEnt的完整AST块，包含原始词表scores堆叠与token筛选。项目路径使用已收集的token logprobs；两者对照而不是只测试公式自洽。

## 严格保留的行为

- 系统提示为“You are a medical image analysis expert.”，question前缀保留上游“based on the provide images”的原文。
- 原图Resize512×512；扰动顺序和所有torchvision默认参数来自上游赋值，不根据论文重新写一套变换。
- VASE profile使用use_fast=False，并与上游相同地额外注册换行和end_of_turn；与M1快tokenizer smoke profile明确区分。
- 主回答temperature0.1，原图/扰动辅助temperature1.0；top_p0.9、max_new_tokens200、num_beams1、use_cache=True、pad_token_id=eos。保留并记录模型/HF继承的其他默认生成参数，不默认top_k禁用。
- get_semantic_ids采用strict_entailment=False，双向NLI；保留循环中可能覆盖已赋值候选ID的原始行为。不能把自行改成并查集/传递闭包的聚类称为官方实现。
- 概率为`log(softmax(policy_processed_scores))`，不是原始logits的归一化概率，也不直接把已处理scores当logprob。排除实际special IDs后按平均token logprob长度归一化，使用原始helper聚合。
- CPU实测固定MedGemma快照的GenerationConfig继承top_k=50；VASE profile special IDs包括107换行与106结束符。原512×512图像经官方processor处理为896×896模型输入，不绕过该处理。
- VASE保留全局语义ID空间，alpha1.0，p+(p-p_noisy)后再softmax；不截断负值或改成比例归一化。RadFlag分母仅10条原图候选。

## 工程改动与待验证点

1. 模型和数据使用本地校验快照、不可变revision；替换硬编码token和cuda编号，不改模型或量化。
2. 采样key包含base seed、样本/阶段、batch及offset；同配置可重放，不在每次顺序生成时重置同一个seed。扰动独立设置可重放seed。不同batch分块消耗RNG不同，不声称候选token逐项相同。
3. Transformers4.53.3的普通自定义LogitsProcessor位于采样warper之前；stream收集器明确追加到完整processor列表之后，返回原scores不改采样。下一步获取实际token，再保留所选logprob，仅暂存一个时间步词表矩阵。
4. full模式保留官方generate scores，stream模式不保留整个时间序列。必须同输入/同seed/同batch比较token IDs及logprob；CPU小模型只能证明HF hook/数学路径，不替代真实MedGemma等效性。
5. NLI加载/计数包装委托原check_implication，固定FP32，不擅自半精度或截断。GREEN独立环境，复用原包解析器；batch1和关闭额外summary仅是资源/输出设置，实际分数需运行验证。
6. 本轮用户暂不安排GPU，真实batch1/2/5/10、NLI和GREEN基线均保留未验收；没有以低预算、替代模型或规则标签补齐结果。
7. 空候选、空有效token或非有限概率明确失败，保留已完成chunk、尝试调用数和异常；不让上游边界NaN冒充有效风险分数。这是失败处理差异，不改变正常输入公式。
8. GREEN原parse_error_counts在未找到类别时返回零计数，compute_green因此可将完全无结构文本记为0，并非None。本轮CPU解析夹具已实际暴露这一行为。保留原始0分和analysis，另标记缺少必要section为parse_warning；官方指标保留这些0分，同时报告警告数，不将它们直接解释为医学判断正确。None/非有限值单独计技术失败。section检查不保证所有计数解析或医学内容正确。
