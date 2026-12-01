# M2固定预算开发基线协议

执行更新（2026-11-30）：下述预定GPU步骤现已实际完成，结果见M2_GPU_RESULTS.md；原协议和原始“未运行”标记作为冻结前记录保留，不再代表当前执行状态。

状态：离线准备中，真实GPU基线尚未验收。用户本轮要求先推进下载和离线准备，暂不安排GPU；以下GPU命令是后续执行说明，不代表已经运行。

## 固定模型与来源

VASE源码固定`1e821a5d45d2d37d673e2055b3a6ed71d07815b8`，逐文件SHA见加载器和上游适配说明。MedGemma继续原定4B-IT、BF16，不量化；NLI为DeBERTa V2 xlarge MNLI、FP32；GREEN为原上游RadLlama2版本、独立环境FP16。模型revision及生成参数见`configs/m2_baseline.json`，它标记为未完成GPU验证，不是成绩文件。

普通LogitsProcessor的观察位置、慢tokenizer special IDs、聚类覆盖规则与参考函数见`M2_UPSTREAM_ADAPTATIONS.md`。没有使用字符串匹配聚类或自创SE/VASE公式替代官方流程。

## 数据冻结与隔离

VQA-RAD固定HF revision `bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9`。先校验train/test parquet的官方SHA256，对图像编码字节和解码RGB分别哈希，报告真实交集。

开发样本仅来自训练部分，排除所有与test解码图像哈希相同的图像，再按原上游answer.lower()非yes/no筛选开放式问题；每张图像取原始行序第一条开放式问题。对排序后的图像哈希用seed42打乱，固定20张不同图像。数量不足则明确失败，不从test补齐，不按模型回答/标签好坏挑样本。

`data/m2_development/manifest.json`仅包含sample_id、原训练行、question、图像路径和哈希；`offline_references.json`另存参考答案，只有GREEN离线程序读取。生成runner拒绝额外answer字段、重复图像、未冻结的split和损坏图像。test的答案不用于选择问题、阈值、参数或报告正式指标。

这是训练集派生且与test图像分离的开发协议，与论文的原始test协议不同，不能直接比较数值。精确字节/RGB哈希不能证明排除了所有视觉近重复，后续正式评估仍需进一步审计。

本轮真实审计已确认：train1793行/313张图像，test451行/203张图像，跨split相同图像202张（编码和RGB哈希均为202）。排除test图像后，具有开放式问题的训练独立图像91张；已冻结20张，与test的RGB哈希交集0。该审计不使用test答案选择/调参。

## GPU采样与等效性（未运行）

使用同一冻结开发manifest的首个样本，辅助候选总数保持10，分别以batch1/2/5/10分块。full模式保留并堆叠HF处理后的词表scores，调用上游token logprob函数；stream模式只保留一个时间步词表概率，在实际token已确定后抽取，返回原scores不改变采样。

每种配置各使用独立进程，记录加载、首调用、同进程重复调用、完整参数、token IDs、token logprobs、generate调用数、峰值allocated/reserved。full/stream使用相同seed/key/batch，比较必须token IDs完全相同、有效logprobs在rtol/atol 1e-6内一致。CPU随机小模型测试只验证HF接口与数学路径，标记simulated=true，不替代此项真实MedGemma检查。

不同batch分块会改变随机数消耗，不强求跨batch同token。各模式的失败/OOM也保留，禁止悄悄减少10条预算或量化。full参考在MedGemma设备上保留完整scores并执行原提取函数；原始主程序还会搬至NLI设备，因此不把该profile的跨设备耗时解释为论文原始效率。

```bash
# Run only after explicitly arranging an idle GPU. Load private path variables first.
MEDTRUST_PY="$MEDTRUST_ENV_ROOT/medtrust-m1-py311/bin/python"
export CUDA_VISIBLE_DEVICES="$MEDTRUST_MEDGEMMA_GPU_UUID"
"$MEDTRUST_PY" scripts/profile_sampling.py \
  --manifest data/m2_development/manifest.json --model-dir "$MEDTRUST_MODEL_DIR" \
  --batch-size 1 --score-mode full --output outputs/m2/profile-b1-full.json
"$MEDTRUST_PY" scripts/profile_sampling.py \
  --manifest data/m2_development/manifest.json --model-dir "$MEDTRUST_MODEL_DIR" \
  --batch-size 1 --score-mode stream --output outputs/m2/profile-b1-stream.json
"$MEDTRUST_PY" scripts/compare_sampling_profiles.py \
  --full outputs/m2/profile-b1-full.json --stream outputs/m2/profile-b1-stream.json \
  --output outputs/m2/profile-b1-equivalence.json
```

其余batch2/5/10按同一命令显式改变batch和输出名，分别保留结果。没有成功配对时不能登记等效性成立。

## 完整21候选基线（未运行）

每例1主回答（temperature0.1）+10原图候选+10独立扰动图候选（两组temperature1.0）；三组max_new_tokens200、top_p0.9、num_beams1、use_cache=True。保留HF默认继承参数，不把M1 greedy/max96配置混入基线。

原图/扰动、候选生成、NLI双向聚类、SE/VASE/RadFlag计算分别计时和计数。NLI使用原始get_semantic_ids/check_implication，不用付费API；保存每方向调用的耗时、label和显存。生成过程不读参考答案。出错样本记录traceback，不写有效分数；恢复必须同数据、源文件指纹和参数，保留每次失败历史。

```bash
export CUDA_VISIBLE_DEVICES="$MEDTRUST_MEDGEMMA_GPU_UUID,$MEDTRUST_NLI_GPU_UUID"
"$MEDTRUST_PY" scripts/run_fixed_baseline.py \
  --manifest data/m2_development/manifest.json --medgemma-dir "$MEDTRUST_MODEL_DIR" \
  --nli-dir "$MEDTRUST_NLI_DIR" --batch-size 1 --score-mode stream \
  --output-dir outputs/m2/fixed-development
```

只有真实采样等效性先验证通过后，才选择可运行的batch/score模式开展开发集完整流程。

## GREEN与官方指标（未运行）

独立环境名medtrust-m2-green-py311；主环境的torch/Transformers不降级。GREEN按固定源码包运行，单GPU、batch1、FP16、max_length2048，关闭额外summary；复用其原始提示、解析器和compute_green，不替换为正则近似评分器。模型原卡声明针对胸部X线放射报告，应用于短VQA，尤其MRI/CT，存在显著域外代理评估局限。

上游将question分别拼接参考/预测后调用GREEN。原始analysis、None/解析失败和技术缺失全部保留。错误代理标签为GREEN<1.0，不能称为临床真值。SE/VASE原始高分为高风险；RadFlag高分为支持度，评估时先同上游min-max归一化再反向。AUROC为错误正类的排序指标，只有一个类别时N/A并注明原因。

已实际核查原解析器：缺少类别section时可能返回0而非None。保留其官方0分参与官方标签/指标，同时单独报告parse_warning及原始analysis，不能将这一0自动解释为医学回答错误。None/非有限值才作为缺失分数单独计失败；不靠修改标签规则使AUROC可计算。

AUG严格调用原compute_aug：按风险升序，0--100%共101个覆盖点，取int(coverage*n)样本的GREEN均值，零样本点置0，梯形积分。它不是AUPRC或风险曲线AURC。小样本会受取整、并列风险顺序和GREEN标签退化影响；不为获得可计算AUROC而调整阈值或挑样本。

```bash
export CUDA_VISIBLE_DEVICES="$MEDTRUST_GREEN_GPU_UUID"
MEDTRUST_GREEN_PY="$MEDTRUST_ENV_ROOT/medtrust-m2-green-py311/bin/python"
"$MEDTRUST_GREEN_PY" scripts/run_green_offline.py \
  --references data/m2_development/offline_references.json \
  --baseline-dir outputs/m2/fixed-development --model-dir "$MEDTRUST_GREEN_DIR" \
  --output outputs/m2/green-development.json
"$MEDTRUST_PY" scripts/evaluate_fixed.py --baseline-dir outputs/m2/fixed-development \
  --green-results outputs/m2/green-development.json --output outputs/m2/development-metrics.json
```

报告请求数、完整成功配对数、模型失败、GREEN解析失败、缺失预测、各阶段耗时/显存及原始分数方向。指标仅作开发链路检查，没有最终测试成绩、置信区间或可靠性提升声明。原始图像、问答、候选、分析与机器日志保留忽略目录，公开文档只记录许可允许的汇总。本轮不推送GitHub。
