# M2 Fixed-budget VASE Implementation Plan

执行结果（2026-11-30）：所有本轮GPU待办已完成：batch1/2/5/10 full/stream真实配对通过，20例21候选+NLI+SE/VASE/RadFlag+GREEN及指标完成，20例原始评分块对照差0。见docs/M2_GPU_RESULTS.md。下方复选框保留离线准备阶段的历史进度，不再表示最新验收状态。M3以后未开发，GitHub仍等待用户确认。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 固定官方VASE源码，完成真实1+10+10候选的SE/VASE/RadFlag及独立GREEN开发集评估，不实现M3或UI。

**Architecture:** 按固定文件SHA选择加载上游实际函数，绕开无关OpenAI顶层导入；现有MedGemma新增官方采样profile、完整scores参考模式及逐步概率收集模式。NLI使用另一GPU、原始FP32推理；GREEN独立环境、独立离线输入。候选生成不读取参考答案。

**Tech Stack:** 现有Python3.11/PyTorch2.6.0+cu124/Transformers4.53.3；上游torchvision扰动；DeBERTa MNLI；独立GREEN/PyTorch2.5.1/Transformers4.40.0；PyArrow/scikit-learn；unittest。

沿用用户已授权的当前会话直接实施。未安装superpowers执行技能，不切换任务或创建子代理。逐步更新本计划和实施状态；本轮不提交/推送，完成后等待用户确认。

## Task 1: 固定来源、许可、授权、路径

**Files:** docs/UPSTREAM_LOCK.md、docs/IMPLEMENTATION_STATUS.md、configs/m2_baseline.json；原始元数据在gitignored outputs/m2/metadata。

- [x] 核对本地external/VASE HEAD=1e821a5d45d2d37d673e2055b3a6ed71d07815b8并阅读实际主流程、demo、semantic_entropy、hall_det_eval。
- [x] 官方API取得NLI revision=2b65bccdedcead4bc685988bcc30153d4922a789、MIT及SHA256；GREEN revision=832389d56bbd45a36bbd61dfa4f0be76e99f1dad、llama2及SHA256；数据revision=bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9、CC0。
- [x] 用户确认旧token已撤销并换新，允许下载NLI/GREEN且已接受GREEN/Llama2条款；不读取token。
- [x] 终端认证后已核对GPU/磁盘/路径，完成官方CDN下载与8个LFS SHA256核验；SSH中断恢复后最终证据ZIP已取回并验证。用户明确本轮先离线准备、不安排GPU。

## Task 2: 上游函数复用与数学对照

**Files:** src/medtrust/upstream/vase.py、src/medtrust/scoring/fixed.py、tests/test_vase_reference.py、scripts/check_vase_equivalence.py、docs/M2_UPSTREAM_ADAPTATIONS.md。

- [x] 按固定文件SHA选择编译原始定义，不执行无关顶层导入；上游文件无修改。
- [x] 从main_pred_hallscore原始AST取得两组transform赋值，未重写顺序/默认参数。
- [x] 固定CPU数值夹具对照原始评分块，核对token logprobs、SE分布、VASE对齐、RadFlag，另覆盖原聚类覆盖规则及官方AUG；真实MedGemma对照另列待办。

```python
torch.testing.assert_close(streamed_selected, original_selected, rtol=1e-6, atol=1e-6)
assert project_ids == original_ids
torch.testing.assert_close(project_se_distribution, original_se_distribution)
assert abs(project_vase - original_vase) < 1e-6
```

CPU数值夹具仅验证算法；报告test_type=algorithm_fixture，不能当作医学模型结果。运行：`python -m unittest discover -s tests -v`及服务器`python scripts/check_vase_equivalence.py`；期望通过或明确异常，不伪造通过。

## Task 3: 多候选、RNG、策略scores与显存

**Files:** src/medtrust/models/medgemma.py、src/medtrust/models/sampling.py、src/medtrust/randomness.py、tests/test_sampling.py、scripts/profile_sampling.py。

- [x] 保留M1 profile；VASE慢processor、additional special IDs、原文prompt及Resize512配置已实现，CPU真实文件处理/拼接检查通过，继承top_k=50；GPU模型生成未验证。
- [x] 实现base seed/样本/阶段/调用序号子种子及契约测试；M1接口首调用保持原seed、后续派生，VASE chunk使用SeedStream，不强求跨batch同token。GPU采样仍未验证。

```python
import hashlib
def derive_seed(base, key):
    payload=f'{base}:{key}'.encode('utf-8')
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big') % (2**63-1)
```

- [x] 实现full原始scores参考和stream收集；随机小型CPU模型的同输入/seed/token/logprob接口测试通过。该结果标记合成夹具，不作为MedGemma验收。
- [ ] 在相同输入、相同batch、相同seed下运行完整/收集两模式，要求生成token IDs完全相同、选中token logprobs与分数一致，处理EOS padding和special IDs。
- [ ] 对batch1/2/5/10分别实际测量首/重复调用、allocated/reserved、OOM与请求/完成数；任何OOM保留失败，不静默改预算或量化。

## Task 4: NLI与数据

**Files:** src/medtrust/models/nli.py、scripts/prepare_vqarad.py、src/medtrust/data/development.py、tests/test_development.py。

- [ ] 固定官方NLI tokenizer/model本地路径，FP32、eval/inference_mode，委托上游check_implication；不安装或调用OpenAI API。
- [ ] 核对label映射0 contradiction/1 neutral/2 entailment，记录每方向forward、token化、耗时和显存；真实21文本聚类对照。
- [x] 固定parquet官方SHA256通过，真实审计313/203张图像、202张交集；训练部分排除test图像后91张可选，冻结20张独立开发图像、与test精确交集0。
- [x] 生成manifest与offline references分离，loader拒绝answer字段/重复图像/损坏文件；seed42固定选择，不按模型结果挑样本。

## Task 5: 完整基线与GREEN离线评估

**Files:** scripts/run_fixed_baseline.py、scripts/run_green_offline.py、scripts/evaluate_fixed.py、requirements/m2-green.txt、docs/M2_EXPERIMENT_PROTOCOL.md。

- [ ] 固定预算1主回答+10原图+10独立扰动；主temperature0.1、辅助1.0、top_p0.9、max_new_tokens200，记录完整实际GenerationConfig（包括继承top_k等默认值）。
- [ ] 分离候选生成、扰动、NLI、SE/VASE计算日志；逐样本原子写入，异常不填有效分数，支持从完成记录恢复。
- [x] 独立medtrust-m2-green-py311环境已安装、pip check通过；未降级主环境Torch/Transformers。GREEN模型forward仍未运行，batch1/FP16/max2048仅为已准备入口。
- [ ] 单独离线JSON输入refs/hyps，GREEN原始analysis与parse failure保留；错误标签green<1.0，高风险方向SE/VASE原向、RadFlag反向，min-max及101点AUG对照官方compute_aug。单类AUROC明确N/A。
- [ ] 开发集指标仅为流程验证，不与论文最终测试结果等同；GREEN为报告评估代理，不是短VQA临床真值。

## Task 6: 收尾

**Files:** docs/IMPLEMENTATION_STATUS.md、docs/UPSTREAM_LOCK.md、docs/M2_UPSTREAM_ADAPTATIONS.md、docs/M2_EXPERIMENT_PROTOCOL.md、THIRD_PARTY_NOTICES.md。

- [ ] 汇总真实成功/失败、耗时/显存、版本、分块等效性、图像泄漏审计与开发指标；保留未完成项，不掩盖阻塞。
- [x] 公开文件路径/凭证模式扫描无发现，私有材料继续忽略，`git diff --check`通过；官方wheel哈希清单已从实际报告整理。
- [ ] 汇报并等待用户确认后再推送；不实现动态路由、局部视觉扩展、Gradio、RAG或Agent。
