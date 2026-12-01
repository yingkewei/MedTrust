# RA-VASE V2详细设计与原型边界

2026-12-02；基于[离线分析](M3_1_REPLAY.md)。这是供审阅的V2方案，**未选定稳定阈值、未完成GPU验证，不是已验收算法**。原M2固定实现、M3 V1及旧校准不覆盖。

## 1. 两个独立控制器

预算控制器回答“继续生成是否值得”；风险控制器回答“当前回答是否达到接受标准”。二者分别输出：

| 输出 | 含义 |
|---|---|
| budget_action | continue_unstable / continue_missing_signal / continue_unfrozen_rule / stop_stable / stop_max_budget |
| raw_ranking_score | 当前预算的原始风险，保留预算与评分定义 |
| calibrated_risk | 冻结验证映射的经验风险值；缺映射为null，不称诊断正确概率 |
| answer_action | accept / refuse / unverified，独立于预算动作 |

可以在11候选停止并拒答，也可以用满21仍拒答。缺少已冻结的规则时继续到最大预算；缺少校准时只给unverified，不能自动接受。保留原0.2错误代理目标，不以放宽目标换早停。

```mermaid
flowchart TD
  A[主回答1 + 原图5 + 扰动5] --> B[对已生成的5候选探针及11候选分别聚类]
  B --> C{冻结的计算稳定规则通过?}
  C -- 否或尚未冻结 --> D[追加原图5 + 扰动5并重聚类21]
  C -- 是 --> E[停止计算于11]
  D --> F[独立预算/停止路径风险映射]
  E --> F
  F --> G{有有效校准且通过接受约束?}
  G -- 是 --> H[接受]
  G -- 否且有校准 --> I[拒答]
  G -- 无校准 --> J[未经可靠性验证]
```

停止只减少风险估计预算，不会修改主回答。医学VQA错误率可能保持不变；应比较风险排序和相同覆盖率/风险下的选择能力，而非宣称主回答更准确。

## 2. 候选与稳定性探针

保留V1生成预算`1+2+0 → 1+5+5 → 1+10+10`。新增V2生成预算`1+5+5 → 1+10+10`；两组辅助均以batch5优先，共3次或5次generate。

V2在11时尚无11→21风险变化，因此不能用这个未来差值决定11是否停止。原型使用已生成11条中的`p0,o0,o1,v0,v1`作为**5候选特征探针**：先对这5条精确聚类，再对当前11条精确聚类，比较二者。两者都来自已生成batch5，**不是另生成一个batch2**。新增NLI开销须计入计时。

候选信号为：分别对齐后的原图JS和扰动JS、VASE绝对差、原图对主回答支持比例绝对差、原图辅助平均有效Token LogProb绝对差、所有旧候选同簇关系翻转比例。各项只作简单同时满足的门控，不训练神经路由器。当前网格及结果见重放文档；没有正式选中的阈值。

对齐使用“当前子集的上游分区”，而非数字ID相等或全预算预知ID。概率权重沿用已有有效Token LogProb的长度归一化和softmax。探针稳定只能表示已见样本的稳定，不保证未来无新簇；验证集已有反例。因此停止后的风险校准必须覆盖这一选择过程。

## 3. 全局索引、分块和随机种子

标识保持`p0,o0..o9,v0..v9`。全局候选计数、组内索引、扰动种子及chunk边界是显式计划。V2两阶段chunk为：`p0`、`o0:5`、`o5:10`、`v0:5`、`v5:10`；动态按阶段取尚未完成的chunk，固定方法按自己的预算取相同chunk。

生成配置seed由`base_seed + sample_id + group + chunk_start + chunk_size`的既有SHA派生器生成；传给原MedGemma适配器后，再用其原SeedStream规则计算并核对actual_seed。键不含方法名、路由结果、阶段序号或进程调用计数。主回答种子不受辅助batch影响。扰动种子由base_seed、sample_id、扰动索引独立派生。CPU测试验证计划一致性，**尚未验证不同真实GPU运行的Token级复现**。

禁止切开已预声明chunk、重复完成候选或在失败后静默重试。同一个batch5画像与相同chunk seed是固定/动态对比的必要条件；batch1与batch5的RNG消费不同，不承诺跨batch Token相同。若测试V1形状的新版chunk方案，2+3+5的原图chunk属于独立profile，不能与5+5混称相同采样。

原`progressive.py`多候选硬编码42和`run_m3_experiment.py`固定seed/batch/预算仍作为**历史V1**保留。V2的`sampler.py`复用其prepare/telemetry，覆盖生成入口；所有chunk实际seed都来自计划，不再使用多候选默认42。官方视觉编码器、tokenizer、generate和Stream采分逻辑均复用现有适配器，没有重实现。

## 4. 校准、排序和拒答

不同预算的VASE原始值不直接混合排名。固定预算分别报告raw排名；动态报告各停止层raw排名，以及按验证集冻结的停止路径映射得到的全局校准排名。没有有效跨层映射时，全局动态AUROC/AP/AURC应标N/A，同时可以报告所有病例共同具备的固定11原始风险作为辅助诊断。

校准必须考虑“为什么停在11”，不能把无条件11候选PAV映射冒充经过稳定选择后的风险。若早停层样本不足，保留null/拒答，不以插值或复杂模型补成看似精确的概率。原型校准接口绑定实验指纹、停止预算、validation来源和frozen标记；规则变动、active seed变化或采样配置变化需要重新验证并冻结对应校准。

PAV只是候选校准方法。原始排序始终保留，不要求PAV提高AUROC。若后续研究更简单的校准，也须先在开发/验证集确定；本轮没有训练新的校准器或借旧40例标签调参。

## 5. 代码与可执行范围

| 新文件 | 职责 |
|---|---|
| `research/m3_1/v2.py` | 不可变chunk计划、共空间JS、稳定门控、独立风险决策、版本指纹 |
| `research/m3_1/sampler.py` | 复用真实MedGemma/VASE组件，按chunk计划生成、核对actual seed及HF策略 |
| `research/m3_1/engine.py` | fixed11/fixed21/dynamic共用的两阶段内核；精确子集聚类与可选有向缓存；探针成本单列 |
| `research/m3_1/plan.py` | 读取多seed配置，导出逐阶段计划与指纹，不加载模型 |
| `research/m3_1/analyze.py` | 真实旧候选CPU重放及开发/验证网格，不把旧40例用于搜索 |
| `research/m3_1/review.py` | 私有人工核对HTML，不自动产生医学标签 |
| `configs/m3_1_v2.json` | 三个预声明seed及预算/分块/采样/模型版本；budget_rule和calibration均null |

独立实现暂放`research/`而非AGENTS默认的`src/medtrust`，原因是旧`source_fingerprint()`会hash全部`src/**/*.py`，新增文件也会让旧冻结校准失效。用户要求保留V1可复现优先；没有修改旧指纹算法或伪装为旧版本。正式安装接口的迁移应在后续版本化方案中单独处理。

新指纹包括完整配置（含规则与模型精度/版本）、active seed、数据/协议freeze SHA、旧src指纹及V2逐文件SHA。运行计划命令：

```powershell
.venv/Scripts/python.exe research/m3_1/plan.py --sample-id plan-example --output outputs/m3_1/v2-plan.json
.venv/Scripts/python.exe -m unittest discover -s tests -p test_m3_1.py -v
```

本轮3个seed只是已验证的**CPU计划**，不是3个seed模型实验。新内核可对接原真实适配器，但正式GPU运行器的分片、设备预检、协议/校准artifact核验和证据打包尚需集成验收；不能将可调用API称为完成GPU部署。NLI仍是原FP32 DeBERTa，模型与上游版本不变。
