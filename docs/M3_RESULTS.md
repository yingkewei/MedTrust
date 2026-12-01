# M3首轮真实结果与未完成项

> 历史首轮记录：本页保留当时状态。后续独立校准及40例六条件真实实验已经完成，最新结论见[M3_FAIR_RESULTS.md](M3_FAIR_RESULTS.md)，当前实施状态以IMPLEMENTATION_STATUS.md为准。

日期：2026-12-01。基于已验收M2提交c1f926c；本轮尚未提交/推送。结论是工程完整性修复、三预算真实候选重放和两例GPU技术验证通过，M3正式算法性能验收尚未完成。没有把模拟数据、离线重放或无校准的拒答检查当作动态加速实验。

## 源码完整性与CPU验证

已核实旧`.gitignore`中的`data/`匹配任意深度，导致原有`src/medtrust/data/__init__.py`、`development.py`没有进入c1f926c。改为根目录`/data/`，同时锚定其他数据/模型/输出目录规则，补齐原源码；保留已有固定预算`scoring/fixed.py`，未改变基础模型与精度。

本地40项单元测试通过。独立克隆检查使用临时Git index/tree/commit对象，不移动真实HEAD，也不提交到分支；克隆中用`python -S`关闭site packages，`PYTHONPATH`仅指向克隆的src，验证导入路径。最终克隆40项，38通过、2项因未下载上游快照明确skip、0失败；私有记录为`outputs/m3/clean-clone-tests.log`。服务器源文件导出环境40项测试无失败、1项因无.git而跳过；本地真克隆执行该Git忽略规则检查。

CPU合成NLI夹具只验证有向关系、原始语义ID覆盖、候选账本、校准来源、指标和拒答边界，不属于真实医学性能结果。

## 20例真实M2前缀重放

输入为M2的20例、420条真实生成、Token LogProb、1778次实际NLI调用日志和GREEN评估。1778条调用含1332个不同有向关系。每个预算从当前候选子集重新执行固定上游`get_semantic_ids`，完整semantic_ids仅在最后用作相等断言，不输入前缀聚类。

首次Stage2只能重放19例，保留了缺失记录。随后用相同固定DeBERTa FP32真实补充4个有向判断，实际forward也是4次。补全后缓存1336条，三个预算均为20/20，2614次关系请求全部可重放，未再调用GPU。完整预算与原M2评分的最大绝对差为3.0413458418365735e-7；独立float64计算与原float32存在此数值差，未修改固定基线。

| 与GREEN错误代理的Spearman关联 | Stage1 原2/扰0 | Stage2 原5/扰5 | Stage3 原10/扰10 |
|---|---:|---:|---:|
| SE | 0.1661 | 0.1229 | 0.0851 |
| VASE | 不适用 | 0.1608 | 0.2175 |
| 主回答同簇支持比例 | -0.2670 | -0.1713 | -0.1522 |
| 原图辅助平均Token LogProb | -0.2655 | -0.2655 | -0.3717 |
| 原图辅助平均有效Token长度 | 0.2659 | 0.3186 | 0.3540 |
| 主回答平均Token LogProb | -0.0285 | -0.0285 | -0.0285 |

GREEN错误代理正类12/20。所有关联是20例、单seed的描述统计，未做显著性或泛化声明。主回答temperature=0.1，辅助temperature=1.0；这里的LogProb来自生成策略处理后的scores，不是原始模型logits，不能混为同一概率尺度。

分析支持继续验证用户提出的2/0→5/5→10/10方案，但不足以证明该预算最优。主回答LogProb信号很弱；不把它单独作为接受依据。辅助LogProb和长度可能受问题难度、措辞和回答风格混杂，先作审计特征。没有在20例上拟合正式阈值，也没有把完整VASE阈值挪给低预算。

这些是已生成候选的前缀重放，未模拟提前停止后的GPU耗时。记录的offline_cpu_analysis_s不代表在线速度，不能据此称为加速。

## 图像审计与划分状态

真实读取固定版本VQA-RAD图像；官方test只读取image列，未读取测试答案。保留原20张开发图像，对剩余71张以seed=7301生成30验证/41内部测试proposal：

| 检查 | 实际结果 |
|---|---|
| 训练独有开放式候选图像 | 91张；与官方test精确RGB哈希交集为0 |
| 内部dHash距离≤4候选对 | 1对；不跨当前proposal分区，归一尺寸RGB并不相同 |
| 与官方test的近重复候选对 | 3对 |
| 问题文字提及的模态 | unknown 71、MRI 9、XRAY 7、CT 3、CT+XRAY 1 |
| 正式冻结 | 否；modality_verified=false，freeze_allowed=false |

dHash只用于筛查，不证明同患者、同病例或真重复；文字提及也不是已核实图像模态。未因自动审计结果删除图像或强行凑配额。需审阅近重复候选和模态后决定是否保留30/41或调整配额；不能把当前proposal称为正式图像独立测试。官方test另报，疑似近重复问题必须披露。

## 两例真实渐进生成与缓存等效性

固定MedGemma BF16、NLI FP32，两个RTX 4070 Ti SUPER，batch1/stream；具体模型revision见UPSTREAM_LOCK.md。GPU资源预检后选择可容纳任务的设备，未终止其他进程、未改环境或量化。每例冷关系缓存，阶段新增候选3、8、10条，累计21条。每个全局ID只生成一次，实际21个生成seed互异；扰动seed、图像哈希、实际Token、LogProb及生成参数均保留。

| 实际记录 | 开发例A | 开发例B |
|---|---:|---:|
| 在线wall time，秒 | 44.1944 | 62.6087 |
| MedGemma生成调用/候选数 | 21 / 21 | 21 / 21 |
| 实际生成调用累计时间，秒 | 41.2890 | 49.1395 |
| 分阶段聚类累计时间，秒 | 2.1264 | 12.5975 |
| 评分和路由累计时间，毫秒 | 0.3392 | 0.4283 |
| 冷缓存后的实际NLI forwards | 31 | 282 |
| 同候选三阶段无缓存对照forwards | 64 | 382 |
| MedGemma峰值allocated MiB | 8323.90 | 8323.92 |
| NLI峰值allocated MiB | 3425.61 | 3425.84 |
| 与fixed.py的SE/VASE最大绝对差 | 0 | 6.8631e-8 |
| 最终动作 | 拒答 | 拒答 |

wall time包含图像读取/Resize、扰动、生成、缓存聚类与评分路由，排除模型校验/加载、后置无缓存验证和GREEN。本次技术检查没有专门执行统一暖机，不能用于公平速度比较。生成字段包含适配器实际调用边界，不能把各分项相加当作独立完整基线。扰动位于实际wall time内，但本次详细检查只单列了image_and_generation_ms，尚未独立测量每次扰动耗时；后续六条件runner须补齐。MedGemma加载峰值9482.06 MiB，高于生成峰值，不能只依据生成峰值安排部署容量。

每stage后置调用同一原始聚类函数、关闭缓存重新计算，语义ID逐项相同。两例合计实际NLI从对照的446次变为313次，减少133次。无缓存对照仅验证关系/聚类和forward数，未重跑整个无缓存策略的独立端到端延迟；这个计数下降不是已验证的整体加速比。

当前没有冻结独立校准器，动作是升级→升级→拒答；不是已验证的早停策略，覆盖率为0不能解释为医学安全。没有对这两条新主回答运行GREEN，不借用M2不同采样输出的标签来计算新策略AUROC或接受错误率。

首次较少记录的技术检查与本次详细检查分文件保留，各2例、42候选；两次合计84条真实生成。初次wall time45.2041/63.7005秒，详细记录不是对同一运行补造计时，也未覆盖初次结果。真实NLI额外对照的调用开销排除在线wall time，保留在原始记录。

## 证据、复现与剩余工作

私有证据包`outputs/m3/evidence.zip`已从服务器取回并核对SHA256：`4116a862dd8251ba55fbc3771c1cbeff8e68b1c1b893c02f89622ec1c6e98fd8`。含真实候选、阶段记录、生成seed/扰动状态、NLI有向判断、环境、源码指纹、初次和详细日志及数据审计proposal；原始问答不提交公开仓库。

CPU可直接运行：

```bash
python -m unittest discover -s tests -v
```

取得固定上游快照和私有M2运行证据后：

```bash
python scripts/analyze_m2_budgets.py --run-dir outputs/m2/gpu_run_20261130 --relations outputs/m3/supplemental-nli.json --output outputs/m3/m2-prefix-complete.json
```

真实技术检查使用既有主环境、两张显存充足的指定GPU、固定本地权重；无需网络下载：

```bash
python scripts/check_ra_vase_online.py --manifest data/m2_development/manifest.json --medgemma-dir models_cache/medgemma-4b-it-290cda5eeccb --nli-dir models_cache/deberta-v2-xlarge-mnli-2b65bccdedce --output outputs/m3/online-technical-new-run.json --count 2
```

正式M3尚未完成：近重复/模态审阅、正式分区冻结、独立验证集逐stage校准、六条件公平比较、独立内部/官方测试和人工答案核对。AUROC、AP、AUG、AURC、风险覆盖及接受错误率的定义已写入M3_EXPERIMENT_PROTOCOL.md，但没有把未运行结果填成数字。下一步先完成数据审阅与分区，再校准及真实六条件实验。两例技术证据支持继续研究；是否有风险收益、早停收益或总体速度收益仍不确定，需要冻结协议后的对照改变这一判断。
