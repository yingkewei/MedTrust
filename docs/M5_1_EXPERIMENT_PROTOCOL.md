# M5.1 实验协议与版本边界

2026-12-03；原始M0—M4结果和产品系统保留。研究执行阶段按原要求不提交或推送；完成后用户另行授权公开源码、聚合结果、图表与GPT审阅材料。本轮不下载数据/模型，不训练或量化。

## 数据完整性与角色

起始Git干净，HEAD为 `8f9ef5b`。197个历史跟踪文件建立逐文件保护清单；M3.1的433个、M4的743个证据文件逐一SHA核验通过。原 `src` 指纹保持 `2cd0f7e52a3c08641fff4f61d0e77f50ba9bd08002bf4d74b695340c5915f311`。

开发20用于规则探索；验证30是多次接触过的验证与校准研究数据。三个seed共享50图，不是150个独立图像。内部40和官方117不进入本轮重放或规则搜索；官方117已启发本方向，不再是Lite未接触确认集。没有新独立数据，也没有新增SLAKE下载。

150条真实21候选记录、3150条候选、150条GREEN标签按cohort/seed/sample三键唯一关联，问题与主回答SHA一致。GREEN仍是短VQA上的报告文本错误代理 `score<1`，不是医学真值。患者独立性未知，人工医学核对仍未完成。

## 离线预算敏感性

seed为42、20261201、20261202；预算为3至21的全部对称奇数预算。每预算重新执行固定上游聚类 `strict_entailment=False`；不截取21候选簇ID。保留原序与原概率。仅缓存真实有向NLI关系，缺失通过固定DeBERTa FP32补齐，未新增MedGemma生成。

原始风险、SE、AUROC、AP、固定上游AUG、同分期望RCC/AURC、分布/簇/支持/Token特征、漂移和seed稳定性分别报告。精确同分和12位小数同分均保留。AUG沿原NumPy同分排序，不能和同分期望AURC混同。

风险差区间按图像配对bootstrap1000次，seed20261203，每次保留同图全部三个seed，再平均seed指标差。区间未校正多预算/规则探索，不构成非劣效或等效检验。

## 开发规则选择与校准

84个单信号规则：初始5/7；VASE、SE、支持度、双组JS、原图平均有效Token LP、长度、簇数；高/低两方向；开发分位数0.25/0.5/0.75。阈值逐seed确定。筛选要求每seed平均候选≤8.8、相对F11 AUROC/AP损失≤0.03、AURC增加≤0.03，按候选数、AUROC和确定性字典序选择。

这些是先于新在线评价确定的探索筛选容限，不能称统计非劣效界值。不同预算原始风险不直接混排；使用不含标签的开发CDF统一为相对秩。比较同样停止数量的随机5/11分配，以及相同总候选数的相邻固定预算混合。它们匹配候选预算，不自动匹配GPU秒数。

PAV逐seed和实际停止层拟合验证数据，完整验证拟合与5折按图像交叉拟合分开；同一图在各seed的折一致。交叉拟合也只是反复使用验证集的小样本诊断。全部None接受阈值原样保存，实际覆盖0、接受错误率N/A，不放宽20%目标。

## 真实GPU工程与性能

固定MedGemma BF16、DeBERTa FP32、Stream概率、原图预处理和扰动、原版本模型及软件。GPU以私有完整UUID显式绑定同一对4070TiSUPER；先检查当前容量和实际BF16矩阵结果，不停止其他项目进程。缓存、临时文件与源码/结果均在批准根目录。

先在冻结开发manifest前6图、seed42运行Direct、固定3/5/7/9、原batch5固定11、匹配2+3固定11、Lite5及强制停止/继续、无缓存消融。另两个seed只在这6图运行固定5、匹配11、Lite5以检查真实多seed候选计划。强制路径是工程证据。

逐项核对匹配计划下Token、有效及全部所选LP（含特殊Token null位置）、seed、扰动SHA、最终聚类及分数；固定评分对照容限1e-6。只比较同分块候选，不要求batch2与batch5相同。记录Generate、NLI真实forward、缓存命中和重复聚类。

工程通过且Lite实测均值优于原batch5 F11后，才扩展开发20与验证30、seed42的受限矩阵。完整在线多seed不自动扩大；其余seed仅pilot/离线证据明确标记。若分块开销已抵消收益，不扩展Lite。若简单固定预算给出更好权衡，保留负面结果并优先固定方法。

计时从单例prepare/I/O起至最终评分/路由止，包括扰动、重复聚类、概率提取和fixed.py检查；加载、暖机、审计写盘、GREEN、HTTP不计入核心。按图像轮换方法顺序。报告均值/中位/P90、真实候选和调用、分项、峰值allocated/reserved显存；配对耗时bootstrap2000次，seed20261203。共享服务器的不确定性仍需披露。

预定目标：平均候选和真实均值延迟各下降20%，同时保留接近F11的AUROC/AP/AURC，并优于候选预算匹配的简单/随机对照。任何一项未达均如实记录，不凭点估计宣布等效。没有新的独立测试时不作泛化成功声明，不仅凭探索成绩接入Gradio。

## 封存与收尾

离线实际source-r01 ZIP SHA为 `d220946ec5b9931da84d2b409f12a63ce5bbb7b83501bdf94fb3620f45b4b097`；在线source-r02为 `cedcbbd7f32937e11dbb154d27189490ddd2378bb69982765bf7f37694db7b2f`。实际规则artifact SHA为 `3d593adda814904acb317e7dd341f5bcceac5212a8ceff6031d0830df7fd2784`。每次真实运行在生成前另保存模型/包、数据manifest、源文件、规则和方法清单的freeze。

失败日志和部分记录不覆盖；不存在模型失败后静默模拟、重试挑最快或修改规则重跑。结束后核验本项目GPU进程退出及显存释放，不影响别的用户。公开仅聚合指标/图表与源码，原始问答、图像、Token、逐例标签、连接信息和内部路径均留私有忽略目录。

## 发布版本与执行快照

见[运行源码绑定清单](m5_1_runtime_source_manifest.json)。在线内核三个文件与实际r02字节一致，停止/评分关键函数AST一致；其他分析与报告、参数校验和发布代码存在后续修改，不能把整个当前提交称为重新通过原GPU矩阵。`audit.py --publication-docs`只额外允许用户授权的README导航改动；历史算法与证据保护保持不变。公开原始数据缺失时不能独立重算全部结果，详见[审阅索引](M5_1_REVIEW_INDEX.md)。

## 复现入口

使用现有获批准的环境、模型和数据；不触发下载。先生成全新的只含源码的导出目录，`source-manifest.json` 是GPU驱动要求的源文件绑定，不手工伪造旧快照身份：

```bash
"$MEDTRUST_ENV_ROOT/medtrust-m1-py311/bin/python" research/m5_1/freeze.py \
  --source-root "$MEDTRUST_CODE_ROOT" --output-dir "$MEDTRUST_NEW_SOURCE"
"$MEDTRUST_ENV_ROOT/medtrust-m1-py311/bin/python" \
  "$MEDTRUST_NEW_SOURCE/research/m5_1/replay.py" \
  --study-root "$MEDTRUST_STUDY_ROOT" --upstream "$MEDTRUST_ROOT/external/VASE" \
  --supplement "$MEDTRUST_SUPPLEMENTAL_NLI" --out "$MEDTRUST_NEW_REPLAY"
"$MEDTRUST_ENV_ROOT/medtrust-m1-py311/bin/python" \
  "$MEDTRUST_NEW_SOURCE/research/m5_1/routing.py" \
  --input "$MEDTRUST_NEW_REPLAY" --out "$MEDTRUST_NEW_POLICY"
```

补充关系来自已核验的固定NLI模型，本轮最终证据包含该artifact。缺关系或缺原上游AUG依赖时，重放输出incomplete并返回非零；不自动补造或联网。需新的真实NLI补评时，显式提供`--nli-model`和已核验设备，仍保存来源。离线脚本可隐藏CUDA，不加载MedGemma。

在新源码快照先运行CPU测试，再用两个已检查的完整GPU UUID运行六图pilot：

```bash
cd "$MEDTRUST_NEW_SOURCE"
"$MEDTRUST_ENV_ROOT/medtrust-m1-py311/bin/python" -m unittest discover -s tests -v
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$MEDTRUST_MED_GPU_UUID,$MEDTRUST_NLI_GPU_UUID" \
  "$MEDTRUST_ENV_ROOT/medtrust-m1-py311/bin/python" research/m5_1/run_gpu.py \
  --project-root "$MEDTRUST_ROOT" --policy "$MEDTRUST_NEW_POLICY/selection.json" \
  --output-dir "$MEDTRUST_NEW_PILOT" --split development --seed 42 --pilot --limit 6
```

所有NEW目录必须全新且处于批准根目录；默认不覆盖。非pilot性能运行去掉`--pilot --limit`并明确`--split development/validation`、方法和seed。公开源导出不包含私有部署配置、数据、权重或历史实验；实际用户需已有合法私有部署和研究输入。新导出的SHA必然区别于本轮source-r02，不能宣称重用了其冻结校准或已经通过同一GPU验收。
