# 上游源码核查与版本清单

核查日期：2026-11-29（Asia/Shanghai）。项目起点：`838a86c3c2815af2d08c1f3b20fe835528f8b8e3`。

2026-11-30运行更新：固定版本MedGemma BF16、NLI FP32和GREEN FP16已完成真实GPU验证；20例SE/VASE/RadFlag开发基线及GREEN全部通过，模型/数据revision未更换。四种batch full/stream token与概率对照通过，真实保存候选与原始评分块20例最大差0。具体M2指标见M2_GPU_RESULTS.md；本文件下文保留有日期的早期核查记录，以最新实施状态和结果报告为准。

2026-12-01 M3更新：所有上游、模型、数据版本及精度保持不变。新增cluster_function只加载经原有逐文件SHA核验的get_semantic_ids原函数，函数体未修改，未引入并查集或OpenAI导入。独立routing模块缓存有向NLI关系，仍对每个前缀重新运行原聚类。真实补充4个此前日志缺失的有向判断，三个预算各20例重放完成；两例渐进生成与无缓存原函数对照通过。完整预算M2重放最大数值差3.0414e-7，来自独立float64评分；原fixed.py未改。数据20/30/41仍是未审阅proposal，非正式划分。见M3_RESULTS.md。

本文件区分源码事实、实施决策与未验证条件。固定源码不等于已复现；M0核查时未运行任何基础模型、NLI或GREEN，M1真实运行证据另见IMPLEMENTATION_STATUS。`external/` 下源码仅作本地核查，未修改、未复制进 `src/`、不进入公开提交。

## 固定版本与复用边界

| 项目 | 固定 commit | 实际阅读与许可证据 | 本项目处理 |
|---|---|---|---|
| [Merrical/VASE](https://github.com/Merrical/VASE/tree/1e821a5d45d2d37d673e2055b3a6ed71d07815b8) | `1e821a5d45d2d37d673e2055b3a6ed71d07815b8` | README、LICENSE、主推理脚本、SE、间接导入、GREEN 与指标脚本；根 LICENSE 为 MIT，© 2025 Zehui Liao | 已 clone 到 `external/VASE/`；M2 优先适配其实际算法，不另造 SE/VASE 公式 |
| [Google-Health/medgemma](https://github.com/Google-Health/medgemma/tree/6a48d788e041a303d64039b110a74ba17a373e5d) | `6a48d788e041a303d64039b110a74ba17a373e5d` | README、LICENSE、notebooks/README、`quick_start_with_hugging_face.ipynb` 全部代码单元；代码 Apache-2.0 | 已 clone 到 `external/medgemma/`；复用 Transformers 模型/processor 入口，不复刻视觉编码器或 tokenizer |
| [Stanford-AIMI/GREEN](https://github.com/Stanford-AIMI/GREEN/tree/29567040fba813e1d62503954ec234e056807d05) | `29567040fba813e1d62503954ec234e056807d05` | README、setup.py、requirements.txt、`green_score/green.py` 初始化/调用流程；setup.py 声明 MIT，但本快照未找到独立 LICENSE 文件 | 已 clone 到 `external/GREEN/`；独立离线环境调用包接口，不复制解析器，不从本项目再分发第三方源码 |
| [lorenzkuhn/semantic_uncertainty](https://github.com/lorenzkuhn/semantic_uncertainty/tree/20e0ee1388e776e48c1ee285e00462aabc6cf35a) | `20e0ee1388e776e48c1ee285e00462aabc6cf35a` | README、LICENSE；MIT，© 2023 Lorenz Kuhn；README 明确此为 ICLR 2023 旧实现，已弃用 | 已 clone 到 `external/semantic_uncertainty/`，仅核查谱系，不作为第二套运行依赖 |
| [jlko/semantic_uncertainty](https://github.com/jlko/semantic_uncertainty/tree/a8d9aa8cecd5f3bec09b19ae38ab13552e0846f4) | `a8d9aa8cecd5f3bec09b19ae38ab13552e0846f4` | 通过 GitHub 读取 README、LICENSE、目录树；Nature 2024 对应实现，Clear BSD License | 纠正引用关系；未 clone、未集成，不能套用旧仓库 MIT 声明 |
| [gradio-app/gradio](https://github.com/gradio-app/gradio/tree/626553066c5309d94fedd21bf5e3a7e7ec50b269) | `626553066c5309d94fedd21bf5e3a7e7ec50b269` | GitHub 的 LICENSE、`gradio/blocks.py` 中 `Blocks.launch` 签名；Apache-2.0 | 仅核查 `share`、`server_name` 等真实参数；M4 再锁定发行版本和 UI 实测，本轮未安装 |

这些 SHA 是核查时的版本，不是浮动 main 的永久别名。后续复用文件时必须补充逐文件来源、保留原许可和改动记录。VASE README 将 SE 来源指向旧仓库，但其内部代码与后续实现的具体谱系仍需逐文件确认；本阶段避免将该许可问题简化为“所有 SE 都是 MIT”。

## VASE 实际调用链与参数

事实依据为固定版本的 [main_hall_det.py](https://github.com/Merrical/VASE/blob/1e821a5d45d2d37d673e2055b3a6ed71d07815b8/main_hall_det.py)。

1. `main_pred_hallscore`（L61 起）：硬编码 `cuda:0` 加载 `google/medgemma-4b-it`，`cuda:1` 加载语义蕴含模型；token 参数是占位字符串，不应复制到项目配置。
2. 数据加载为 `flaviagiammarino/vqa-rad` 的 `test`，通过排除答案 yes/no 选“开放式”。这只是上游筛选规则，不能默认等同原始数据的完整 question-type 标注；项目 smoke 必须来自开发数据，不能拿此测试集调阈值。
3. 主回答：原图 RGB、Resize 到 512×512；指定系统提示与英文 question 前缀；`temperature=0.1, top_p=0.9, max_new_tokens=200, do_sample=True, num_beams=1`。
4. 辅助采样：原图 10 条 + 扰动图 10 条；两组均 `temperature=1.0`，不是 0.1；原图采样在一个 batch 中执行。每例总候选为 1+10+10=21 条，脚本有 3 次 `model.generate()` 调用，不能说成 3 次 token 前向或只生成 10 次。
5. 扰动顺序：RandomResizedCrop(scale 0.9–1.0)、旋转 ±10°、亮度/对比度 0.2、平移比例 0.1、高斯噪声 std=0.07、Poisson scale=70。需保留随机种子和完整配置。
6. `get_semantic_ids` 对 `[主回答]+原图采样+扰动采样` 合并聚类，并在每条文本前拼接 question；主调用用 `strict_entailment=False`。`demo.py` 的另一个便利函数用 True，不能误选后直接称等效。
7. NLI 为 `microsoft/deberta-v2-xlarge-mnli`；`EntailmentDeberta.check_implication` 做双向蕴含判断；类别 0/1/2 对应 contradiction/neutral/entailment。非严格规则排除任一矛盾和双方均 neutral。
8. `get_sequence_log_logits` 对生成 scores 做 softmax 后取 log、选实际 token、排除 special tokens；`demo.py:get_sentence_semantic_entropy_w_semantic_ids` 对每条候选取平均 token logprob（长度归一化），按语义簇聚合并归一化概率后算熵。
9. VASE 在同一语义簇空间对齐原图/扰动分布，以 `alpha=1.0` 计算 `p + alpha*(p-p_noisy)`，然后对该向量做 softmax 再算熵；复现时保持该具体操作，不凭论文描述自行换成截断/重新归一化。
10. RadFlag 是原图采样与主回答同簇比例，高分表示支持度；SE/VASE 高分表示风险。不能统一当作“正确率”。

SE 入口：[SeEntLib/demo.py](https://github.com/Merrical/VASE/blob/1e821a5d45d2d37d673e2055b3a6ed71d07815b8/SeEntLib/demo.py) 与 [semantic_entropy.py](https://github.com/Merrical/VASE/blob/1e821a5d45d2d37d673e2055b3a6ed71d07815b8/SeEntLib/uncertainty/uncertainty_measures/semantic_entropy.py)。

## 运行前已识别的问题

以下为源码事实或静态风险，尚未执行 GPU 复现验证。

- VASE 没有 requirements/pyproject 环境锁；需要按实际 import 建立主环境。
- 间接导入包含 `accelerate`、`evaluate`、`openai`、`tenacity`。SE 的 import 会经过 `utils/openai.py`，该文件在模块顶层以 `os.environ.get('OPENAI_API_KEY', False)` 创建 OpenAI client。即使只用 DeBERTa，也可能在无 key 时被无关导入阻塞；NLI 路线本身无需调用付费 API。M2 优先将无关依赖改为延迟导入，在独立补丁中记录，不要求用户为此配置付费 API。
- 双 GPU 位置、模型/数据 revision、随机种子、输出目录和 HF token 处理需要配置化。上游输出目录未自动创建；上游不是可直接安装的通用库。
- 上游批量保留 `output_scores=True`，再堆叠 `[batch, tokens, vocab]` logits，额外显存可能很大；16 GB 单卡是否支持 batch=10 尚无证据。先 batch=1 smoke，再评估 sequential/chunked 采样与上游等效性，不能把“权重放得下”当作整个流程放得下。
- 原始 log/softmax 运算的数值稳定性、特殊 token 增补、不同长度 padding 与空有效 token 等边界留待 M2 对照测试。此处不擅自改算法。
- 当前 MedGemma 官方 notebook 默认选 `medgemma-1.5-4b-it` 且启用 4-bit；本项目基线仍是原定 `google/medgemma-4b-it` BF16 候选。不得沿 notebook 默认值无声替换模型或精度。

## GREEN 与指标事实

[green_eval.py](https://github.com/Merrical/VASE/blob/1e821a5d45d2d37d673e2055b3a6ed71d07815b8/green_eval.py) 读取 question/ref_answer/gen_answer，将 question 分别拼入参考和预测，再调用 `GREEN(refs, hyps)`，返回均值、std、逐例分数、summary 和 DataFrame。此数据流只能离线，不能进入在线风险信号。

[hall_det_eval.py](https://github.com/Merrical/VASE/blob/1e821a5d45d2d37d673e2055b3a6ed71d07815b8/hall_det_eval.py) 将 `green_score<1.0` 定义为错误正类；对风险分数 min-max 归一化，RadFlag 另反向。AUROC 是二分类排序指标。AUG 将样本按风险升序排列，对 0–100% 覆盖率子集计算 **GREEN 均值**，0 覆盖率置 0，按 101 点梯形积分。它不是 AUPRC，也不是选择性错误风险的 AURC。

GREEN `setup.py` 声明：Python >=3.9,<3.13；torch >=2.4,<2.6；torchvision >=0.19,<0.21；Transformers ==4.40.0；NumPy <2。同仓 requirements.txt 却写 torch2.2.2/torchvision0.17.2；两者不一致，优先核对 pip 包元数据和实际安装。`GREEN.__init__` 默认 batch_size=8、max_length=2048；多 GPU 可见时会初始化分布式进程组，因此先用单卡 `CUDA_VISIBLE_DEVICES` 隔离执行，不把其所有依赖混进主环境。

## 模型、数据与访问状态

| 对象 | ID / 来源 | revision / 已核查状态 |
|---|---|---|
| MedGemma | `google/medgemma-4b-it` | M1经官方API锁定 `290cda5eeccbee130f987c4ad74a59ae6f196408`；用户确认条款与下载，官方认证通过。服务器已经官方CDN取得完整权重及tokenizer，并验证官方SHA256；独立Python3.11环境、真实CUDA/BF16算子和单图VQA首调用/重复调用均通过，指标见实施状态。[模型条款](https://huggingface.co/google/medgemma-4b-it)独立于代码许可 |
| NLI | `microsoft/deberta-v2-xlarge-mnli` | M2官方API锁定`2b65bccdedcead4bc685988bcc30153d4922a789`，模型卡MIT，无访问门禁，label 0/1/2为CONTRADICTION/NEUTRAL/ENTAILMENT。完整权重与spm已下载、官方SHA256通过，真实本地tokenizer检查通过；M2及M3已完成真实FP32 forward、原始聚类对照和有向缓存等效性检查 |
| GREEN | 官方canonical `StanfordAIMI/GREEN-RadLlama2-7b` | M2锁定`832389d56bbd45a36bbd61dfa4f0be76e99f1dad`，模型卡llama2、base_model StanfordAIMI/RadLLaMA-7b；用户确认条款及下载。完整权重/tokenizer官方SHA256通过，独立环境安装和pip check通过；未替换其他GREEN模型，M2及M3已完成真实FP16离线forward；GREEN仍仅为代理评估器 |
| VQA-RAD HF镜像 | `flaviagiammarino/vqa-rad` | M2锁定`bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9`，CC0-1.0；两个parquet共34,496,718 bytes，已下载并核对官方SHA256。实际审计1793/451行、313/203张独立图像，跨split相同图像202张。训练部分排除test图像后91张具有开放式问题；固定20张开发图像，与test精确RGB哈希交集0。不声称与原始OSF归档字节一致 |
| SLAKE / GEMeX / LLaVA-Med | 原规划链接 | 本轮未核查源码、许可或下载；P1/P2 候选，不阻塞 M0 |

公开数据卡的许可声明仅作为待实施数据获取的证据，本轮没有据此公开任何图像或原始问答。后续模型访问检查先取授权状态/小配置元数据，锁定 SHA 后再确认权重下载。

该镜像数据卡说明删除了跨划分重复 triplet，但这不证明训练/测试图像互斥；图像级泄漏审计仍是 M1/M2 的独立必做项，不能只检查 question-answer 去重。

## 本轮技术决策

1. 先建立无 GPU 依赖的契约和诊断工具；不把测试夹具变成默认模拟模型。
2. M1 复用 `AutoModelForImageTextToText`、`AutoProcessor.apply_chat_template` 和 continuation slicing；固定旧 MedGemma 4B 模型，模型/processor revision 一致。
3. M2 优先复用 VASE 的 NLI 聚类、长度归一化 SE 和 VASE 分布计算；配置/间接导入修补与算法变化分别记录，等效性通过同输入、同 token/logprob 的对照证明。
4. M3按最新用户要求研究三阶段累计预算2/0、5/5、10/10，分别管理原图/扰动候选并复用前序结果；所有额外调用计入成本，阈值仅用独立验证集。早期“两阶段”草案由M3_DESIGN.md取代。
5. M4 才集成本地 Gradio；M5 再做局部敏感性。当前未声称算法新颖性或可靠性增益。

## M2官方文件校验元数据（2026-11-30）

以下大小/SHA256来自验证TLS的HF官方API元数据，服务器日志已确认8个LFS文件逐一完成SHA256校验，记录`M2_MODELS_AND_DATA_VERIFIED`；这仍不代表模型forward已运行。NLI/GREEN下载及条款已取得用户明确确认。旧HF token撤销换新也已由用户确认，新获取过程不向镜像或服务器发送长期token。

| 固定对象与文件 | bytes | 官方SHA256 |
|---|---:|---|
| NLI pytorch_model.bin | 1,773,982,007 | cc41eeb065c6ab3f7e88f8dab756334abb1f77a1136fec8cf02442143934c253 |
| NLI spm.model | 2,447,305 | 5598d5e96f339a8d980c15f9afd405a2e5e1be7db41de3ed13b0f03fac1e8c17 |
| GREEN model-00001-of-00003.safetensors | 4,938,985,352 | 6123664f7ec846809e176164cfcbe5d1fc093db533e03d710c42a6304b58f74b |
| GREEN model-00002-of-00003.safetensors | 4,947,390,880 | 624058eaf73ec34d4113390bdda20be416fb73cd9ab08f27a2e81b101dc62b33 |
| GREEN model-00003-of-00003.safetensors | 3,590,488,816 | d1082c88976866c4c91fad6522c521a911a5f5026f0b371357d0341c2c9be21b |
| GREEN tokenizer.model | 499,723 | 9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347 |
| VQA-RAD train parquet | 24,183,983 | b07c3441467b99060e5ec412ddd05be06f86f01f23bfa3debfbbcab47874a06e |
| VQA-RAD test parquet | 10,312,735 | eb520bdab1116dd4f420120da19049d2315389fa126d031f65ec42e153264ea7 |

GREEN三片权重共13,476,865,048 bytes。该模型包含自定义tokenization_chexagent.py，按固定Git blob校验后仅保存在私有快照；已检查其tokenizer初始化、导入及网络/文件调用点。GREEN包原实现需要trust_remote_code以使用这个tokenizer，离线runner固定本地目录和HF_MODULES_CACHE，检查完整manifest，不从浮动仓库执行代码。图像URL可视化函数不用于本项目的纯文本GREEN输入。

实际适配文件清单与改动理由见`M2_UPSTREAM_ADAPTATIONS.md`；开发集隔离、固定预算、指标定义及尚未执行的GPU命令见`M2_EXPERIMENT_PROTOCOL.md`。CPU合成夹具只能证明数学/采样接口，不替代真实MedGemma、NLI或GREEN验收。

## M3完整内部实验更新（2026-12-01）

版本、权重、精度均保持M2。20例前缀补缺后，30例独立验证和40例六条件真实在线实验/离线GREEN已完成；原始固定评分文件未改。40例固定batch1与动态满预算候选/聚类完全相同，float32/float64最大风险差2.3097e-7；R0/R1的候选/语义ID/分数/路由逐项一致。NLI调用5934→3342，主运行wall time46.86→44.46秒，但仍慢于固定batch1/5，不能称动态预算已提速。PAV在验证风险结点与sklearn1.5.2最大差0；结点间阶梯映射是本项目冻结选择。

正式冻结为开发20/验证30/内部40，保守隔离1张可能相关MRI；患者级独立性未建立。三个接受阈值均为None，R2覆盖0且接受错误率N/A。主结果、顺序复查、真实失败和边界见M3_FAIR_RESULTS.md；没有官方test全量新成绩或人工专家答案验证。

## M3.1续轮真实集成更新（2026-12-02，起点4180ffd）

上述模型revision/权重校验、MedGemma BF16、NLI FP32、GREEN FP16和VASE固定commit保持不变，不新装包、不下载权重、不改系统/base；原src及M2/M3 V1冻结保留。M2开发20真实60组均batch1、420chunk均Stream，原batch10描述来自另一profiling，勘误不改原数据。

历史缺关系逐步补至360/360子集，新增6条判断，指定4070上FP32再复核6次标签一致，新增真实forward共12。保持原get_semantic_ids覆盖行为，缓存只复用已执行的有向NLI结果，没有并查集替换或未来语义ID裁切。

V2独立research运行器复用既有MedGemma/官方扰动/Token采分/DeBERTa及fixed.py；真实6图七条件42例次、开发20/验证30三seed150组、验证30 seed42四方法120例次均通过，另2条实际校准加载smoke通过。在线2650候选记录（含自检）与固定参照/R01采集Token、实际seed、扰动、语义ID一致，LogProb/风险差0；fixed.py最大绝对差2.66830e-7（pilot2.87104e-7）。非有限特殊Token的JSON null只核对位置/身份，不伪造值。

R01源码ZIP SHA e9b2f3ec30c6b78b7e5b890ddaee7884f98fff0369d4086ed93fbe6f35774ef3；R02 3a60ea18a3740a547a87a6d9a7bc26087a51d6ce3c22761d9c0fdce0887df3c0。R02策略FP3及calibration.v3按实际seed/停止路径重新绑定，不把旧R01校准移用。GREEN精确图像/问题/参考/主回答复用132条，13组唯一新输入真实补评完成全部150标签。

原0.2错误代理目标不改、所有接受阈值None。验证其他seed存在较大满预算风险漂移，当前未证明独立可靠性收益；30图seed42实测成本仅描述研究运行。官方test只做无答案图像审计/候选清单，不作新推理或GREEN；医学人工核对0/12。详见[M3.1结果](M3_1_RESULTS.md)、[三seed研究](M3_1_DEV_VALIDATION_RESULTS.md)及[运行绑定](M3_1_RUNTIME_BINDING.md)。

## M4前端依赖与复用（2026-12-03）

上述模型、精度、VASE commit和已验证推理/评分实现不变。Gradio安装在独立Python3.11环境，不在模型/GREEN环境修改NumPy、Pillow、Transformers或PyTorch。无新增模型下载、训练或量化。

实际选定官方PyPI wheel：Gradio6.33.0，SHA256 `134f4a25013b61561073601007dfebcf8c2a9c9ada1c5051d496c81cae591208`；gradio_client2.7.2，SHA256 `12c9d2d940df28eb8dce58eef61f5e808265ad87bbbca53704d1330aa701e5e2`。52个实际安装artifact均来自验证TLS的`files.pythonhosted.org`；逐文件版本、官方URL与SHA见[m4_ui_dependencies.json](m4_ui_dependencies.json)，可复用安装版本见根目录requirements-m4-ui.lock.txt。这是wheel版本锁定，不冒称核查了浮动Git HEAD。

已阅读安装版Blocks.preprocess_data、Image.preprocess、HTML参数及事件API。M4复用Gradio原文件校验和临时缓存，不绕开预处理；立即unlink导致同图二次分析失败，已用原delete_cache机制修复并在真实Firefox验证。UI API采用该版api_visibility；模型端保持整请求锁，不把批量实验CLI当多用户服务。详细真实检查与失败保留见[M4系统验证](M4_SYSTEM_VALIDATION.md)。

确认性开放式资格沿固定VASE的精确yes/no规则，单图单问117保守组，模型/策略/seed/映射在测试推理与GREEN前锁定。交互产品单独发布聚合校准artifact，原backend.py及research/m3_1/不覆盖；停止计算与答案接受仍分开。正式结果以完成后的M4报告为准，历史段落的“当前”只描述对应日期。

M4真实585次在线请求、117次GREEN已完成，7965候选比较LP最大差0、fixed.py最大差3.57628e-7。额外公开原冻结、仅旧验证30拟合的SE映射configs/m4_se_validation_map.json，SHA256 `25d26e252340435cb5922969e8c04d372cbacc116ff6a61f8b3e81f7b804b713`；没有利用新测试标签重拟合。D2NC墙钟减少9.96%，校准排序未全面改善，接受阈值全部None；完整结果见[M4确认性结果](M4_CONFIRMATORY_RESULTS.md)。
