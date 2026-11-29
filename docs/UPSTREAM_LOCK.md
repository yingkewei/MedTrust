# 上游源码核查与版本清单

核查日期：2026-11-29（Asia/Shanghai）。项目起点：`838a86c3c2815af2d08c1f3b20fe835528f8b8e3`。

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
| NLI | `microsoft/deberta-v2-xlarge-mnli` | ID 由 VASE 实际代码确认；权重/数据卡许可与 revision 待 M1/M2 核查；未下载 |
| GREEN | 上游使用 `StanfordAIMI/GREEN-radllama2-7b` | 名称需与 HF 实际仓库 canonical ID 对齐，模型 revision、基础模型许可和访问权限尚未验证；未下载 |
| VQA-RAD HF 镜像 | `flaviagiammarino/vqa-rad` | [数据卡](https://huggingface.co/datasets/flaviagiammarino/vqa-rad/blob/main/README.md) 声明 CC0-1.0、train1793/test451，描述删除了原始数据中重复 triplet；未下载、未做图像重叠审计、revision 未锁定，不能声称与原始归档字节一致 |
| SLAKE / GEMeX / LLaVA-Med | 原规划链接 | 本轮未核查源码、许可或下载；P1/P2 候选，不阻塞 M0 |

公开数据卡的许可声明仅作为待实施数据获取的证据，本轮没有据此公开任何图像或原始问答。后续模型访问检查先取授权状态/小配置元数据，锁定 SHA 后再确认权重下载。

该镜像数据卡说明删除了跨划分重复 triplet，但这不证明训练/测试图像互斥；图像级泄漏审计仍是 M1/M2 的独立必做项，不能只检查 question-answer 去重。

## 本轮技术决策

1. 先建立无 GPU 依赖的契约和诊断工具；不把测试夹具变成默认模拟模型。
2. M1 复用 `AutoModelForImageTextToText`、`AutoProcessor.apply_chat_template` 和 continuation slicing；固定旧 MedGemma 4B 模型，模型/processor revision 一致。
3. M2 优先复用 VASE 的 NLI 聚类、长度归一化 SE 和 VASE 分布计算；配置/间接导入修补与算法变化分别记录，等效性通过同输入、同 token/logprob 的对照证明。
4. M3 才实现两阶段动态预算，原图/扰动候选预算分别计数，所有额外调用计入成本；阈值仅用验证集。
5. M4 才集成本地 Gradio；M5 再做局部敏感性。当前未声称算法新颖性或可靠性增益。
