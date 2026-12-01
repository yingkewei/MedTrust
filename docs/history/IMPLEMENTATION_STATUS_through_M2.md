# 历史快照：M0至M2阶段实施日志

归档于2026-12-01；其中“当前/尚未运行”等为当时记录，不代表最新状态。最新状态以../IMPLEMENTATION_STATUS.md及M2_GPU_RESULTS.md为准。

# MedTrust 实施状态

更新：2026-11-30（Asia/Shanghai；真实模型测试完成于11月29日晚）。M0已发布版本为 `2d8ab6fb68066b87388d310ebf090731e31878db`；M1在其基础上实施。用户于11月30日明确授权提交并推送本轮代码、通用部署说明和测试汇总；发布结果以远端提交记录为准，原始证据仍保留本地。

## 当前结论

发布记录更新（2026-12-01）：用户已明确授权提交并推送M2代码、部署/协议文档与真实实验汇总。下方“未提交/推送”描述为验收时的历史状态；原始权重、数据、模型回答、机器日志与凭证不纳入公开提交。

**M2真实开发基线已通过（2026-11-30）。** 用户恢复四张4070资源后，batch1/2/5/10的full与stream各两次真实调用及四组配对检查均通过；20/20开发样本完整1+10+10流程通过，生成420条候选、NLI forward1778次；20/20 GREEN通过，解析警告0。真实候选按原上游评分块对照，20例SE/VASE/RadFlag最大差0。原始结果与分阶段代价见[GPU结果报告](../M2_GPU_RESULTS.md)。GREEN代理正类12/20、均分0.5；SE/VASE/RadFlag AUROC分别0.515625/0.619792/0.583333，仅为小开发集描述结果。本轮未提交/推送。

## 此前离线准备与启动记录（历史状态，已由上述真实结果更新）

2026-11-30追加：用户已通知四张4070空闲并授权完成剩余GPU任务。重新SSH认证后实际核对四卡各约16070MiB空闲，已启动batch1/2/5/10各自full/stream真实采样、等效性检查及后续基线调度。当前属于真实运行进行中，结果以本轮实际日志为准；下文“暂不安排GPU”是上一轮离线准备的历史决定，已被本次授权更新。本轮仍不推送GitHub。

**M2离线准备进行中，完整基线尚未验收。** 起点为用户已审查的`61a211fa48842f14cb9d10f3ef21c48e5a47ad74`。本轮用户确认旧HF token已撤销换新，批准NLI/GREEN官方下载并接受GREEN/Llama2条款。实际检查时四张4070均忙、可用显存不足；用户随后明确“先推进下载和离线准备，GPU暂不安排”。本轮没有启动任何M2 GPU模型测试，不将准备工作登记为真实VASE/GREEN基线通过。本轮未提交/推送，仍须等待用户确认。

M2实施计划见`docs/superpowers/plans/2026-11-30-m2-fixed-vase.md`；适配边界见`M2_UPSTREAM_ADAPTATIONS.md`；冻结开发协议及后续命令见`M2_EXPERIMENT_PROTOCOL.md`。已有真实下载/环境/数据证据和CPU对照，但这不等于模型实验成绩。

| M2检查 | 已核实状态 | 性质与证据边界 |
|---|---|---|
| NLI/GREEN/VQA-RAD获取 | passed | 8个LFS文件完成官方SHA256；普通配置/自定义tokenizer代码先核对官方Git blob。下载及校验总耗时1174.039s，服务器日志含M2_MODELS_AND_DATA_VERIFIED |
| 主环境增加数据/评估依赖 | passed | 保持torch2.6.0+cu124/Transformers4.53.3；新增PyArrow19.0.1、Pandas2.2.3、SciPy1.13.1、scikit-learn1.5.2，官方PyPI wheel哈希核验，pip check通过 |
| 独立GREEN环境 | 安装/pip check通过 | 名称medtrust-m2-green-py311，Python3.11.18、torch2.5.1+cu124、Transformers4.40.0、green_score0.0.13；不降级MedGemma环境、不修改系统/base |
| 本地CPU测试 | passed，32项 | 包含故障注入的预算/失败日志检查，不能当作医学模型结果 |
| 服务器CPU测试 | passed，32项 | 最新代码已在服务器实际执行，未加载医学模拟模型验收 |
| 原始VASE数学/采样接口对照 | passed，algorithm_fixture | token logprobs、SE、对齐VASE、RadFlag、聚类覆盖、HF收集hook、官方AUG共7项；标记simulated=true、medical_inference=false，小型随机CPU模型不是MedGemma |
| VQA-RAD真实图像级审计 | passed | train1793行/313张图像，test451行/203张；编码与RGB哈希均有202张交集，不声称原始split图像独立 |
| 冻结开发数据 | passed | 排除test图像后91张具有开放式问题的训练图像，seed42固定20张不同图像，test精确RGB交集0；question与offline references分文件 |
| NLI本地tokenizer/config | passed，未forward | DebertaV2TokenizerFast实际读取固定快照；0/1/2标签映射核对；CUDA可见数0，无NLI模型调用 |
| VASE官方输入处理 | passed，未forward | 慢GemmaTokenizer、额外special IDs实际核对；四个输入tensor可拼接，图像经官方processor变为896×896，配置继承top_k=50。未加载MedGemma权重运行 |
| GREEN包/tokenizer/解析器 | passed，未forward | green_score0.0.13导入与无模型CPU构造、固定本地CheXagentTokenizer通过。首次夹具错误地期待无结构文本返回None，实际官方原行为是0；保留失败日志，修正夹具后复检通过。不将该0当作真实模型评分 |
| 真实MedGemma多候选/full-stream对照、batch1/2/5/10 | not_run | 只有代码和CPU接口夹具，不能填写真实GPU显存/耗时 |
| 真实NLI聚类、20例21候选基线、GREEN/指标 | not_run | 没有模型答案、GREEN分数、AUROC/AUG成绩，不以规则/模拟模型补齐 |

M2代码已准备：固定上游文件SHA/AST选择加载、原始扰动与数学函数、M1/VASE两个processor profile、命名子种子、多候选full/stream采样、FP32 NLI委托、逐样本固定预算runner、独立GREEN离线入口和官方指标入口。失败保留已完成chunk和尝试调用计数。GPU代码尚未真实集成验证；M1历史验收不等于M2修改后的适配器已经GPU回归。

服务器SSH本轮多次中断，后台下载/安装因nohup得以完成。重新认证后已完成最终CPU/processor/tokenizer复检及证据ZIP回收；ZIP SHA256为`c9388a60bdd28f64133097e18a1c183e55915273a0169d7f2fc6638b4f95aff3`，包内12项文件哈希和本地/服务器src指纹均已核对。原始证据在gitignored `outputs/m2/retrieved`，SSH执行/首次失败日志保留在`outputs/remote/worker-m2-retry2`。

新增Linux/Python3.11依赖哈希清单：`requirements/m2-main-linux-py311.lock`含10个主环境新增wheel，与M1清单联合使用；`requirements/m2-green-linux-py311.lock`含77个GREEN环境wheel。均取自实际官方PyPI解析报告、下载后逐文件校验。Conda提供Python/pip/setuptools/packaging，GREEN包由固定源码另行安装；平台清单不等于通用跨系统锁。

## M1历史验收（已发布至61a211f）

**M1通过：已获得真实MedGemma单图英文VQA结果。** 固定原定google/medgemma-4b-it，在独立Python3.11环境和空闲RTX4070 Ti SUPER上以BF16、batch_size=1运行CC0开发胸片，最终首调用与重复调用均成功。23项CPU测试、真实CUDA张量与BF16运算、pip check均通过。没有使用模拟模型替代验收，也不据单样本运行报告医学准确率。

M2正在准备固定上游SE/VASE的小批次对照与独立离线评估；M3及以后未实施。本轮不开发Gradio、RAG、Agent、局部视觉扩展或动态路由。

## 完成状态

| 项目 | 状态 | 证据与边界 |
|---|---|---|
| M0源码与工程基础 | 已完成并发布 | 固定VASE/MedGemma/GREEN/SE谱系，最小契约与诊断，原18项CPU测试 |
| HF网络排障 | 可用获取路线已验证；主站故障未根治 | 服务器主站DNS/TLS路径出现弱密钥叶证书、curl60。官方CDN实际可下载；未关闭TLS校验或修改系统DNS/CA |
| 授权与官方下载 | 已完成 | 用户确认已接受条款并允许下载；显式固定官方endpoint后账号认证与受限文件读取成功 |
| 完整权重与tokenizer | 已下载、校验、真实加载 | 两片权重合计8,600,277,880 bytes；LFS核对官方SHA256，普通文件核对官方Git blob；加载前再核对完整快照SHA256 |
| 独立环境 | 已创建并验证 | 用户指定conda_envs根下medtrust-m1-py311，Python3.11.18；所有项目写入位于批准根目录，不安装到系统/base |
| 推理依赖 | 已安装并验证 | PyTorch2.6.0+cu124、Transformers4.53.3；45个wheel先核对官方PyPI SHA256再离线安装，pip check通过 |
| 真实适配器T02 | 已完成真实集成 | 复用官方AutoModel/AutoProcessor、SDPA、GemmaTokenizerFast，不重做视觉编码器，不自动下载或回退 |
| 合法样本T03 | 已完成最小开发加载 | 官方示例CC0胸片，来源/许可/SHA256检查通过；不将其登记为基准数据集 |
| GPU算子测试 | passed，真实 | CUDA精确算术与BF16 matmul/FP32参考比较，relative L2=0.00167265418 |
| 真实模型smoke T04 | passed，真实 | 最终首调用/重复调用各1次generate、各1条候选，simulated=false；原始回答、token IDs和配置保留本地JSON |
| M2 | 进行中，未验收 | 下载/独立环境/适配与离线准备；实际模型基线未运行 |
| M3及以后 | 未实施 | 无动态预算、UI、局部视觉扩展、RAG或Agent |

## 真实模型配置与测量

模型revision为 `290cda5eeccbee130f987c4ad74a59ae6f196408`。实际环境为Python3.11.18、PyTorch2.6.0+cu124、torchvision0.21.0、Transformers4.53.3、HF Hub0.34.4、accelerate1.8.1。GPU为16GB RTX4070 Ti SUPER，CUDA capability 8.9。使用BF16、batch1、SDPA、seed42、greedy、max_new_tokens=96、num_beams=1、use_cache=true；不保留生成scores/attentions/hidden states。

样本为Stillwaterising的Chest Xray PA 3-8-2010，原始Wikimedia许可页为CC0；使用官方notebook的Google托管JPEG。实际JPEG SHA256为 `fe91f79efbb8e962895751757bc4c3bee10dcc42f94fb4c2a43ff795a6a453d0`。仅询问影像模态与身体部位，不读参考答案或测试标签。

最终处理器为Gemma3Processor、GemmaTokenizerFast、Gemma3ImageProcessorFast。模型/processor加载计时6,983.336 ms，加载峰值allocated 9,482.063 MiB、reserved 9,486 MiB。此加载窗口不包含之前的完整文件哈希验证或Python依赖导入。

| 最终调用 | 预处理ms | generate ms | 单次总耗时ms | 峰值allocated MiB | 峰值reserved MiB | 输入/输出tokens |
|---|---:|---:|---:|---:|---:|---:|
| first_call | 121.879 | 1,450.300 | 1,572.517 | 8,319.294 | 9,542 | 299 / 8 |
| repeat_call | 103.007 | 834.165 | 937.632 | 8,319.294 | 9,542 | 299 / 8 |

单次总耗时包含预处理、已同步CUDA生成和解码，不含模型加载；输出token数含终止标记。历史字段名*_mb实际除以2^20，以上统一写MiB。两次解码答案一致，原始答案与完整解码文本不进入公开仓库。GPU算子脚本耗时513.347 ms、峰值allocated 9.754 MiB，与模型测试分开。

这两次调用只是同一样本、同一进程的运行检查，没有多次重复的统计置信区间，不是吞吐基准、准确率、泛化评估或VASE复现。M2保存logits、多候选/NLI/扰动后的显存及耗时尚未验证。

## 异常、恢复与技术决策

1. 服务器HF主站失败发生于TLS阶段，不能归因于模型授权。最终由本机验证TLS的官方请求取得短期官方CDN链接，在服务器直接下载并核对官方哈希；长期token未上传服务器。
2. 首轮本机客户端继承HF_ENDPOINT镜像覆盖，认证失败。随后在导入客户端前固定HF官方endpoint，真实认证通过。已告知用户旧token可能发送至镜像，要求撤销并换新；未读取或公开token，实际撤销由用户完成，不能声称已核实撤销。
3. 本机首轮大文件连接中断；服务器PyTorch索引/PyPI下载缓慢。仅中断本项目下载/安装进程，保留部分wheel，经aria2续传，并用清华TUNA作为包传输来源；45个wheel仍逐一核对原始PyPI SHA256。包镜像未参与HF认证/权重获取。
4. 首次GPU任务在通过CPU测试后因私有远程脚本引号不闭合而停止，GPU算子尚未开始。修正脚本后真实CUDA/BF16测试通过；不把启动脚本错误记作算子失败。
5. 初轮真实模型已成功回答，但慢版GemmaTokenizer未在skip_special_tokens=True时移除终止标记。实际对比同一快照的慢/快tokenizer后，使用官方快版；最终复测答案格式正常，另保留raw_decoded_text/output_token_ids。没有手工改模型回答或权重。初轮结果单独保留，不覆盖失败或格式异常记录。
6. 所有真实模型失败均抛错并记录traceback，无CPU、量化或模拟模型回退。最终适配器与smoke源码哈希已与服务器实际文件核对。
7. 后续VASE必须分别管理n_primary=1、n_original=10、n_perturbed=10，共21条生成，全部调用单独计入预算。本轮只记录要求，不实现动态策略。

## 测试与证据

| 检查 | 结果 | 性质 |
|---|---|---|
| 本地unittest discover -s tests -v | passed，23 tests | CPU契约/校验；新5项覆盖revision、输入prompt、快照缺失/损坏、依赖故障无回退 |
| 服务器同组CPU测试 | passed，23 tests | 最终源码实际执行；不加载医学模拟模型 |
| pip check与torch导入 | passed | 实际独立环境，CUDA12.4编译版本 |
| CUDA张量/BF16矩阵乘法 | passed | 真实GPU算子，非模型能力测试 |
| MedGemma首调用与重复调用 | passed | 最终两次真实生成，BF16/batch1，无模型mock |
| 初轮原始结果保留 | passed | 慢tokenizer控制标记问题如实记录，最终复测另存 |
| 服务器源码manifest与运行脚本哈希 | passed | 19项文件校验及最终适配器/smoke哈希对应实际运行 |
| 证据包SSH取回与SHA256 | passed | 服务器/本机证据ZIP哈希一致 |
| Git差异与公开路径检查 | passed | 无差异格式错误；当前公开文件无已知内部IP、用户名、个人绝对路径，私有文件被忽略 |

最终原始证据在服务器outputs/m1、outputs/environment及本机outputs/m1/retrieved；SSH任务日志在本机outputs/remote。最终JSON为outputs/m1/retrieved/outputs/m1/medgemma-smoke.json，GPU报告为同目录层级的outputs/environment/gpu-smoke.json。初轮模型JSON以medgemma-smoke-initial.json单独保留。证据包SHA256为 `021f6b09a2a5c0c7c58fa546dfadeaa8cdfa80237a7e9faee8a755f2d0cf7f5a`。均在Git忽略目录，不公开原始医学图像、模型回答、GPU UUID、签名链接或凭证。

CPU测试中的标准库mock仅用于依赖故障分支；本轮没有以模拟生成结果验收模型。

## 部署、隐私与复现边界

真实允许根目录、项目路径、环境根目录和Conda启动器保存在gitignored configs/deployment.local.env；公开模板使用MEDTRUST_ALLOWED_ROOT、MEDTRUST_ROOT、MEDTRUST_ENV_ROOT、MEDTRUST_CONDA。环境名为medtrust-m1-py311，模型/缓存/样本/临时文件及输出在批准目录内。Conda register_envs=false已实测，未将系统或base作为安装目标。

本轮通用化当前文件中的内部信息，不重写Git历史；旧提交仍可能含路径。认证缓存、私有辅助工具、机器原始日志、权重、图像和原始回答排除在Git外；仅按用户明确授权发布代码和汇总文档。

requirements/m1-linux-py311.lock记录45个实际下载wheel的固定版本与官方SHA256；scripts/m1_setup.sh整理为按该清单安装的通用入口。原始恢复安装路径已经实测，整理后的脚本未在另一全新prefix重复完整下载；不能把静态/已安装环境校验写成全新部署复测。

## 待办与剩余不确定性

M1本轮核心无阻塞。HF主站DNS/TLS原始原因仍未定位到责任环节，短期CDN链接失效后需由官方授权请求重新获取。当前仅证实一个CC0开发样本、短回答、batch1可用；长输出、多候选保留scores和NLI联合显存需要M2重新实测。

后续优先固定NLI模型的revision/许可，处理上游无关OpenAI顶层导入，按相同输入与token/logprob对照复用SE/VASE；先验证顺序或分块采样的等效性，再开展固定预算小批次和离线GREEN评测。基准图像划分审计、验证/测试分离与阈值冻结仍未完成，不登记任何实验成绩。
