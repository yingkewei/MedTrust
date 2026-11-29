# MedTrust 实施状态

更新：2026-11-29（Asia/Shanghai）。基于仓库 `838a86c3c2815af2d08c1f3b20fe835528f8b8e3` 开始本轮本地开发；用户已授权将本轮代码与进度同步到 GitHub，版本以本文件所在提交及仓库历史为准。此文件是实际进度记录，规划文档中的性能目标仍非实验结果。

## 当前结论

已交付 M0 的源码审阅、环境检查、候选部署方案及可测试工程基础。**GPU 环境部署与权重访问仍未完成，M1 真实推理尚未开始，SE/VASE 尚未复现。** CPU 测试通过只能证明当前契约与诊断工具行为，不证明模型医学能力、推理可用性或算法改进。

用户指定服务器项目、环境、缓存、数据、输出只能位于 `/media/userdisk4/kwying/` 下；采用 `/media/userdisk4/kwying/MedTrust/`。本轮服务器端只读检查，无项目安装或模型下载。

## 里程碑

| 任务 | 状态 | 本轮证据 / 剩余工作 |
|---|---|---|
| M0 T00 上游检查 | 本轮审阅完成 | VASE/MedGemma/GREEN/旧SE本地源码，新增SE来源与Gradio接口在线核查；固定SHA，见 UPSTREAM_LOCK。模型/数据revision在实际授权获取时再锁定，未声称复现完成 |
| M0 T01 环境与许可 | 检查与方案完成；部署前置条件未满足 | 本地CPU工程测试、服务器两次只读报告；HF连通性、权重授权、GPU主环境仍未满足。GREEN许可文件与SE谱系复用边界已标明 |
| 首轮工程基础 | 已实现并测试 | 可安装标准库核心包、模型Protocol、生成/分数契约、环境检查CLI、手动密码SSH检查脚本 |
| M1 T02–T04 | 未实施真实适配/推理 | 尚无MedGemma具体适配器、数据加载器或真实smoke；不以Protocol替代T02验收 |
| M2 T05–T07 | 未实施 | 已审阅真实代码，不等于集成；先解决上游间接导入、依赖锁、数据/模型revision和真实基线 |
| M3 T08–T10 | 未实施 | 真实固定基线与验证集到位后再做动态预算和拒答 |
| M4 T11–T13 | 未实施 | 本地Gradio界面、导出和GPU集成测试待M1/M2 |
| M5/M6 | 未实施 | 无局部敏感性实验、完整指标图、结果报告或演示录像 |

## 项目理解与技术决策

1. 目标是二维单图英文医学VQA的可靠性/预算权衡研究，中文用于界面；不是临床诊断、3D分割或基础模型训练。
2. 现成基线包括MedGemma推理、NLI语义聚类、SE/VASE、RadFlag和GREEN。自主部分是后续动态预算/拒答策略和局部敏感性检查，不能把借用方法或加UI称为原创算法。
3. 上游复用以固定版本外部源码和独立适配为主。本轮没有复制第三方算法进项目；VASE原实现保持不变。具体源码、参数、许可与风险见 [UPSTREAM_LOCK.md](UPSTREAM_LOCK.md)。
4. 不能将规划的单一temperature0.1用于VASE全部生成：上游主回答0.1，20条辅助候选1.0。规划max_new_tokens128也不同于上游200；官方复现配置与公平预算实验配置需分别冻结。
5. 原脚本双GPU、batch10、全词表generation scores的资源成本不小。服务器多卡16GB可作为候选，不宣称已满足24GB单卡目标。优先空闲4070分卡、batch1真实smoke，再测试顺序/分块采样。
6. 标准库核心包不导入torch或联网；不存在默认mock模型、自动模型下载或真实失败后的模拟回退。Candidate/GenerationBatch要求明确simulated标志，测试夹具均显式为True。
7. generation调用次数与候选数分开记录；不把 `model.generate()` 调用次数当成token级前向次数。缺失分数保持null，不能用0替代；分数方向显式存储。
8. 原始诊断及后续模型输出保留gitignored outputs，公开仓库只接收有权分享的汇总和代码；推送必须先经用户确认。

## 环境实际检查

### 本地

- 用户确认无GPU；默认Python3.12.4 + torch2.11.0发生DLL/OSError，缺少关键模型依赖，未修改全局环境。
- 新建项目Python3.10.9 `.venv`，安装wheel0.45.1和MedTrust0.1.0；不装模型依赖即可进行契约/环境工具测试。
- 原始报告：`outputs/environment/local-global.json`、`local-cpu.json`；不进入Git。

### 服务器

- 已通过用户手动密码输入完成两轮SSH只读检查；未保存或读取密码。
- 4×RTX4070 Ti SUPER 16GB、4×GTX1080 Ti 11GB，驱动550.54.15；多张4070当时空闲。运行前必须重新检查占用，未分配/占用任何GPU。
- 默认Python3.8.10；允许目录内找到miniconda base Python3.14.9，均不直接作为主环境；有限路径扫描不等于全盘软件审计。
- 允许的数据盘当时约245GiB可用、用户目录可写；根文件系统约28GiB可用。所有新文件必须留在用户指定根目录。
- GitHub/PyPI/PyTorch索引HEAD成功；HF请求无HTTP响应，原因未定。未检查HF登录身份或模型文件访问权限，也未运行torch CUDA运算。
- 原始报告：`outputs/environment/server-check.txt`；不进入Git。安装和部署命令见 [ENVIRONMENT_AND_DEPLOYMENT.md](ENVIRONMENT_AND_DEPLOYMENT.md)，候选配方未实际安装。

## 测试记录

| 检查 | 实际命令/操作 | 结果 |
|---|---|---|
| 新测试先失败 | Python3.10 unittest发现测试，包尚不存在 | 2个测试模块因ModuleNotFoundError失败，随后实现并安装包 |
| 独立venv | Python3.10.9 `-m venv .venv` | passed |
| editable安装 | `.venv/Scripts/python.exe -m pip install --no-index --no-build-isolation --no-deps -e .` | passed；初次缺wheel，安装后沙盒花括号临时路径触发setuptools错误；授权在普通临时目录运行后成功 |
| CPU契约/诊断单测 | `.venv/Scripts/python.exe -m unittest discover -s tests -v` | passed，18 tests，涵盖无效预算/分数、缺失风险、模拟标记、JSON导出保留候选/调用计数、探测崩溃/超时 |
| 包依赖一致性 | `.venv/Scripts/python.exe -m pip check` | passed，No broken requirements found |
| 无GPU依赖导入 | 导入medtrust和VisionQAModel后检查sys.modules | passed，torch_imported=False |
| CLI及GPU gate | `medtrust-check --require-gpu --skip-torch` | 预期退出2；没有将跳过/缺torch记为ready |
| 本地实际探测 | `scripts/check_environment.py --output ...` | passed：完整报告生成；CUDA不可用是资源结果，不是模型测试通过 |
| SSH只读脚本 | 用户在原生SSH提示输入密码，两次读取完整BEGIN/END报告 | passed；第二次发现数据盘conda和可写目录 |
| Python语法编译 | `.venv/Scripts/python.exe -m compileall -q src scripts tests` | passed |
| SSH脚本语法 | PowerShell Parser.ParseFile 检查connect_server.ps1；Git Bash `-n scripts/check_server.sh` | passed；Bash在沙盒中遇到命名对象权限问题，授权沙盒外只读语法检查通过；shell脚本也已在服务器实际执行 |
| 差异格式 | `git diff --check` | passed；交付前再次检查 |
| 真实MedGemma/GPU smoke | 未执行 | skipped：主环境未安装、HF连通/授权/revision/权重与合法开发样本未就绪 |
| SE/VASE/GREEN真实评估 | 未执行 | skipped：依赖M1及基线适配；无指标、无实验图 |

CPU测试没有运行任何模拟医学模型，只有标记为synthetic的契约夹具和标准库mock的环境子进程返回值。没有生成伪造预测、评分或性能数据。

## 问题与下一步

1. **先解除部署前置条件**：服务器HF HTTPS排障；在允许目录创建独立Python3.11主环境，导入torch并实际做CUDA/BF16运算。conda channel/条款和可用性尚未验证，不能把base路径存在当成安装成功。
2. **权重授权与小元数据检查**：用户接受MedGemma条款并在终端认证，核查model/processor/NLI/GREEN精确revision与权利范围。大权重下载前确认；token不进入聊天或仓库。
3. **M1**：实现真实MedGemma适配器与有许可的开发样本加载，batch1单图真实smoke；固定输入格式、提示、采样配置、模型revision、时间/显存记录。不读取参考答案作在线信号。
4. **M2**：为VASE无关顶层导入、路径/device/seed配置提供最小可审核补丁；真实同输入对照SE/VASE，再跑开发小批次。GPU显存、padding/logprob边界和语义聚类等效性用证据验收。
5. 基线可用后才做动态预算与拒答，按图像分组校准并冻结测试协议。16GB显存、实际HF网络和NLI/评估器代价是当前主要不确定性。

本次 GitHub 同步包含本轮代码、测试、上游审阅和部署方案；不包含 external 克隆、独立环境、原始机器日志、凭证、模型权重或医学数据。服务器环境安装和大权重下载仍未执行。用户要求先同步当前状态，后续实施方向另行讨论。
