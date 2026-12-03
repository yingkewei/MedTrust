# MedTrust

**基于多模态大模型与视觉证据校验的医学影像问答研究系统**

当前进度（2026-12-03，M5.1起点8f9ef5b）：低预算敏感性与Lite真实研究已完成，按用户后续授权发布源码、聚合结果、六张科研图与独立审阅材料。验证30图、seed42下，Lite候选少29.09%，但相对原F11核心均值仅少7.07%（配对95%区间[-4.24%,16.93%]），未达20%延迟目标。匹配2+3固定11对照下约30.23%的收益单独保留；风险非劣效与医学可靠性未证明。暂停扩大动态路线，F9仅保留为后续独立确认候选，既有产品默认不改。

GPT/代码审阅从[M5.1审阅索引](docs/M5_1_REVIEW_INDEX.md)和[可直接复制的分析请求](docs/M5_1_GPT_REVIEW_PROMPT.md)开始；另见[独立结论](docs/M5_1_FINAL_CONCLUSION.md)、[真实GPU结果](docs/M5_1_GPU_RESULTS.md)与[协议](docs/M5_1_EXPERIMENT_PROTOCOL.md)。本次发布不代表外部GPT已经完成审查。公开聚合信息不含原始医学图像、逐例问答、Token或私有连接信息，不能据此独立重算全部原始结果。

M4阶段路线（2026-12-03，起点f831bf0，历史记录）：用户认可M3工程结项，进入M4 Gradio系统开发并推进独立确认性实验；不宣称RA-VASE V2已获得独立可靠性收益。本轮已获用户授权发布M4成果，GPU服务默认在演示结束后释放。

保留MedGemma-4B-IT BF16、SE/VASE/RadFlag、Stream与NLI缓存。快速F11C、默认完整研究基线F21C、实验动态D2NC、探针D2C仅消融；不设计V3/V4，不训练/量化/RAG/Agent。真实Gradio/Firefox问答、拒答、导出、同图重用及异常/并发测试通过；官方test117个保守图像组、seed42的585次在线运行和117次GREEN已完成。D2NC请求耗时比F21C少约10%，但校准AUROC较低；所有接受阈值仍None、实际覆盖0，不宣称可靠性收益。见[独立结果与图表](docs/M4_CONFIRMATORY_RESULTS.md)、[实施状态](docs/IMPLEMENTATION_STATUS.md)、[用户指南](docs/M4_USER_GUIDE.md)与[冻结协议](docs/M4_CONFIRMATORY_PROTOCOL.md)。

M2、M3 V1、M3.1真实记录与负面结论保留：[M3.1结果](docs/M3_1_RESULTS.md)。研究模式的未经可靠性验证候选不等于可信诊断；严格模式的None阈值应拒答。仅用于获许可、去标识科研教学资料，不接收真实患者数据，不用于临床决策。

界面查看和录制见[演示步骤与7分钟讲解顺序](docs/M4_DEMO_GUIDE.md)。只启动前端可看页面和已有图表，不加载GPU；真实问答再启动后端，录完停止释放显存。

## 项目简介

MedTrust 以 MedGemma-4B-IT 为基础，借鉴 MICCAI 2025 的 Vision-Amplified Semantic Entropy（VASE），研究医学视觉问答中回答错误与视觉信息利用不足的问题。系统在生成候选答案后执行不确定性估计、视觉反事实一致性检查，并按风险自适应分配推理预算。输出答案、风险等级、校验记录、拒答状态及耗时，通过公开基准验证可靠性和效率。

项目不训练新的大型基础模型。第一版专注二维单图英文视觉问答，中文用于界面；不承诺中文医学问答、三维 CT/MRI 体数据、疾病诊断或真实临床性能。RAG、专家分割工具和多模型协同属于可选后续功能。

## 核心功能规划

| 功能 | 优先级 | 验收依据 |
|---|---|---|
| 单图问答、统一模型适配层 | P0 | 真实 MedGemma 输出、批量评测接口 |
| SE / VASE 基线复现 | P0 | 记录上游版本、参数和得分；真实数据小批次运行 |
| 动态风险决策与采样预算 | P0 | 固定预算对比，输出调用次数、风险与覆盖率 |
| 视觉反事实检查与过程展示 | P1 | 原图与扰动图比较；不将敏感性图称为真实病灶证据 |
| Gradio 本地交互界面 | P0 | 上传、问答、风险提示、推理日志、结果导出 |
| 实验评估、可复现报告 | P0 | 同一划分的基线/消融、原始结果、环境清单 |
| GEMeX 定位验证、第二模型 | P2 | 数据与许可具备时再做 |

## 文档导航

| 文件 | 内容 |
|---|---|
| [AGENTS.md](AGENTS.md) | Codex 首先读取的工程约束、实施顺序与验收规则 |
| [docs/01_PROJECT.md](docs/01_PROJECT.md) | 项目描述、客观意义、范围与预期目标 |
| [docs/02_UPSTREAM.md](docs/02_UPSTREAM.md) | GitHub 来源、数据集、论文、许可证和复用边界 |
| [docs/03_ARCHITECTURE.md](docs/03_ARCHITECTURE.md) | 模块架构、接口、数据结构、UI 与部署 |
| [docs/04_EXTENSIONS.md](docs/04_EXTENSIONS.md) | 自主扩展：风险路由、局部扰动、复核与拒答 |
| [docs/05_EVALUATION.md](docs/05_EVALUATION.md) | 基准、划分、指标、对比实验及验收 |
| [docs/06_FEASIBILITY.md](docs/06_FEASIBILITY.md) | 可行性、算力、环境与风险降级方案 |
| [docs/07_ROADMAP.md](docs/07_ROADMAP.md) | 里程碑、开发任务、交付物与检查项 |
| [docs/08_CODEX_START.md](docs/08_CODEX_START.md) | 可直接提交给 Codex 的首轮任务 |
| [configs/research_plan.yaml](configs/research_plan.yaml) | 待验证实验配置草案，不是可执行配置承诺 |
| [docs/M4_USER_GUIDE.md](docs/M4_USER_GUIDE.md) | 独立前端环境、常驻后端、SSH转发、三模式与严格拒答 |
| [docs/M4_DEMO_GUIDE.md](docs/M4_DEMO_GUIDE.md) | 先看界面不占GPU、真实问答启动、录屏顺序与收尾 |
| [docs/M4_SYSTEM_VALIDATION.md](docs/M4_SYSTEM_VALIDATION.md) | 真实GPU/API/浏览器验证及已发现的缓存失败与修复 |
| [docs/M4_CONFIRMATORY_PROTOCOL.md](docs/M4_CONFIRMATORY_PROTOCOL.md) | 117个保守官方test图像组、冻结规则与独立评价边界 |
| [docs/M4_CONFIRMATORY_RESULTS.md](docs/M4_CONFIRMATORY_RESULTS.md) | 真实独立结果、风险覆盖曲线、在线成本及结论边界 |
| [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | 第三方来源与公开仓库合规要求 |

## 开发顺序

先检查上游实现与真实模型最小推理；再复现 VASE 小样本流程；随后完成评估、风险路由、可视化；最后进行完整对比实验。

## 当前可运行内容

已提供真实MedGemma适配器、VASE/动态内核、环境与GPU检查，以及M4常驻模型服务和独立Gradio前端。新系统运行命令及缓存/拒答规则见[用户指南](docs/M4_USER_GUIDE.md)。核心包导入不需要torch、不自动下载模型；模型命令需要独立GPU环境和已授权校验的固定版本权重。基础CPU检查使用Python3.10/3.11独立环境：

```bash
python -m pip install wheel==0.45.1
python -m pip install --no-build-isolation --no-deps -e .
python -m unittest discover -s tests -v
python scripts/check_environment.py --output outputs/environment/check.json
```

`--require-gpu` 在 GPU 库/设备不可用时退出 2；CUDA 探测成功也不表示模型已可运行。实际本地/服务器检查、GPU 安装与人工密码 SSH 检查方式见 [环境与部署](docs/ENVIRONMENT_AND_DEPLOYMENT.md)。服务器所有新文件必须位于用户批准的存储根目录，具体路径保存在不提交的本地部署配置中。

- [实施状态、测试和阻塞项](docs/IMPLEMENTATION_STATUS.md)
- [固定上游版本与真实代码发现](docs/UPSTREAM_LOCK.md)
- [环境检查和实际部署方案](docs/ENVIRONMENT_AND_DEPLOYMENT.md)
- [RA-VASE设计](docs/M3_DESIGN.md)、[独立验证与公平实验协议](docs/M3_EXPERIMENT_PROTOCOL.md)
- [冻结协议与复现](docs/M3_FROZEN_PROTOCOL.md)、[六条件真实结果](docs/M3_FAIR_RESULTS.md)、[完整指标JSON](docs/m3_metrics.json)
- [冻结校准表](configs/m3_calibration.json)（三个接受阈值为None，不是可可靠接受答案的配置）

## 公开仓库声明

本项目为独立课程实践工程，不是 VASE 或 MedGemma 官方项目。第三方代码、模型和数据分别受其原始许可约束。不得公开模型权重、受限数据、凭证或患者资料。公开仓库不自动意味着开源许可；原创代码的许可证由维护者确认后添加。
