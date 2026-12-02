# MedTrust

**基于多模态大模型与视觉证据校验的可信医学影像智能分析系统**

Trustworthy Medical Image Analysis System Based on Multimodal Large Language Models and Visual Evidence Verification

> 项目状态（2026-12-02）：M0、M1、M2已验收，用户最新审查提交为4180ffd。M3.1续轮已完成真实GPU集成和开发/验证研究，**独立算法收益尚未验收，不进入M4**。本次公开发布已获用户授权。固定MedGemma-4B-IT以BF16运行，模型/数据版本不变，详见[实施状态](docs/IMPLEMENTATION_STATUS.md)。
>
> M2真实开发基线已通过，见[M2报告](docs/M2_GPU_RESULTS.md)。M3本轮已完成源码完整性修复、20/30/40数据冻结、30例独立校准及40例六条件真实内部实验，见[M3完整报告](docs/M3_FAIR_RESULTS.md)。当前校准规则未获得接受阈值，动态条件均运行完整预算；缓存减少NLI调用，整体时延收益较小，batch5固定基线更快。未证实动态预算或医学可靠性改善。M3首轮实现与内部评估完成，算法优化未结项；UI未实施。
>
> 仅用于科研、教学和公开基准评测；不用于临床诊断、治疗决策或真实患者管理。不要上传真实患者数据。

M3.1续轮：42例次工程pilot、150组三seed真实候选采集、120例次在线对比、2条真实校准加载smoke全部通过；本地70项CPU通过，433文件完整证据备份SHA通过。30图seed42上固定21平均16.471秒、探针动态15.327秒、无探针动态13.695秒、固定11为8.422秒；停止不等于接受，所有校准阈值仍None。其他seed存在较大风险漂移，不能把本轮时延下降称为已验证的可靠性收益。见[本轮真实结果](docs/M3_1_RESULTS.md)、[三seed分析](docs/M3_1_DEV_VALIDATION_RESULTS.md)及[审阅入口](docs/M3_1_REVIEW_INDEX.md)。原M2/M3 V1结果保留；官方test仅图像审计、未确认性推理，人工核对0/12。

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
| [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | 第三方来源与公开仓库合规要求 |

## 开发顺序

先检查上游实现与真实模型最小推理；再复现 VASE 小样本流程；随后完成评估、风险路由、可视化；最后进行完整对比实验。

## 当前可运行内容

已提供核心契约、真实 MedGemma 适配器、环境诊断、GPU 算子检查和已实际运行的最小医学 VQA smoke 命令，无 UI。核心包导入不需要 torch、不自动下载模型；模型命令需要独立 GPU 环境和已授权校验的固定版本权重。基础 CPU 检查使用 Python 3.10/3.11 独立环境：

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
