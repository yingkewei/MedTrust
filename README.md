# MedTrust

**基于多模态大模型与视觉证据校验的可信医学影像智能分析系统**

Trustworthy Medical Image Analysis System Based on Multimodal Large Language Models and Visual Evidence Verification

> 项目状态：已完成首轮上游源码审阅、环境诊断及最小工程基础，18 项 CPU 测试通过。GPU 主环境与权重访问仍未就绪，尚未实现真实模型推理或完成实验。实际进度见 [实施状态](docs/IMPLEMENTATION_STATUS.md)；所有性能指标仍是待验证目标。
>
> 仅用于科研、教学和公开基准评测；不用于临床诊断、治疗决策或真实患者管理。不要上传真实患者数据。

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

目前只有可安装的核心契约、模型协议和环境诊断工具，无真实问答或 UI 命令。核心包不需要 torch，不自动下载模型。使用 Python 3.10/3.11 独立环境：

```bash
python -m pip install wheel==0.45.1
python -m pip install --no-build-isolation --no-deps -e .
python -m unittest discover -s tests -v
python scripts/check_environment.py --output outputs/environment/check.json
```

`--require-gpu` 在 GPU 库/设备不可用时退出 2；CUDA 探测成功也不表示模型已可运行。实际本地/服务器检查、候选 GPU 安装方案及人工密码 SSH 检查方式见 [环境与部署](docs/ENVIRONMENT_AND_DEPLOYMENT.md)。服务器所有新文件只能放在用户指定的 `/media/userdisk4/kwying/` 下。

- [实施状态、测试和阻塞项](docs/IMPLEMENTATION_STATUS.md)
- [固定上游版本与真实代码发现](docs/UPSTREAM_LOCK.md)
- [环境检查和部署候选方案](docs/ENVIRONMENT_AND_DEPLOYMENT.md)

## 公开仓库声明

本项目为独立课程实践工程，不是 VASE 或 MedGemma 官方项目。第三方代码、模型和数据分别受其原始许可约束。不得公开模型权重、受限数据、凭证或患者资料。公开仓库不自动意味着开源许可；原创代码的许可证由维护者确认后添加。
