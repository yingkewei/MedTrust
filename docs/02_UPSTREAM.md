# 02 开源来源、复用策略及数据

核心资料核查日期：2026-11-29。首轮已检查关键上游真实源码和许可并固定 commit，详见 [UPSTREAM_LOCK.md](UPSTREAM_LOCK.md)。GPU 依赖安装、模型权重及真实推理尚未实测。公开可见不代表任意再分发。

| 优先级 | 项目 | 作用与复用方式 |
|---|---|---|
| P0 | [Merrical/VASE](https://github.com/Merrical/VASE) | MICCAI 2025 官方代码；优先外部 clone，复现后适配独立评分接口；MIT，保留原版权及许可 |
| P0 | [Google-Health/medgemma](https://github.com/google-health/medgemma) | 官方模型示例；[4B-IT 权重与条款](https://huggingface.co/google/medgemma-4b-it)，权重需单独接受 Health AI Developer Foundations 条款 |
| P0 | [lorenzkuhn/semantic_uncertainty](https://github.com/lorenzkuhn/semantic_uncertainty)、[jlko/semantic_uncertainty](https://github.com/jlko/semantic_uncertainty) | 前者是已弃用的 ICLR 2023 旧实现；后者对应 Nature 2024，许可为 Clear BSD。VASE 内含适配版，先使用固定 VASE 的 SE，不重复集成 |
| P0 | [Stanford-AIMI/GREEN](https://github.com/Stanford-AIMI/GREEN) | 医学文本错误评估；VASE 离线参考评分；单独环境，需参考答案，不放在线推理 |
| P0 | [gradio-app/gradio](https://github.com/gradio-app/gradio) | Web 界面，Apache-2.0；本地私有服务 |
| P1/P2 | [Awenbocc/GEMeX-Project](https://github.com/Awenbocc/GEMeX-Project) | ICCV 2025 可定位、可解释的胸片 VQA 基准；数据访问及许可另核查 |
| P2 | [microsoft/LLaVA-Med](https://github.com/microsoft/LLaVA-Med) | 第二模型对照；研究许可及其模型权重条款单独核查 |
| P0 | [huggingface/transformers](https://github.com/huggingface/transformers), [pytorch/pytorch](https://github.com/pytorch/pytorch), [scikit-learn/scikit-learn](https://github.com/scikit-learn/scikit-learn) | 模型、张量、指标计算；选定实际兼容版本后锁定 |

## VASE 官方实现入口（公开 README）

- `main_hall_det.py`：生成 VQA 回答及 RadFlag、SE、VASE 评分，官方 README 示例使用 MedGemma-4b-it、temperature=0.1、RAD-VQA 开放式测试样本。
- `SeEntLib/`：语义熵相关实现。具体聚类、概率归一化和视觉扰动应阅读源码与论文，不自行臆造。
- `green_eval.py`：独立 GREEN 环境，官方示例 `CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 green_eval.py`。
- `hall_det_eval.py`：汇总幻觉检测 AUC、AUG。AUG 定义按论文或代码复现，不凭缩写猜测。

论文的原始实验模型与公开仓库当前示例不完全相同：论文评估包含 CheXagent 与 LLaVA-Med，当前代码示例采用 MedGemma；复现 README 不等于复现论文全部结果。

## 数据集

| 数据 | 用法 | 入口 |
|---|---|---|
| VQA-RAD | 主基准，优先开放式；闭合式分开评估 | [原始 OSF](https://osf.io/89kps/), [论文](https://www.nature.com/articles/s41597-018-0022-8), [HF 镜像](https://huggingface.co/datasets/flaviagiammarino/vqa-rad) |
| SLAKE | 外部验证，可选；英文子集及视觉问题分类 | [HF 数据卡](https://huggingface.co/datasets/acbbb/SLAKE) |
| GEMeX | 胸片定位可选评测；先确认影像来源、访问协议 | [官方 GitHub](https://github.com/Awenbocc/GEMeX-Project) |

不得把医学图像/原始问答、权重和认证文件提交到公开仓库。先检查来源、数据许可、划分与潜在图像重叠；数据访问不具备时记录，不使用随意网上抓取的患者图像。教学演示只采用明确许可数据或合成样例。

## 核心参考文献

- Liao, Z., Hu, S., Zou, K., Fu, H., Zhen, L., Xia, Y. Vision-Amplified Semantic Entropy for Hallucination Detection in Medical Visual Question Answering. MICCAI, 2025. [会议页面](https://papers.miccai.org/miccai-2025/1005-Paper0083.html), [arXiv](https://arxiv.org/abs/2503.20504).
- Lau et al. A dataset of clinically generated visual questions and answers about radiology images. Scientific Data, 2018. [原文](https://www.nature.com/articles/s41597-018-0022-8).
- Farquhar et al. Detecting hallucinations in large language models using semantic entropy. Nature, 2024. [作者代码](https://github.com/jlko/semantic_uncertainty).
- GREEN: Generative Radiology Report Evaluation and Error Notation. Findings of EMNLP 2024. [作者代码](https://github.com/Stanford-AIMI/GREEN).

已新增 `docs/UPSTREAM_LOCK.md`，记录 URL、源码 SHA、许可证据、实际阅读文件和复用决策。模型 revision、数据版本在实际授权获取时补充；未获取项明确标记未验证。
