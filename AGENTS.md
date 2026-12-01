# AGENTS.md — Codex 开发约定

## 先读什么

开始任何开发前，按顺序阅读 README.md、docs/01_PROJECT.md、docs/02_UPSTREAM.md、docs/03_ARCHITECTURE.md、docs/04_EXTENSIONS.md、docs/05_EVALUATION.md、docs/06_FEASIBILITY.md、docs/07_ROADMAP.md、docs/08_CODEX_START.md、THIRD_PARTY_NOTICES.md，再核对 docs/IMPLEMENTATION_STATUS.md、docs/UPSTREAM_LOCK.md 和实际代码。M0/M1及M2真实20例开发基线已通过；M2结果见docs/M2_GPU_RESULTS.md。M3已完成20/30/40冻结、独立验证校准及40例六条件真实内部实验，见docs/M3_FAIR_RESULTS.md；三个接受阈值均为None，未证实动态候选节省，不能把全拒答称为可靠性改善。首轮两例技术记录在docs/M3_RESULTS.md，人工医学答案核对及官方test新全量评估未完成。M4及以后未实施，本轮成果未经用户确认不得推送。

## 工作准则

- MVP 是二维单图英文医学 VQA；必须实现真实模型推理、SE/VASE、动态路由、实验及本地 Web UI。用户可以选择分阶段实现，不要一次性引入 RAG/Agent/分割。
- 上游 VASE 是参考基线而非本项目创新；先获取并记录准确 commit SHA、代码入口、依赖、模型 ID、参数、数据来源、许可，不能根据文档猜测函数名或自行修改公式后称为官方复现。
- 独立实现放在 src/medtrust/，上游仓库优先单独 clone 到 gitignored external/；如需复制代码先核查许可和保留版权/NOTICE，记录改动。不要复制整个仓库、模型或数据进入本仓库。
- 真实运行与 mock 严格分开。Mock 仅用于 CPU 单测、UI 接口测试，界面和输出必须标记 simulated；真实失败不得静默回退 mock，不得伪造结果。缺少 GPU/权重/访问权限时记录 blocker 和未完成测试。
- Python 版本和 CUDA/PyTorch/Transformers 组合以实测为准，初选 Python 3.10/3.11、Linux CUDA；GREEN 单独环境。不要全局改系统包或驱动；不得将凭证写入代码、命令日志或提交。
- 服务器允许的存储根目录、项目路径、环境根目录和 Conda 启动器由用户指定，实际值保存在 gitignored `configs/deployment.local.env`；通用模板见 `configs/deployment.env.example`。环境使用 `$MEDTRUST_ENV_ROOT/medtrust-m1-py311`，模型/包缓存、数据、临时文件及输出使用 `$MEDTRUST_ROOT` 内路径。二者必须都在 `$MEDTRUST_ALLOWED_ROOT` 内，不占用系统盘、用户主目录或其他用户目录，不修改系统和 Conda base。
- 先按小步任务开发，每步先确认接口、最小测试、再集成；提供可复现命令、失败说明、实际运行输出。不得未经明确许可提交大文件、公开数据、自动推送远端或强制推送。
- 使用类型标注、dataclass/Pydantic 或等价结构、明确异常、配置化随机种子和模型参数；记录生成次数、耗时、设备、峰值显存、分数方向和版本。
- 线上推理不能读取参考答案、测试标签或 GREEN 真实评分。所有阈值/权重在验证集确定并冻结；按图像 ID 分组防泄漏。测试集只用于最终评估，重复使用公开基准时披露。
- 视觉扰动和输出一致性仅代表模型敏感性，不等同真实医学证据或因果解释；原始分数不得显示成“诊断正确概率”。拒答需保留可审核日志但默认 UI 不展示低可信候选为最终结果。
- 禁用公开 Gradio share；仅绑定 localhost，远端优先 SSH 端口转发；不保存上传图片和个人信息。只使用有许可的教学/科研数据。不做临床决策。

## 推荐工作流

1. 检查当前代码、文档、git 状态；列明本轮范围与约束，优先完成 docs/07_ROADMAP.md 中最早的未完成任务。
2. 编写最小实现和测试；先运行 CPU 单测，再运行可用的 GPU smoke test；报告命令、实际结果与跳过理由。
3. 更新 docs/IMPLEMENTATION_STATUS.md（开发时创建），记录完成项、待办、测试、版本和偏差；实验只提交去标识且许可允许的汇总指标，不提交原始医学图像或模型回答数据。
4. 不擅自扩大范围、改实验目标或调测试集；必要变化写明理由。完成任务后给出改动文件和下一阶段建议。

## 交付底线

每个阶段必须可独立验收；没有真实模型运行证据不能称为已复现。VASE 等效性须对照固定上游提交和相同输入/采样配置；如有差异报告，不强行宣称论文数值重现。
