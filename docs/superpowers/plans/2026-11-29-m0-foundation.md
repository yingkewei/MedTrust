# MedTrust M0 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** 核查真实上游与运行资源，交付可测试的最小 Python 工程和可执行环境诊断，明确真实推理尚未满足的条件。

**Architecture:** `src/medtrust/` 只提供独立数据契约、模型协议和标准库环境探测。上游固定到被忽略的 `external/`，本阶段不复制其算法、不实现 SE/VASE 替代公式。Linux 服务器先只读检查；本地独立 Python 3.10 venv 用于 CPU 测试，不修补全局环境。

**Tech Stack:** Python 3.10/3.11、dataclasses、typing.Protocol、unittest、setuptools；GPU 推理依赖在服务器检查后另行确定。

用户已要求本轮直接实施，因此在当前会话逐步执行和检查，不另起执行选择审批。上述 superpowers 执行技能未安装；按本计划和根 AGENTS.md 手工逐项执行。

---

## Task 1: 上游源码和许可证据

**Files:** 创建 `docs/UPSTREAM_LOCK.md`；更新 `docs/02_UPSTREAM.md`、`THIRD_PARTY_NOTICES.md`。

- [x] 固定 VASE、MedGemma、GREEN、旧语义熵参考及 Gradio 的 commit。对每项记录 URL、许可文件/声明、实际阅读入口、依赖和未执行项。
- [x] 阅读 VASE 的 `main_hall_det.py`、`SeEntLib/demo.py`、`semantic_entropy.py`、间接导入文件、`green_eval.py`、`hall_det_eval.py`；记录回答温度与辅助采样温度、样本数、双 GPU 硬编码、NLI 模型、分数方向、GREEN 标签和 AUG 定义。
- [x] 阅读 MedGemma 官方 notebook 的代码单元，GREEN 的安装元数据/推理类，以及旧语义熵仓库迁移说明。不要将源码审阅记为运行通过。
- [x] 验证外部代码未进入项目待提交清单：`git status --short --untracked-files=all`；预期不包含 `external/`。

## Task 2: 可复用环境检查与人工 SSH 登录

**Files:** 创建 `src/medtrust/environment.py`、`scripts/check_environment.py`、`scripts/check_server.sh`、`scripts/connect_server.ps1`、`tests/test_environment.py`。

- [x] 先定义失败和缺依赖的测试，不让缺失的 torch 被当成 CPU 推理成功。例如：

```python
def test_missing_torch_is_not_ready(self):
    from medtrust.environment import gpu_blockers
    self.assertIn("torch_unavailable", gpu_blockers({"torch": {"status": "missing"}}))
```

- [x] 运行 `python -m unittest discover -s tests -v` 确认新接口尚不存在；随后实现显式 `ok/missing/error` 状态，隔离子进程探测 torch 并设置超时，报告 CUDA/BF16/显存、版本和磁盘。默认不探测网络、不读取或输出认证 token，不安装任何软件。
- [x] Windows 登录脚本调用原生 `ssh`，用户在可见终端输入密码；通过 stdin 传入只读 Linux 检查脚本，stdout 保存到 gitignored `outputs/`。将 SSH host key 写入被忽略的 `external/`；不保存密码，不自动接受更换过的 key。
- [x] 服务器脚本只读检查 GPU/driver、Python、conda 环境名称、磁盘、内存、Git/HF 网络连通性。原始机器信息只保留本地，公开文档仅记录去标识结论。
- [x] 使用本地/服务器真实输出填写状态；认证失败、缺库、导入错误、超时分别记录。

## Task 3: 最小可安装契约

**Files:** 创建 `pyproject.toml`、`src/medtrust/__init__.py`、`src/medtrust/schemas.py`、`src/medtrust/models/__init__.py`、`src/medtrust/models/base.py`、`tests/test_contracts.py`。

- [x] 契约用 dataclass：GenerationConfig 显式携带 seed/预算/温度；Candidate 带 simulated 标志；GenerationBatch 携带真实生成次数、调用数、模型 revision 和耗时；RiskSignal 不可用时保留 null。Protocol 不提供默认 mock 后端。
- [x] 先测试缺失分数、NaN、非法预算、负耗时、模拟/真实混用和 JSON 序列化。数值校验示例：

```python
if self.status == "ok" and (self.raw_score is None or not math.isfinite(self.raw_score)):
    raise ValueError("An available score must be finite")
```

- [x] 执行测试确认失败后实现契约；核心包仅依赖标准库，模型运行库后装，CPU 环境导入不隐式加载 torch 或下载权重。
- [x] 使用独立 Python 3.10 `.venv` 安装 `pip install --no-build-isolation --no-deps -e .`，运行 `python -m unittest discover -s tests -v` 和环境诊断；记录真实结果。

## Task 4: 部署方案与阶段验收

**Files:** 创建 `docs/ENVIRONMENT_AND_DEPLOYMENT.md`、`docs/IMPLEMENTATION_STATUS.md`；更新 `README.md`、`docs/07_ROADMAP.md`。

- [x] 分别列出 CPU 工程环境、MedGemma/SE/VASE 主环境、GREEN 独立环境；安装命令给出候选版本和选择理由，明确尚未通过真实 GPU 验证的组合。
- [ ] 真实 smoke 只在 CUDA 可用、HF 权重授权和合法开发样本具备时执行；不自动下载大权重，不读取测试标签作在线信号。当前前置条件不满足，已登记 skipped。
- [x] 验收命令：`python -m unittest discover -s tests -v`、`python scripts/check_environment.py`、`git diff --check`、`git status --short --untracked-files=all`。测试通过后才将 Task 2/3 完成标记写入状态。
- [x] 状态记录 M0 的已核查项与依赖阻塞、M1/M2 的未执行原因，提供下一阶段最小任务。未经用户确认不提交或推送远端。

## 计划自审

本轮覆盖用户要求的理解/复用/环境/测试/状态记录；没有将 M1 真实运行作为缺 GPU 时的强制完成项。自主扩展属于 M3 以后。本计划无算法重写、无伪造实验、无模型自动下载、无全局包修改、无远端推送。

## 执行结果

2026-11-29：本轮审阅、诊断、工程基础与文档交付完成，最终18项CPU测试通过。GPU安装与模型smoke未执行，原因及未完成阶段单独记录于IMPLEMENTATION_STATUS.md。开发结束后用户明确要求将当前代码和状态同步GitHub，本次提交据此整理。真实smoke保留未勾选，不能将前置条件核查当成模型运行完成。
