# MedTrust M1 Real Inference Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 获取可审核的真实 google/medgemma-4b-it 单图英文 VQA 结果，记录版本、输出、时间、显存与实际阻塞。

**Architecture:** 复用官方 Transformers 模型和 processor，在既有 VisionQAModel 协议下增加一个真实适配器和 smoke CLI。先排障实际网络、创建独立 Python3.11 环境并验证GPU运算，再经用户确认权重授权/下载后执行。只对当前文件做通用化，不改Git历史，不增加路由、UI或其他算法。

**Tech Stack:** Python3.11、PyTorch CUDA、Transformers、Pillow、huggingface_hub、unittest。

用户已要求直接实施，沿用当前会话逐项执行；未安装 superpowers 执行技能，因此依本计划和 AGENTS.md 执行，不另起任务或自动推送。

## Task 1: 网络与环境的实际阻塞

**Files:** `scripts/m1_preflight.sh`；原始报告只进gitignored `outputs/`。

- [x] 执行实际DNS/TLS与官方元数据排障；保持HTTPS验证，通过本机官方请求取得短期官方CDN链接并在服务器完成下载。主站DNS/TLS原始原因仍未根治，不将绕过故障写成根因修复。
- [x] 环境位于用户指定conda_envs根目录，名称medtrust-m1-py311；项目/模型/缓存/数据/临时文件均在允许根目录，不修改base和系统包。
- [x] 独立环境pip check、CUDA真实张量运算与BF16/FP32参考误差测试通过，记录版本、GPU及显存。45个下载wheel核对官方PyPI SHA256，整理Linux3.11哈希清单。

## Task 2: 固定来源、授权和获取

**Files:** `docs/UPSTREAM_LOCK.md`、`docs/IMPLEMENTATION_STATUS.md`；本地下载说明进gitignored报告。

- [x] 官方API锁定SHA/大小，已取得用户条款与大下载确认；凭证由用户在隐藏终端输入，未公开或传到服务器。
- [x] 固定模型/processor同一40位revision，官方LFS SHA256与普通文件Git blob哈希校验完成，加载前再核对完整快照SHA256。
- [x] 使用官方示例CC0胸片，保存来源/许可/JPEG SHA256；仅作开发smoke。

## Task 3: 真实适配器和最小CLI

**Files:** `src/medtrust/models/medgemma.py`、`scripts/smoke_medgemma.py`、`scripts/gpu_smoke.py`、`tests/test_medgemma.py`。

- [x] 5项新增CPU测试覆盖revision、prompt、缺失/损坏快照和依赖失败无回退；全套23项通过。续接解码由真实模型测试验证，慢tokenizer终止标记问题实际复测修正。
- [x] 复用官方AutoModel/AutoProcessor/apply_chat_template，BF16/batch1/SDPA，禁止自动CPU/量化/模拟回退，未实现视觉编码器。
- [x] 同步CUDA计时；记录加载/预处理/生成、候选/调用数、token IDs、显存、设备、revision及采样参数，不读参考答案。
- [x] CLI本地许可样本和SHA256检查、原始JSON、simulated=false与异常日志完成，原始答案不进入公开仓库。

## Task 4: 真实验收与公开文档

**Files:** `docs/IMPLEMENTATION_STATUS.md`、`docs/ENVIRONMENT_AND_DEPLOYMENT.md`、`docs/UPSTREAM_LOCK.md`、`AGENTS.md`、`README.md`。

- [x] 真实RTX4070 Ti SUPER首调用/重复调用通过，最终约1.573s/0.938s，推理峰值allocated 8319.294MiB；与CPU、GPU算子检查分别登记。
- [x] 公开信息通用化并扫描，真实配置与原始日志继续被Git忽略；未改Git历史。
- [x] 明确1主回答+10原图+10扰动，分别计预算，本轮未实现动态策略。
- [x] 本地/服务器23项CPU测试、真实GPU算子、真实模型、源码manifest、取回证据ZIP哈希与git diff --check完成。初轮格式异常、下载/启动失败及恢复均保留，未伪造结果。
