# 03 系统架构与接口约定

## 总体架构

```mermaid
flowchart TD
    A[单张医学影像和英文问题] --> B[输入检查与预处理]
    B --> C[MedGemma 低预算生成]
    C --> D[轻量不确定性与视觉反事实信号]
    D --> E{验证集校准的路由}
    E -->|低风险| F[输出候选答案]
    E -->|需要复核| G[追加采样和 VASE]
    G --> H[可选局部扰动检查]
    H --> I{最终风险阈值}
    I -->|可接受| F
    I -->|证据不足| J[拒答]
    E -->|无效输入| J
    F --> K[风险与推理日志、UI]
    J --> K
    K --> L[离线评估：参考答案及 GREEN]
```

在线流程不能访问参考答案与 GREEN 标签。低预算信号可仅使用语义熵和可用 token 置信信号；所有 VASE 实现细节以源码为准，不要求所有样本都计算完整 VASE。局部扰动为 P1，不阻塞 MVP。

## 推荐目录（待实现）

```text
src/medtrust/
  schemas.py           # 数据结构与协议
  models/base.py        # 生成适配协议
  models/medgemma.py    # 真实模型适配
  uncertainty/se.py    # 上游 SE 适配
  uncertainty/vase.py  # 上游 VASE 适配
  evidence/perturb.py  # 弱扰动/局部遮挡
  routing/policy.py    # 阈值及动态预算
  pipeline.py          # 端到端逻辑
  ui.py                # Gradio 本地界面
  evaluation/          # 指标、数据读取、参考标签、批量运行
scripts/               # 检查环境、模型 smoke test、复现及评估
configs/               # 实际实验配置和锁定参数
tests/                 # CPU 单测、可选 GPU integration
```

## 建议接口（契约，非已存在的 API）

`generate(image, question, generation_config, seed) -> list[Candidate]`；`score(image, question, candidates, config) -> RiskSignal`；`route(signals, budget, thresholds) -> Decision`；`run(request, config) -> AnalysisResult`。

Candidate：`text`, `normalized_text`（可选）, `token_logprobs`（可选，未获取时为 null）, `seed`, `generation_ms`。

Request：`sample_id`（可选公开基准标识）, `image`（PIL/本地临时对象）, `question`, `strategy`（direct/fixed_se/fixed_vase/dynamic/dynamic_evidence）。不接受真实患者 ID。数据路径不可直接回显。

RiskSignal：`name`, `raw_score`, `direction`（higher_is_risk 或 lower_is_risk）, `status`（ok/unavailable/error）, `method_version`, `details`（JSON 可序列化、脱敏）。不得用 0 替代不可用分数。

AnalysisResult：

```json
{
  "answer": null,
  "status": "abstained",
  "risk_level": "high",
  "risk_signals": [],
  "evidence": {"type": "perturbation_sensitivity", "available": false},
  "routing": {"strategy": "dynamic", "reason": "example_only", "num_generated": 0, "num_model_calls": 0},
  "timing_ms": {},
  "peak_gpu_memory_mb": null,
  "model_revision": null,
  "config_id": null,
  "simulated": true
}
```

以上 JSON 为接口示意，不是实测样本。真实结果必须 `simulated=false`，并按实际情况记录分数、推理次数、模型和运行版本。异常时 status=error，输出可理解错误，不泄露路径或密钥。计数区分生成候选数、前向/模型调用数；批量采样不能等同同次数前向。

## UI 功能

本地 Gradio：左侧图片预览、问题输入、模型/策略选择；右侧回答或拒答提示、原始风险指标、候选一致性、路由原因、时延。可选标签页比较固定/动态预算与汇总评测。敏感性图标明其不是病灶定位；不显示未经校准的正确率百分比。允许下载单次脱敏 JSON 或汇总 CSV；默认不落盘图像。

## 部署

Linux GPU 端运行 PyTorch 与 Gradio，默认 `127.0.0.1`、禁用 share；Windows 可经 SSH 端口转发查看界面。GREEN 与推理环境隔离，通过离线 JSONL 交换；不引入数据库/微服务作为硬性前置。上传格式先限制 PNG/JPEG，验证 MIME/解码、像素上限、异常输入；DICOM/NIfTI 后续另行评估，避免元数据泄漏。
