# 08 Codex 首轮实施指令

在 Codex 中选择 MedTrust 仓库后，可直接发送下方指令。不要一轮要求完成整个工程。

> 请阅读根目录 AGENTS.md、README.md 和 docs/ 下所有规划文档。当前项目仅完成设计，请按 docs/07_ROADMAP.md 优先完成 M0（T00/T01），在资源允许时推进 M1 的真实 MedGemma smoke test。先检查仓库状态、Python/GPU/CUDA 和可用网络，核查 VASE 官方仓库的实际代码入口、依赖、许可证、commit SHA、数据要求和 SE/VASE/GREEN 流程。创建 docs/UPSTREAM_LOCK.md 与 docs/IMPLEMENTATION_STATUS.md，记录实际发现、版本、阻塞项和下一步。再设计最小 Python package、模型接口、环境检查脚本和 CPU 单测；如果缺少 GPU、HF 权重授权或网络，不要伪造运行结果，不要自动下载大模型或上传数据。明确区分 mock 和真实测试，不使用未经许可的患者数据，不提交模型权重/数据/token。按 AGENTS.md 提供实际测试命令、结果和文件修改清单。本轮不要实现 RAG、Agent 或三维分割。

后续任务示例：

- M2：基于已固定上游 commit 实现 SE/VASE 适配器与离线评估接口，真实小样本验证，记录差异。
- M3：实现两阶段动态预算、阈值与拒答，使用验证集校准，在相同测试协议下比较固定 VASE。
- M4：实现本地 Gradio UI、异常输入处理、脱敏结果导出及集成测试。
- M5：有余力时实现局部反事实敏感性并开展消融，最后输出真实图表和报告。

每轮请 Codex 更新实现状态，不要把计划任务勾成已完成，除非已有实际验收证据。
