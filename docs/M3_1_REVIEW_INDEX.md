# M3.1当前审阅入口

2026-12-02，续轮起点4180ffd。本轮真实GPU集成、工程验证、开发/验证研究及证据备份已完成；独立算法收益未验收，未进入M4；本次GitHub公开发布已获用户授权。本轮不再等待整体方案审阅才开展工程。

| 材料 | 内容 |
|---|---|
| [当前实施状态](IMPLEMENTATION_STATUS.md) | 逐项完成/失败/限制及未完成事项 |
| [本轮真实结果](M3_1_RESULTS.md) | 42例次pilot、150三seed采集、120在线对比、2校准smoke、真实时延/显存/调用及结论 |
| [开发/验证三seed研究](M3_1_DEV_VALIDATION_RESULTS.md) | 规则选择、跨seed风险漂移、PAV、AUG/RCC/AURC、匹配覆盖与不可达阈值 |
| [GPU pilot](M3_1_GPU_PILOT.md) | 七条件、强制路径、缓存/固定评分等效及真实失败 |
| [R02执行协议](M3_1_PROTOCOL_R02.md) | 实际矩阵、研究/校准数据角色、源码冻结及正式测试边界 |
| [运行/校准绑定](M3_1_RUNTIME_BINDING.md) | 采样身份、策略/执行FP3、calibration.v3与源码快照 |
| [官方test审计](M3_1_OFFICIAL_TEST_AUDIT.md) | 无答案图像/近重复审计，197候选组不等于开放式测试已启动 |
| [12例人工核对](M3_1_HUMAN_REVIEW.md) | 原图HTML及填写说明，医学人工核对仍0/12 |
| [验证记录](M3_1_VALIDATION.md) | 当前CPU/GPU/备份与旧4180ffd记录的区别 |

保留[原失败分析](M3_1_FAILURE_ANALYSIS.md)、[历史重放及补齐勘误](M3_1_REPLAY.md)、[V2设计](M3_1_V2_DESIGN.md)、[完整研究矩阵](M3_1_EXPERIMENT_MATRIX.md)、[原协议v0.1](M3_1_EXPERIMENT_PROTOCOL.md)及[4180ffd交接/过早停点原因](M3_1_HANDOFF.md)。旧文的“未开展GPU”是其当时状态，当前以本页及实施状态为准。

独立结论：工程与真实运行证据已补齐；低预算稳定未能保证跨seed满预算风险保真，原20%目标仍无可用接受阈值，不能将本轮提交准备当作算法收益验收。图像/问答/逐例标签留私有outputs；公开只有许可允许的聚合证据和代码。本次GitHub提交/推送已获用户授权，不把发布等同于算法验收。
