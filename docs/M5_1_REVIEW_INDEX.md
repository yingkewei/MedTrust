# M5.1 独立审阅入口

2026-12-03；研究起点为 `8f9ef5bf9fe92772e0a644d74422ea21bf28502b`。用户在研究结束后授权将情况提交GitHub供GPT分析。本页提供审阅材料，不表示GPT已经认可结果。

## 建议阅读顺序

1. [独立结论](M5_1_FINAL_CONCLUSION.md)：当前判断、正反证据、机会成本及可改变判断的新证据。
2. [真实GPU结果](M5_1_GPU_RESULTS.md)与[聚合JSON](m5_1_gpu_results.json)：计时边界、真实矩阵、配对区间、基线及离线诊断。
3. [预算敏感性](M5_1_BUDGET_SENSITIVITY.md)与[JSON](m5_1_budget_sensitivity.json)：1,500子集重聚类、F3退化、float32并列与稳定性。
4. [路由分析](M5_1_ROUTING_ANALYSIS.md)与[JSON](m5_1_routing_analysis.json)：开发集84条规则、seed专属阈值、开发CDF与等预算对照。
5. [设计](M5_1_DESIGN.md)、[实验协议/复现](M5_1_EXPERIMENT_PROTOCOL.md)、[协议配置](../configs/m5_1_protocol.json)。
6. [运行源码绑定清单](m5_1_runtime_source_manifest.json)与下面的代码。完整分析请求见[GPT审阅提示词](M5_1_GPT_REVIEW_PROMPT.md)。

## 需要独立检验的判断

| 命题 | 当前证据与边界 |
|---|---|
| Lite达到20%真实加速目标 | 未达到。验证30图、seed42下，相对原batch5 F11均值8.4964→7.8959秒，少7.07%，配对95%区间[-4.24%,16.93%]；候选减少29.09%不能代替延迟结果。 |
| 早停有计算价值 | 匹配2+3固定11下约30.23%均值节省，但该对照自身慢于原batch5；不能据此宣称总体优越。 |
| Lite风险优于固定预算 | AUROC/AP/AURC点估计有改善，风险差区间仍宽。F9的AUROC/AURC点估计更好，AP略低；未证明任一方案普遍优越或非劣效。 |
| 规则具有外部泛化性 | 20开发/30验证图重复使用；完整在线性能只有seed42，其他seed为同六图工程pilot。旧官方117已启发方向，不能再称新独立测试。 |
| 接受约束已通过 | 否。20% GREEN错误代理目标不变，阈值全None、接受覆盖0、接受错误率N/A；医学人工核对仍未完成。 |

## 代码与版本证据

- [audit.py](../research/m5_1/audit.py)：历史文件/433+743证据清单与输入连接核查。`--publication-docs`仅在发布时额外允许README导航修改，默认保护规则不放宽。
- [replay.py](../research/m5_1/replay.py)：`candidate_ids`、`score_subset`、缺失有向NLI补评和精确子集重聚类。
- [routing.py](../research/m5_1/routing.py)：`BudgetRule.stop`、开发CDF、搜索与对照。未来增益属于离线分析，不能成为在线输入。
- [online.py](../research/m5_1/online.py)、[run_gpu.py](../research/m5_1/run_gpu.py)、[verify.py](../research/m5_1/verify.py)：实际生成分块/随机流、真实GPU执行和逐候选核验。
- [evaluate_gpu.py](../research/m5_1/evaluate_gpu.py)、[report_gpu.py](../research/m5_1/report_gpu.py)、[uncertainty.py](../research/m5_1/uncertainty.py)：计时/风险汇总、配对bootstrap与报告。
- [测试](../tests/test_m5_1.py)：合成CPU夹具只验证工程性质，不冒充真实实验。

实际在线source-r02 ZIP SHA为 `cedcbbd7f32937e11dbb154d27189490ddd2378bb69982765bf7f37694db7b2f`。清单提供该私有ZIP中相关源码的字节SHA、当前文件SHA和关键函数AST比较；在线内核三文件字节相同，路由停止函数和子集评分函数AST相同。其他分析、输入保护、报告和发布代码有后续修改；当前整个提交并未重新跑过同一套GPU矩阵。AST一致也不证明依赖或全部执行环境等价，应结合模型/包锁、运行记录和差异审查。

## 可验证范围

公开源码和聚合JSON可供检查算法、统计口径、文档数字和结论是否一致。发布方报告的真实运行证据包括102次工程运行、350次性能运行、候选/评分匹配及511文件备份SHA；原始图像/QA/Token/NLI逐条记录、逐例GREEN标签和私有ZIP不公开。读者无法仅凭聚合结果独立验证这些原始记录或重算全部置信区间，文件哈希也不是独立验证。请在评审中将代码可核实项、发布方报告项和推断分开。

本次没有追加GPU实验、下载数据或改产品模式。已有F11快速/F21完整默认/D2NC等模式保留，Lite未集成UI。最终独立建议应由审阅者形成；有证据时可否定本项目当前判断。
