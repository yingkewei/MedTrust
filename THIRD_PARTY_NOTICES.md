# Third-party notices / 第三方说明

M2的`src/medtrust/scoring/fixed.py`包含对固定VASE主流程的分布对齐/分数编排适配，保留原版权和完整MIT许可于`licenses/VASE-MIT.txt`。其余算法函数和扰动定义从本地固定上游快照原样选择加载，不在公开仓库再分发其完整源码。本地`external/`上游快照由Git忽略，不随项目发布；没有模型权重或数据集纳入提交。具体版本、许可证据及复用边界见`docs/UPSTREAM_LOCK.md`和`docs/M2_UPSTREAM_ADAPTATIONS.md`。

- VASE (https://github.com/Merrical/VASE)：MIT；如复制或修改代码，须保留原版权和完整许可声明；检查其所借鉴代码的各自许可。
- MedGemma (https://github.com/google-health/medgemma)：代码许可按固定版本核查；权重 https://huggingface.co/google/medgemma-4b-it 受 Health AI Developer Foundations 独立条款约束。
- Gradio (https://github.com/gradio-app/gradio)：Apache-2.0；遵守原许可、适用 NOTICE 和版权要求。
- semantic_uncertainty、GREEN、GEMeX、LLaVA-Med、VQA-RAD、SLAKE 及其依赖、权重、数据：各自许可及访问协议单独核查；尤其 LLaVA-Med 的研究许可和 GEMeX 的影像获取限制，不假设可自由再分发。
- 语义熵旧仓库 lorenzkuhn/semantic_uncertainty 为 MIT；Nature 2024 对应 jlko/semantic_uncertainty 为 Clear BSD，两者不可混同。VASE 内部 SE 的逐文件来源及相应声明需在实际复制前确认。
- GREEN 固定快照的 setup.py 声明 MIT，但未找到独立 LICENSE 文件；本项目当前不复制或再分发其源码，权重还需另核许可。

在 docs/UPSTREAM_LOCK.md 逐项记录复用文件、来源、commit、许可证和修改。公开仓库仅可发布有权公开的原创代码和允许再分发的第三方内容。当前未为原创内容指定许可证，等待维护者明确决定；公开可读不等于授权任何人再利用。不要在仓库中嵌入私人科研数据、学生个人信息或真实患者数据。
