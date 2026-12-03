# MedTrust M4 使用与部署

查看界面和录屏的逐步操作见[M4演示指南](M4_DEMO_GUIDE.md)，可先只启动前端、不加载GPU模型。

本系统用于有合法许可、已去标识的科研/教学单图英文问答，不接收真实患者资料。原始SE/VASE/RadFlag不是医学正确概率。人工医学核对仍为0/12，GREEN只是离线文本代理。

## 选择模式

| 模式 | 实际预算与用途 |
|---|---|
| 快速固定预算 F11C | 1主回答+5原图+5扰动候选，辅助batch5，NLI缓存 |
| 完整固定预算 F21C | 1主回答+10原图+10扰动候选，默认研究基线 |
| 自适应预算 D2NC | 实验性11→21预算；停止计算与接受答案分开 |

D2C保留为探针消融，供冻结实验使用，不作为第四个主要UI模式。所有模式复用固定版本MedGemma BF16、Stream概率提取及原VASE/NLI实现，不自动下载或更换模型。

上传PNG/JPEG（不超过10MiB、1600万像素、单边8192），输入半角英文问题，确认资料许可后分析。当前固定seed42；不支持中文问答。问题、模式或输出策略改变后，界面清除旧结果，需重新分析。

**研究分析**显示明确标记的未经可靠性验证候选、辅助回答、语义簇及风险信息，不生成“可信诊断”。**严格拒答**遵循原冻结风险映射；当前阈值全部为None，正常拒答，最终答案及导出JSON均不含候选回答文本。零接受覆盖不是可靠性收益；接受错误率为N/A。

## 环境与启动

先在`configs/deployment.local.env`填写已批准路径，模板为`configs/deployment.env.example`。以下变量均须指向同一个批准存储根目录；不修改系统Python或Conda base。模型、缓存、上传临时缓存和日志不进入Git。

在已验证的模型环境旁建立独立前端环境，已有部署不重复安装。将临时路径和pip缓存设置在批准目录后再建环境：

```bash
set -a
. configs/deployment.local.env
set +a
export TMPDIR="$MEDTRUST_ROOT/.tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export XDG_CACHE_HOME="$MEDTRUST_ROOT/.cache/xdg"
export XDG_CONFIG_HOME="$MEDTRUST_ROOT/.config"
export PIP_CACHE_DIR="$MEDTRUST_ROOT/.cache/pip"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME"
"$MEDTRUST_ENV_ROOT/medtrust-m1-py311/bin/python" -m venv "$MEDTRUST_ENV_ROOT/medtrust-m4-ui-py311"
"$MEDTRUST_ENV_ROOT/medtrust-m4-ui-py311/bin/python" -m pip install -r requirements-m4-ui.lock.txt
```

前端锁定Gradio6.33.0；其NumPy/Pillow等依赖与原模型、GREEN环境隔离。模型环境继续使用已实测PyTorch2.6.0、Transformers4.53.3，不在模型环境安装Gradio。前端额外的浏览器验收驱动不是运行服务所需依赖。

后端需两张经检查的RTX4070TiSUPER：第一张用于BF16 MedGemma，第二张用于FP32 NLI。使用完整GPU UUID，不能凭数字索引假定物理设备。启动前以`nvidia-smi`检查空闲显存和当前进程；不得停止其他任务。首次有效请求进行资源预检、真实BF16算子测试及固定权重加载，后续请求复用常驻模型。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${MEDTRUST_GENERATION_GPU_UUID},${MEDTRUST_NLI_GPU_UUID}"
"$MEDTRUST_ENV_ROOT/medtrust-m1-py311/bin/python" research/m4/product_backend.py --root "$MEDTRUST_ROOT" --port 8765
```

另一个终端运行前端，无需暴露GPU：

```bash
export CUDA_VISIBLE_DEVICES=""
"$MEDTRUST_ENV_ROOT/medtrust-m4-ui-py311/bin/python" research/m4/frontend.py --root "$MEDTRUST_ROOT" --port 7860
```

`backend.py`保留确认性实验实际使用的v1源码；面向交互部署的`product_backend.py`独立版本使用仓库内的聚合校准artifact，无需下载旧原始问答记录。两者都复用原V2内核、采样器、fixed.py及已部署权重。不要在同一GPU对上同时启动两个后端。完整实验有独立不可变源码快照和封存指纹，不能用产品更新替换历史运行版本。

## 远程访问

服务只绑定127.0.0.1，`share=False`。在本地终端使用自己配置的SSH别名，不在公开文档填写内网地址或个人路径：

```bash
ssh -N -L 7860:127.0.0.1:7860 YOUR_APPROVED_SSH_ALIAS
```

浏览器打开`http://127.0.0.1:7860`。无需转发模型端口8765；前端在服务器本机访问后端。密码只在本地SSH隐藏提示输入，不写入配置、代码、聊天或日志。

交互运行期间模型常驻以避免逐请求加载；演示/验收任务结束后默认停止本项目前后端并核验GPU占用归零，除非明确需要继续在线。停止前核实启动记录、脚本路径和进程所有者，保留权重与结果，不批量终止其他Python任务。2026-12-03 09:11本轮服务已停止；历史验收日志中的ready/常驻只描述当时状态。

## 结果与异常

界面展示原始风险方向、冻结代理映射、预算阶段、停止原因、实际候选/生成/NLI调用、推理核心耗时与UI请求墙钟时间、峰值显存、模型revision及配置。推理核心计时不包含HTTP传输、排队或模型加载，不能直接冒充用户体验延迟。候选权重只是算法语义分布。

JSON由浏览器客户端下载，不含图像、服务器路径或原始后台trace。严格模式JSON也隐藏答案文本。显式关闭Gradio默认浏览器运行历史（run_history=False）及分析统计，不自动保存或连接远程运行存储。获许可研究图像只用于本次分析及批准目录内的有期限交互缓存，不进入实验记录或Git。Gradio在每60秒清理周期删除超过10分钟的文件，会话RAM缓存最多10分钟；过期请重新上传。不能立即删除Gradio持有的文件，否则第二次分析在进入应用前就会预处理失败。关闭服务并不意味着操作系统缓存可证明物理擦除。

空输入、错误格式/尺寸及非冻结配置返回输入错误；GPU不足或模型失败明确报错，不回退模拟模型。后端整请求锁保护生成hook/CUDA，前端并发1、队列最多8；HTTP409表示未开始推理的入队等待，不是模型失败重跑。服务异常后检查私有诊断日志及`http://127.0.0.1:8765/health`，不要通过关闭TLS或换未知镜像解决。

“已验证实验与消融”页分别保留M3.1历史和M4独立确认性图表。优先读取本机已完成且SHA校验一致的聚合指标；全新clone没有私有运行记录时读取仓库公开汇总，明确标为“未在本机重跑”。未完成/校验失败不展示模拟成绩。SE共享F21C生成成本，Direct没有主要风险排序指标；任何次要Token置信信号另列。

本轮已完成117个保守官方test图像组、seed42五策略共585次在线运行和117次GREEN，详见[M4结果](M4_CONFIRMATORY_RESULTS.md)。这不是451问全集成绩；所有接受阈值仍None。动态少生成候选不能自动解释为同等比例提速或医学可靠性提升。
