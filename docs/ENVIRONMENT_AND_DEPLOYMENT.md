# 环境与真实模型部署

2026-11-30 GPU运行更新：M2批量采样对照、20例固定基线及GREEN已完成，原始证据已校验取回，详见M2_GPU_RESULTS.md。下文M2“未运行”描述对应此前离线部署阶段。

更新：2026-11-30。M1已取得真实模型结果；CPU测试、真实GPU算子测试和真实模型推理分别记录，性能与异常见实施状态和原始本地日志。

## 私有部署配置

公开文档使用环境变量，不包含服务器IP、登录名或个人安装路径。复制 configs/deployment.env.example 为gitignored configs/deployment.local.env，填入用户批准的真实路径：

- MEDTRUST_ALLOWED_ROOT：允许写入的服务器存储根目录。
- MEDTRUST_ROOT：项目目录；数据、模型、缓存、日志及临时文件均在其内。
- MEDTRUST_ENV_ROOT：用户指定的虚拟环境根目录；本轮环境命名 medtrust-m1-py311，不再使用旧的项目内env_main路径。
- MEDTRUST_CONDA：现有Conda启动器，只用于创建独立prefix，不修改base。

所有路径必须位于允许根目录内。scripts/m1_setup.sh写入前检查真实路径，将pip/Conda/HF/XDG缓存及TMPDIR限制到项目内；先验证Conda支持register_envs=false，避免写入用户主目录的环境注册文件。不改系统包、驱动、全局代理或系统DNS。配置只保存路径，不能放密码/token。

SSH密码和HF token由用户在隐藏输入终端提供，认证缓存只在本地项目gitignored缓存内，不上传到服务器或GitHub。

## M0已验证条件

本地独立Python3.10工程测试通过；全局torch的DLL问题未修改。服务器有多张16GB RTX4070 Ti SUPER可尝试部署，实际运行前重查占用。默认Python版本不能直接用于该项目，需独立3.11环境。

通用CPU检查命令：

```bash
python -m venv .venv
# Activate .venv using the command appropriate to your OS.
python -m pip install wheel==0.45.1
python -m pip install --no-build-isolation --no-deps -e .
python -m unittest discover -s tests -v
python scripts/check_environment.py --output outputs/environment/check.json
```

## HF网络与可靠获取路线

服务器实际发生了HTTPS证书验证失败：Python报叶证书密钥过弱，curl返回60、无HTTP响应；DNS返回单一地址。可以确认失败发生在TLS阶段，不能归因于模型未授权的403。异常证书/解析由哪个网络环节产生尚未确定，原始地址与机器信息只保留在本地报告。

不使用curl -k、不关闭证书校验、不修改系统CA/DNS、不向失败连接发送凭证。本机现有HTTPS配置已通过TLS验证访问HF官方模型API并取得revision及校验值，采用以下路线：

1. 用户接受[MedGemma模型条款](https://huggingface.co/google/medgemma-4b-it)，确认大权重下载；本轮已收到两项确认。
2. 用户在本机隐藏终端输入同账号Read token。首次客户端继承本机HF_ENDPOINT镜像覆盖，认证失败；已显式固定官方endpoint后，真实账号认证和受限文件读取通过。已告知用户旧token可能发送至镜像，要求撤销旧token，不将失败简单归因于用户输入。
3. 使用官方huggingface_hub，按固定revision只下载safetensors、配置与tokenizer，保持TLS验证，不用不明镜像。
4. LFS文件对照HF官方SHA256，普通文件核对Git blob哈希；生成逐文件SHA256清单，经SSH传到服务器批准目录后再次核对。推理使用local_files_only=True，不需要将token传到服务器。

首轮本机下载因连接中断而失败。最终成功路线为：本机通过验证TLS的HF官方HTTPS请求取得短期CDN链接，经SSH送至服务器，在官方文件分发域名下载；两片权重和两个tokenizer LFS文件均已完成并核对官方SHA256，普通配置文件核对官方Git blob哈希。模型加载前再次验证整个快照的逐文件SHA256。临时链接也是访问凭证，只保存在私有忽略文件，不在日志或公开文档中输出；长期token未传到服务器。该路线绕过了服务器访问主站的故障，未修复其DNS/TLS原始原因。

[HF官方固定版本下载说明](https://huggingface.co/docs/huggingface_hub/en/guides/download)。

| 元数据 | 已取得的值 |
|---|---|
| 模型 | google/medgemma-4b-it，保留原计划模型，不替换1.5 |
| revision | 290cda5eeccbee130f987c4ad74a59ae6f196408 |
| shard1 | 4,961,251,752 bytes；SHA256 acd1c5fbeda43edbd93f164edc23844da1cb6136d0af5120c7ece561be8fbd01 |
| shard2 | 3,639,026,128 bytes；SHA256 1bed82e64597da81b1e663c59c4dae77df93edf8af95221054b541225d4f0313 |
| 权重合计 | 8,600,277,880 bytes，另有tokenizer与配置 |

本轮已完成受限文件下载、完整校验与真实加载；后续重新下载仍需有效授权，不能仅依据元数据请求成功判断访问权限。

## 独立Python3.11主环境

加载用户填写的私有路径后运行：

```bash
set -a
. configs/deployment.local.env
set +a
bash scripts/m1_setup.sh
```

脚本使用conda-forge创建3.11 prefix，禁止自动更新base。实测组合为Python3.11.18、PyTorch2.6.0+cu124、torchvision0.21.0、Transformers4.53.3、HF Hub0.34.4、accelerate1.8.1、Pillow11.2.1、NumPy1.26.4、sentencepiece0.2.0、protobuf5.29.5。依据[PyTorch官方版本配方](https://pytorch.org/get-started/previous-versions/)与[Gemma3接口文档](https://huggingface.co/docs/transformers/v4.53.3/en/model_doc/gemma3)选定，实际pip check与CUDA12.4导入检查均通过。安装/错误日志、pip解析报告与freeze保留在gitignored outputs/environment/。

初次从PyTorch索引/PyPI下载较慢，中断仅限本项目安装进程。恢复时通过pip官方PyPI解析报告取得45个Linux CPython3.11 wheel的URL和SHA256，使用服务器已有aria2续传；最终以[清华TUNA PyPI镜像](https://mirrors.tuna.tsinghua.edu.cn/help/pypi/)作传输来源，保持HTTPS证书验证，逐文件核对原始PyPI SHA256，再离线安装。该包镜像没有参与HF认证或模型权重下载。

最终45个wheel的版本与哈希记录在 requirements/m1-linux-py311.lock。新环境的脚本使用此清单和pip --require-hashes，默认官方PyPI；网络需要时，可显式设置 MEDTRUST_PYPI_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple。清单仅适用于Linux x86_64/Python3.11/CUDA12.4，不是Windows或CPU环境，也不锁定Conda本身。Conda提供Python、pip和setuptools；安装目标始终为独立prefix。本轮恢复安装的完整原始过程保存在私有日志，通用脚本是整理后的复现入口，未在另一全新prefix重复完整下载。

## GPU与模型的独立验收

选择一张当前空闲的RTX4070 Ti SUPER，GPU UUID只放本地日志/配置。以下命令要求环境、代码、有许可样本和已校验权重已经实际到位：

```bash
MEDTRUST_PY="$MEDTRUST_ENV_ROOT/medtrust-m1-py311/bin/python"
export HF_HOME="$MEDTRUST_ROOT/.cache/huggingface"
export TMPDIR="$MEDTRUST_ROOT/.tmp"
export CUDA_VISIBLE_DEVICES="$MEDTRUST_GPU_UUID"
cd "$MEDTRUST_ROOT"
"$MEDTRUST_PY" scripts/gpu_smoke.py --output outputs/environment/gpu-smoke.json
"$MEDTRUST_PY" scripts/smoke_medgemma.py \
  --model-dir "$MEDTRUST_MODEL_DIR" \
  --revision 290cda5eeccbee130f987c4ad74a59ae6f196408 \
  --image data/smoke/chest_xray.jpeg --source data/smoke/chest_xray.source.json \
  --question 'What imaging modality and body region are shown?' \
  --output outputs/m1/medgemma-smoke.json
```

GPU脚本实际执行CUDA张量算术、BF16矩阵乘法及同一BF16舍入输入的FP32参考比较；本轮通过，相对L2误差0.00167265。它不加载模型。模型脚本使用BF16、batch1、SDPA、短输出；默认greedy用于最小运行检查，不声称等效于VASE完整采样。记录首调用与重复调用、真实回答、prompt、token IDs、计时、峰值显存和异常，失败无模拟/CPU/量化回退。原始答案只保存在本地JSON。

初轮慢版GemmaTokenizer在skip_special_tokens=True时仍保留终止标记；同一快照下实际比较慢版和GemmaTokenizerFast后，明确选择use_fast=True。保留初轮原始结果，最终结果同时保存完整解码文本和token IDs，便于审核输出处理；不改模型权重或tokenizer文件。

样本取自官方notebook的CC0胸片，原始[Wikimedia许可页](https://commons.wikimedia.org/wiki/File:Chest_Xray_PA_3-8-2010.png)标注Stillwaterising与CC0。Google托管JPEG的SHA256为 fe91f79efbb8e962895751757bc4c3bee10dcc42f94fb4c2a43ff795a6a453d0。此为开发smoke，不是基准测试，不据此报告准确率或泛化性能。

## M2离线环境准备（GPU基线未运行）

M2用户已确认NLI/GREEN下载及GREEN/Llama2条款、旧HF token撤销换新。NLI/GREEN及VQA-RAD通过同一官方CDN路线完成，8个LFS文件逐个核对官方SHA256。模型forward、真实多候选显存及20例完整基线尚未运行，用户暂不安排GPU。

主环境只增加数据/评估包，保留PyTorch2.6.0+cu124和Transformers4.53.3。GREEN使用`$MEDTRUST_ENV_ROOT/medtrust-m2-green-py311`，实际Python3.11.18、PyTorch2.5.1+cu124、Transformers4.40.0、green_score0.0.13，pip check通过。创建过程使用项目内Conda缓存、register_envs=false与已缓存conda-forge Python，不修改base和系统环境。

依赖获取先用官方PyPI生成pip解析报告，以服务器已有aria2和TUNA传输wheel，逐一核对原始官方PyPI SHA256，再离线安装。实际新增主环境10个wheel、GREEN环境77个wheel的哈希已整理成对应`requirements/m2-*-linux-py311.lock`。报告/freeze保留私有outputs/m2，不把其中机器路径作为公开环境配置。

已有已校验wheel缓存和独立Python3.11 prefix时，可用下列整理命令安装相同包；固定GREEN源码必须先按UPSTREAM_LOCK取得。服务器使用固定git archive快照，不将无.git目录误称为服务器clone。此段为已执行恢复过程的通用化说明，未在另一全新prefix重复部署。

```bash
MEDTRUST_PY="$MEDTRUST_ENV_ROOT/medtrust-m1-py311/bin/python"
MEDTRUST_GREEN_PY="$MEDTRUST_ENV_ROOT/medtrust-m2-green-py311/bin/python"
"$MEDTRUST_PY" -m pip install --no-index --find-links "$MEDTRUST_ROOT/.cache/wheels" \
  --require-hashes -r requirements/m2-main-linux-py311.lock
"$MEDTRUST_GREEN_PY" -m pip install --no-index --find-links "$MEDTRUST_ROOT/.cache/wheels" \
  --require-hashes -r requirements/m2-green-linux-py311.lock
"$MEDTRUST_GREEN_PY" -m pip install --no-index --no-build-isolation --no-deps -e external/GREEN
"$MEDTRUST_GREEN_PY" -m pip check
```

CPU检查中CUDA可见数固定0。已验证上游数学/采样接口夹具、NLI tokenizer、MedGemma VASE输入处理、GREEN CheXagentTokenizer和原解析器行为；OpenAI模块未导入。GREEN无结构文本可被官方解析器记作0，单独保留格式警告，不能据此解释为医学正确性。实际图像泄漏审计与后续GPU命令见M2_EXPERIMENT_PROTOCOL。

## 公开信息检查与范围

当前文档中的服务器用户名、内部挂载路径和个人Windows Python路径改用环境变量；真实值保留在gitignored配置。没有重写Git历史，旧提交中的路径不会因此消失。原始机器报告、认证缓存、权重、图像和原始回答继续排除在Git之外。

以上段落保留M2准备期的环境记录。M3沿用这些独立环境与固定模型，不增加依赖，实际动态预算和校准进度见IMPLEMENTATION_STATUS.md；Gradio、RAG、Agent及局部视觉扩展仍未实施。

## M3运行时缓存与设备

用户部署配置中的MEDTRUST_ROOT、MEDTRUST_ENV_ROOT必须位于MEDTRUST_ALLOWED_ROOT。运行模型前采用下列进程级环境，所有目录均为已批准项目中的路径；不需要激活或修改Conda base：

```bash
export HF_HOME="$MEDTRUST_ROOT/.cache/huggingface"
export HF_MODULES_CACHE="$HF_HOME/modules"
export XDG_CACHE_HOME="$MEDTRUST_ROOT/.cache/xdg"
export XDG_CONFIG_HOME="$MEDTRUST_ROOT/.config"
export TORCH_HOME="$MEDTRUST_ROOT/.cache/torch"
export CUDA_CACHE_PATH="$MEDTRUST_ROOT/.cache/cuda"
export TRITON_CACHE_DIR="$MEDTRUST_ROOT/.cache/triton"
export MPLCONFIGDIR="$MEDTRUST_ROOT/.cache/matplotlib"
export TMPDIR="$MEDTRUST_ROOT/.tmp"
export HF_ENDPOINT=https://huggingface.co
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

在线主进程仅显式暴露MedGemma和NLI所用两张卡；GREEN用独立环境、只暴露一张充分空闲4070。不把模型加载峰值、allocated峰值或计算利用率0单独当作容量保证；首次M3 GREEN在常驻占用下真实OOM，记录保留。占用释放后恢复默认15360MiB预检继续，模型精度与输出长度未改变。冻结复现和实际条件见M3_FROZEN_PROTOCOL.md。
