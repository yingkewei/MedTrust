# 环境检查与部署方案

日期：2026-11-29。**CPU 工程环境已实测；GPU 安装配方为候选，未部署、未通过模型 smoke。** 本文件不得被引用为“MedGemma 已运行”。

## 存储与权限边界

用户指定服务器只允许在 `/media/userdisk4/kwying/` 下放置项目。项目统一使用 `/media/userdisk4/kwying/MedTrust/`，环境、缓存、数据、日志、临时文件也放在该目录。已有 `/media/userdisk4/kwying/miniconda3/` 只作为 conda 启动入口，不修改 base，不写其他用户目录，不安装驱动或全局包。服务器 IP、认证资料和原始环境日志不写入公开文档。

## 本地检查（已执行）

- Windows，无 GPU（用户确认；未找到 nvidia-smi）。默认 Python3.12.4 的 torch2.11.0 导入报 OSError / WinError1114，涉及 c10.dll；缺少 Transformers/accelerate/datasets。没有尝试修复或替换全局包。
- 使用现有 Python3.10.9 创建项目 `.venv`。实际安装 setuptools65.5.0、wheel0.45.1、MedTrust0.1.0；运行时无第三方依赖，unittest 为标准库。
- 18 个 CPU 测试通过，`pip check` 通过；包及模型协议导入不加载 torch。CLI 能报告 torch missing、GPU gate 退出码2。
- 本地数据盘检查时空闲约106.8 GiB，未下载模型或医学数据。

复现当前 CPU 工程检查（PowerShell，项目根目录）：

```powershell
& 'D:/Program Files/Python310/python.exe' -m venv .venv
& '.venv/Scripts/python.exe' -m pip install wheel==0.45.1
& '.venv/Scripts/python.exe' -m pip install --no-build-isolation --no-deps -e .
& '.venv/Scripts/python.exe' -m unittest discover -s tests -v
& '.venv/Scripts/python.exe' -m pip check
& '.venv/Scripts/python.exe' scripts/check_environment.py --output outputs/environment/local-cpu.json
```

原安装位置为这台开发机的现有 Python 路径，其他机器换成自己的 Python3.10/3.11 可执行文件。开发工具安装不是模型依赖安装。沙盒临时目录的花括号曾使 setuptools editable build 失败，已在经授权的普通临时目录下成功安装；不将该错误误归因为项目契约错误。

## 服务器只读检查（已执行）

通过用户手动在可见终端输入 SSH 密码完成。脚本不读取密码/HF token，不安装或下载；报告保留在被忽略的 `outputs/environment/`。

| 检查项 | 实际观察 | 判断 |
|---|---|---|
| GPU | 4 张 RTX4070 Ti SUPER，每卡16376 MiB；4 张 GTX1080 Ti，每卡11264 MiB | 优先选空闲4070；1080Ti 不作为 BF16 主路线 |
| 空闲显存 | 3 张4070当时约16070 MiB可用；另1张约2619 MiB | 动态快照，运行前必须重新检查，不抢占已有任务 |
| Driver / 内核 | 550.54.15；Linux5.15.0-139-generic x86_64 | CUDA12.4 wheel 是候选，尚未通过 torch 实际导入/设备运算验证 |
| 内存 | 约503 GiB，总可用约478 GiB | 不构成当前明显瓶颈 |
| 系统盘 | 约28 GiB可用，使用率94% | 不放环境和模型缓存 |
| 允许的数据盘 | userdisk4 当时约245 GiB可用；用户目录可写 | 足够进行初步部署规划，不代表配额/长期容量已保证 |
| 默认 Python | /usr/bin/python3 为3.8.10，无torch/Transformers | 不满足本工程 Python>=3.10；需独立环境 |
| 数据盘 conda | miniconda3/bin/python 为3.14.9，无torch/Transformers | 不直接用 base；扫描未找到该安装根目录下的其他环境，不代表服务器全盘不存在其他环境 |
| 网络 | GitHub/PyPI/PyTorch HEAD=200；HF请求无HTTP响应（curl=000） | HF失败原因尚不明，可能为超时/路由/代理；未判定为权限错误，不能据此确认模型可访问 |

结论：服务器有可尝试的 GPU/磁盘资源，适合继续配置验证；**尚不满足真实模型上线/复现验收**。16 GB 是否支持 VASE batch10 尤其不确定，先做单图/batch1，再测分卡和分块采样。

再次手动只读检查（不把密码作为参数）：

```powershell
powershell -NoExit -File scripts/connect_server.ps1 -ServerAddress <server-ip> -UserName <account> -Port 22
```

本地诊断工具 `python scripts/check_environment.py --require-gpu` 在 GPU 未就绪时退出2；`--skip-torch` 不会产生 ready 结论，`--network` 仅做未认证 HEAD，不证明受限权重访问。不能在 Python3.8 下运行本工程，先建立3.11环境。

## 主环境候选方案（未执行）

下面命令用于下一阶段服务器部署，**不代表本轮安装日志**。所有依赖版本均待真实安装、`pip check` 与 smoke 验证后冻结。采用 Python3.11、PyTorch2.6.0/torchvision0.21.0 的 CUDA12.4 官方 wheel；与 [PyTorch 官方配方](https://pytorch.org/get-started/previous-versions/) 对齐。Transformers4.53.3 已有 [Gemma3 接口文档](https://huggingface.co/docs/transformers/v4.53.3/en/model_doc/gemma3)，用于固定旧 MedGemma4B 路线。不是声称最新版本或所有组合已兼容。

```bash
export MEDTRUST_ROOT=/media/userdisk4/kwying/MedTrust
mkdir -p "$MEDTRUST_ROOT"/{.cache/huggingface,.cache/pip,.cache/conda-pkgs,.cache/xdg,.tmp,outputs}
export HF_HOME="$MEDTRUST_ROOT/.cache/huggingface"
export PIP_CACHE_DIR="$MEDTRUST_ROOT/.cache/pip"
export CONDA_PKGS_DIRS="$MEDTRUST_ROOT/.cache/conda-pkgs"
export XDG_CACHE_HOME="$MEDTRUST_ROOT/.cache/xdg"
export TMPDIR="$MEDTRUST_ROOT/.tmp"
/media/userdisk4/kwying/miniconda3/bin/conda create --prefix "$MEDTRUST_ROOT/env_main" python=3.11 pip -y
MEDTRUST_PY="$MEDTRUST_ROOT/env_main/bin/python"
"$MEDTRUST_PY" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
"$MEDTRUST_PY" -m pip install transformers==4.53.3 accelerate==1.8.1 numpy==1.26.4 Pillow==11.2.1 datasets==3.6.0 sentencepiece==0.2.0 protobuf==5.29.5 pandas==2.2.3 scipy==1.15.3 scikit-learn==1.6.1 tqdm==4.67.1 wheel==0.45.1
cd "$MEDTRUST_ROOT"
"$MEDTRUST_PY" -m pip install --no-build-isolation --no-deps -e .
"$MEDTRUST_PY" -m pip check
"$MEDTRUST_PY" scripts/check_environment.py --require-gpu --output outputs/environment/server-main.json
"$MEDTRUST_PY" -m unittest discover -s tests -v
```

conda 初始化、channel 条款和索引可达性尚未验证；若受限，记录实际错误再换合法包源，不修改系统配置或使用不明权重镜像。PyTorch编译运行时与系统 nvcc 不必相同；先运行真正 CUDA 运算再判断。仅能从候选方案得出下一步安装内容，不能保证此旧版本组合的当前安全补丁或长期维护状态；部署前检查发行修补，变更版本另记。

VASE 还有 evaluate/openai/tenacity 的间接导入：M2 先移除未用到的顶层 API 初始化再进行上游 import smoke，不为本地 DeBERTa 推理配置付费 API。上游补丁、最终解析依赖、完整 `pip freeze` 需在实际环境形成，当前不伪造 lockfile。

## 模型部署顺序（尚未执行）

1. 解决服务器 HF HTTPS 连通性。先检查公开页面/模型 API、小配置下载；不要凭200页面认定权重可下载。获准使用的代理配置在终端输入，不写公开仓库。
2. 用户在自己的 HF 账号接受 [MedGemma 模型条款](https://huggingface.co/google/medgemma-4b-it)。随后在终端认证；不将 token 写入源码/命令参数/聊天。先锁定 `google/medgemma-4b-it` 的模型与processor revision；下载大权重另经用户确认。
3. M1 使用一张空闲4070，BF16、batch1、短输出跑一个有许可的开发样本。实际日志记录 model/revision、dtype、seed、真实回答、耗时、峰值显存；不公开原图/原始问答。未通过则保留错误，不静默切换模拟模型。
4. M2 使用另一张空闲4070运行DeBERTa，或分时运行；先核查NLI权重许可/revision，再获取权重。通过 `CUDA_VISIBLE_DEVICES` 限制可见卡，逻辑cuda0/1映射要记入本地日志。原始批量10的显存另测，顺序采样是工程变体，须对照等效性。
5. GREEN 分时在独立环境运行，不与MedGemma争用显存，不进入在线服务。M2运行前锁定GREEN模型revision/许可、校验标签定义。

没有将默认 MedGemma1.5、4bit量化、CPU fallback 或字符串熵当作既定基线。若改变模型/精度/采样实现，列成明确变体。

## GREEN 独立环境候选（未执行）

固定 [GREEN setup.py](https://github.com/Stanford-AIMI/GREEN/blob/29567040fba813e1d62503954ec234e056807d05/setup.py) 要求 Transformers4.40.0，与主环境不相容。候选 Python3.11、torch2.5.1/torchvision0.20.1 CUDA12.4、NumPy1.26.4、Transformers4.40.0。只安装包运行依赖，不照搬 requirements.txt 的训练依赖flash_attn/deepspeed/peft。

```bash
# 先沿用主环境方案中所有 MEDTRUST_ROOT 与 cache/TMPDIR 设置。
/media/userdisk4/kwying/miniconda3/bin/conda create --prefix "$MEDTRUST_ROOT/env_green" python=3.11 pip -y
MEDTRUST_GREEN_PY="$MEDTRUST_ROOT/env_green/bin/python"
"$MEDTRUST_GREEN_PY" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
"$MEDTRUST_GREEN_PY" -m pip install numpy==1.26.4 transformers==4.40.0
"$MEDTRUST_GREEN_PY" -m pip install -e "$MEDTRUST_ROOT/external/GREEN"
"$MEDTRUST_GREEN_PY" -m pip check
```

第三条命令可能因GREEN未设置上界的依赖产生解析冲突；实际解析失败时冻结兼容版本或记录最小补丁，未通过前不能称为可用环境。`external/GREEN` 必须固定至 UPSTREAM_LOCK 的版本。实际运行时只暴露一张空闲GPU，避免其构造器未经配置初始化多卡进程组。

## 后续验收门槛

主环境导入和CUDA运算通过 → 权重授权/revision/下载完成 → M1真实单图 → M2 SE/VASE固定输入对照和小批次 → 验证集校准后的M3 → M4 UI。每一步更新 IMPLEMENTATION_STATUS，不将候选安装命令记为 passed。
