# M4界面查看与录屏演示

本指南展示真实研究系统。模型候选未经医学验证，原始风险不是正确概率；当前全部接受阈值None，严格模式正常拒答。演示仅用已获许可、去标识的公开开发样例。

下图是真实浏览器截取的空白界面，不含医学图像或模型回答：

![MedTrust真实界面](assets/m4_ui_overview.png)

## 先看界面，不占GPU

只启动Gradio前端即可看上传区、三种模式、说明及已有真实实验图表；不启动模型后端、不点击分析时，不加载GPU模型。前端独立环境已经安装，不重复安装或下载权重。

在本地PowerShell开终端A，连接服务器并建立转发：

```powershell
ssh -L 7860:127.0.0.1:7860 YOUR_APPROVED_SSH_ALIAS
```

登录后在服务器中执行（将路径替换为批准的项目目录）：

```bash
cd /ABSOLUTE/APPROVED/MedTrust
set -a
. configs/deployment.local.env
set +a
export MEDTRUST_CODE_ROOT="$PWD"
export TMPDIR="$MEDTRUST_ROOT/.tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export XDG_CACHE_HOME="$MEDTRUST_ROOT/.cache/xdg"
export XDG_CONFIG_HOME="$MEDTRUST_ROOT/.config"
export CUDA_VISIBLE_DEVICES=""
"$MEDTRUST_ENV_ROOT/medtrust-m4-ui-py311/bin/python" \
  "$MEDTRUST_CODE_ROOT/research/m4/frontend.py" --root "$MEDTRUST_ROOT"
```

如果使用已验收的不可变部署快照，将MEDTRUST_CODE_ROOT设为该快照目录；不要覆盖旧源码快照。若前端已由维护者开启，只需本地执行`ssh -N -L 7860:127.0.0.1:7860 YOUR_APPROVED_SSH_ALIAS`，不用再启动一次。

浏览器打开 **http://127.0.0.1:7860**。SSH终端需保持打开。此时可看页面和“已验证实验与消融”页；未启动后端时点击分析会明确报服务不可用，不会返回模拟回答。只需查看页面时，到这里即可。

## 要录真实问答，再启动模型

在本地另开终端B，SSH登录同一服务器。进入批准的项目目录，加载同一deployment.local.env，并设置与终端A相同的MEDTRUST_CODE_ROOT和临时/缓存目录。先检查资源：

```bash
nvidia-smi --query-gpu=index,uuid,name,memory.free,utilization.gpu --format=csv
```

选两张可用RTX4070TiSUPER，使用完整UUID：第一张MedGemma至少需10GiB空闲，第二张NLI至少5GiB；不停止其他任务。资源不足时系统会报错，不自动量化或换模型。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="GPU-完整UUID一,GPU-完整UUID二"
"$MEDTRUST_ENV_ROOT/medtrust-m1-py311/bin/python" \
  "$MEDTRUST_CODE_ROOT/research/m4/product_backend.py" --root "$MEDTRUST_ROOT"
```

后端初始未加载模型；首次有效分析才做设备/固定权重检查并加载。首次请求会比已预热请求慢。录屏前可用同一个公开开发样例预热一次；录制时说明已预热，不把模型加载或剪掉的等待算成推理速度。

## 6—8分钟演示顺序

| 时间 | 页面操作 | 讲解要点 |
|---|---|---|
| 0:00—0:40 | 展示首页与研究用途提示 | 固定MedGemma-4B-IT BF16、SE/VASE/RadFlag和NLI缓存；不是临床诊断系统 |
| 0:40—1:40 | 上传开发图、输入其英文问题；选“快速固定预算F11C”及“研究分析”，确认许可后分析 | 真实生成；1主回答+5原图+5扰动=11。回答明确标为未经可靠性验证 |
| 1:40—2:40 | 展开候选/语义簇、风险和配置 | 指出SE、VASE、RadFlag的方向；权重不是医学正确概率。展示实际生成/NLI调用、耗时、显存、版本 |
| 2:40—3:40 | 同图同问题切为完整F21C并重新分析 | 21候选、辅助batch5；单例耗时不代表整个数据集均值 |
| 3:40—4:40 | 同图切为自适应D2NC并重新分析 | 实际可能停在11或继续到21，不保证每次早停。同一次分析内复用前序候选/NLI；切换模式是新分析 |
| 4:40—5:20 | 切“严格拒答”，重新分析 | 旧候选清除；None阈值导致正常拒答。停止计算不等于接受答案；不能为了演示放宽阈值 |
| 5:20—6:30 | 打开“已验证实验与消融”，滚到“独立确认性结果” | 区分历史30张验证图和新117组官方test协议。显示真实图表及汇总，不临时重跑整套实验 |
| 6:30—7:00 | 展开配置，下载单次JSON | 研究/严格导出不同；严格JSON不含候选回答文本。导出不含图像，不自动保存到服务器 |
| 7:00—7:30 | 讲限制并结束 | 单seed、GREEN代理、人工核对0/12、患者独立性未知；结束后停止服务释放GPU |

演示问题使用样例元数据中的原始半角英文，不附参考答案。已验收的开发例曾使用`what type of image modality is used?`；界面以本次实际输出为准，不预填答案、分数或早停结果。不要用官方test表现挑演示阈值。

可引用的独立实验数字：117个保守图像组、585次真实在线请求、0失败、117次GREEN；F11C/F21C/D2NC平均HTTP墙钟9.16/17.43/15.70秒。D2NC比F21C少约10%耗时，但校准AUROC较低；F11C更快，不能宣传动态方案全面更优。所有实际接受覆盖仍为0。完整定义见[M4结果](M4_CONFIRMATORY_RESULTS.md)。

录制浏览器窗口即可，避免将密码、内网地址、个人路径或私人临床资料录入画面。可剪去等待，但应标注剪辑；不得将视频剪辑时长或离线重放时长当作实测加速。

## 录完释放资源

1. 在运行后端的终端B按Ctrl+C，结束模型进程。
2. 在运行前端的终端A按Ctrl+C，结束Gradio；退出SSH关闭转发。
3. 用`nvidia-smi`确认本次后端PID已消失、显存已释放。不要用泛化`pkill python`停止其他任务。

若服务由维护者在后台启动，应按其启动记录核实PID、脚本路径和所有者后停止；关闭浏览器不会停止服务器模型。权重、环境与已完成实验结果保留，下一次按需启动。
