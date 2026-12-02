# V2运行器与校准版本绑定

2026-12-02。M2/M3 V1源码和冻结配置不改。真实pilot/多seed采集使用不可变source-r01；后续正式运行器改进冻结为source-r02，两个快照分别保留，不能混称相同源码版本。

## 身份分层

1. **采样身份**：base seed、sample ID、原图/扰动组、chunk起点/大小；不含方法名、阶段和调用次数，所以固定/动态共享相同生成请求与扰动。不同batch profile不承诺相同Token。
2. **策略指纹**：运行时源码依赖、旧src指纹、数据/协议SHA、模型/精度、完整生成/分块配置、active seed、方法与探针/无探针/强制规则。指纹schema3只覆盖真正的运行时依赖及包初始化；增加离线分析、审阅或作图工具不会让策略无故失效。旧V1的全src指纹算法原样保留。
3. **执行指纹**：在策略之外绑定具体manifest SHA、split、图像选择、角色和校准artifact SHA。策略可从验证集校准后用于相同冻结策略，执行记录仍区分开发/验证、分片与图像范围；不能因分片不同把同策略校准误判为不同算法，也不能丢掉实际采集身份。
4. **校准schema3**：绑定策略指纹、验证manifest SHA、校准行SHA及标签文件SHA，按单seed和实际停止层保存PAV映射/原始接受阈值。重复seed行不扩增独立样本数；无该停止层数据时保留null，不凭空补映射。无可接受阈值仍保存None，不改0.2目标。

运行器拒绝模型/精度/关键采样配置漂移、错误split、非预声明seed、错误数据/校准指纹及不匹配停止层。校准文件只包含离线得到的映射/计数；线上不读取参考答案或GREEN。没有有效校准时unverified；有映射但没有接受阈值时不能自动接受。

## 设备、存储和失败

source-r02要求两个不同的完整GPU UUID，避免数字CUDA编号与物理卡号不一致。加载前核对型号、显存和实际BF16矩阵结果，沿用本地已核验权重，Torch/Transformers版本不变。记录实际依赖、GPU、加载/暖机、每chunk实际seed、Token/有效LogProb、图像SHA、NLI调用/峰值及失败。

R01沿用既有HF/XDG/tmp配置；R02进一步显式绑定CUDA、Torch、Triton、Inductor、Datasets、Joblib、Numba和临时目录到批准项目目录，均为进程级设置，不改系统/base。不能把R02的额外路径绑定追溯称为R01已经验证。

每次运行使用新输出目录，失败与部分结果保存，禁止自动覆盖、静默降精度或回退模拟模型。强制11/21仅作为工程路径，不用来宣称算法性能。实验监督进程只负责脱离SSH的采集/评价调度，不是医学Agent功能。

## R01到R02如何保留证据

R01源码ZIP SHA：`e9b2f3ec30c6b78b7e5b890ddaee7884f98fff0369d4086ed93fbe6f35774ef3`。

R02源码ZIP SHA：`3a60ea18a3740a547a87a6d9a7bc26087a51d6ce3c22761d9c0fdce0887df3c0`。

已对照两个快照：engine.py和sampler.py字节一致，v2.py采样/评分/路由函数AST一致，仅指纹逻辑变化。原src始终为`2cd0f7e52a3c08641fff4f61d0e77f50ba9bd08002bf4d74b695340c5915f311`。最终真实R02在线120例次与R01采集及同次固定参照对照2650条候选（含自检），Token/种子/扰动/语义ID一致、有效LogProb及同预算风险最大差0。null特殊Token位置单独匹配，不造有限值。实际2条校准加载smoke均refuse，None阈值未自动接受，见[M3.1结果](M3_1_RESULTS.md)。

因此R01候选可作为明确标识来源的研究输入，R02校准必须按R02策略重新绑定；不能直接把旧schema2校准文件加载为schema3。固定评分数值等效性、源码版本身份与医学有效性是三件事：前两者可工程检验，第三者仍需独立评价及医学审阅证据。

## 实际CLI与重跑边界

下面使用已部署、已批准的本地权重/环境/数据，不触发下载。变量从私有部署文件提供；GPU UUID由当次资源检查确定，示例不公开内部标识。`MEDTRUST_R02_SOURCE`指向SHA匹配的不可变R02快照，`MEDTRUST_NEW_OUTPUT`必须是批准目录内的全新输出目录，`MEDTRUST_RULE_FILE`使用本轮已保存的开发选中规则。

```bash
source configs/deployment.local.env
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$MEDTRUST_MED_GPU_UUID,$MEDTRUST_NLI_GPU_UUID" \
  "$MEDTRUST_ENV_ROOT/medtrust-m1-py311/bin/python" \
  "$MEDTRUST_R02_SOURCE/research/m3_1/run_gpu.py" \
  --project-root "$MEDTRUST_ROOT" \
  --manifest "$MEDTRUST_ROOT/data/m3_frozen_20261201/validation/manifest.json" \
  --freeze "$MEDTRUST_ROOT/data/m3_frozen_20261201/freeze.json" \
  --expected-freeze-sha 5d4e352956826bf1fb8c33b1e951d9e8efd3e620b4acc542a0d7ba07ebc5d0fc \
  --split validation --role development_validation_research --seed 42 \
  --method F11C --method F21C --method D2C --method D2NC \
  --rule-file "$MEDTRUST_RULE_FILE" --output-dir "$MEDTRUST_NEW_OUTPUT"
```

`--seed`、`--method`可重复；分片为`--shards N --shard I`，每分片使用新输出。校准加载需一次只跑相应方法/seed并传`--calibration`；不传时unverified。已有输出目录拒绝覆盖；失败保存并非自动重试。命令只是复现入口，不表示交付后继续占用GPU，确认性official test仍被CLI拒绝。

原始固定基线的batch1/batch5/其他profile与本轮采样身份分别记录；不能把任意历史候选塞入新规则后宣称匹配在线结果。
