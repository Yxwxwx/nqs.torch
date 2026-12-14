# 波函数计算精度

[English](../precision.md) · [技术文档](README.md)

`MCState`、`evaluate` 和 `precision_scope` 默认保持模型精度。符合下文条件的 FP64 NNBF 可自动使用 INT8 Tensor Core 分片乘法与 FP64 重建。传入 `precision="reference"` 可强制使用原生算术。只有显式传入 `precision="mixed"` 或自定义策略才会降低神经网络层的计算精度。使用 FP64 时请以 `torch.float64` 创建模型。

```python
from nqs_torch.vqs import MCState

state = MCState(model, sampler, precision="mixed")
print(state.precision_report())
```

完整的端到端流程（混合精度预训练、`float64` 精修以及独立参考评估）见 [examples/mixed_precision_vmc.py](../../examples/mixed_precision_vmc.py)。

## 计算精度边界与内置规则

精度策略按**计算区域**（模块或算子类型）与**计算角色**（抽样和 local energy 对应的 `"value"` 角色，以及梯度重放对应的 `"derivative"` 角色）分别决定数值精度。在 A100（SM80）和 RTX 4090 D（SM89）上，符合条件的 `float16` 仿射层求值采用 `float32` GEMM 累加并输出 `float32`，低精度求导区域则使用 `float32` 操作数重放前向。V100（SM70）始终保持模型的原生 reference 精度；在该卡上请求低精度（包括加载先前保存的混合精度 checkpoint）会遵循策略的 `on_unsupported` 行为（`"fallback"` 或 `"error"`）。

| 计算区域 | 数值精度 |
| --- | --- |
| 符合条件的仿射层 | 降精度区域默认用 `float32`；显式启用的区域可用 `float16` 做 value 计算 |
| 激活函数与网络归一化 | `float32` 或模型原精度 |
| Transformer attention 与 KV cache | 默认 mixed 策略下保持模型原精度 |
| 波函数相位（phase） | 模型原精度 |
| Slater 矩阵、行列式与 spin-adapted 组装 | 模型原精度（轨道投影在矩阵组装前提升精度） |
| Autoregressive 掩码、归一化与对数概率累加 | 整数或布尔掩码，`float64` 概率 |
| Local energy 比值、权重、能量力向量、QGT 与线性求解 | 保持原有 `float64` 或 `complex128` 契约 |
| Master parameters、optimizer 状态与 TN 收缩 | 保持原有表示 |

抽样、中心组态以及连通邻居组态始终共享同一套生效的 value 精度策略。

- **普通 PyTorch 模型。** 只要静态追踪得到无状态、受支持算子组成的实数计算图，普通 `nn.Module` 即可自动纳入混合精度。自动识别的仿射层在 value 与 derivative 两种角色下默认均使用 `float32`；在自行核验某层数值精度后，可通过显式模块规则将其 value 设为 `float16`。自动识别会检验 `training`、梯度开关、`inference_mode` 与设备 `autocast` 的组合——若这些运行模式会改变计算图结构，模型会退回原生 `forward`，需改用显式精度边界声明。
- **内置波函数 ansatz。** `NNBF` 的隐藏仿射层与轨道位移投影层（`backflow`，含读取占据态的首层）默认使用 `float32`；`SpinAdaptedNNBF` 直接输出空间轨道的 backbone 同样使用 `float32`。`Transformer` 仅对前馈扩展层使用 `float32`，attention、残差更新与输出 logits 保持 `float64`。`ProductWavefunction` 中符合条件的神经网络因子各自遵循所属模型规则，其余模型及未认证设备保持原生精度。如需在静态资格检查不通过时立即报错，可设置 `on_unsupported="error"`。
- **Transformer 专用核函数。** 在符合条件的 Volta 推理形状上，融合核函数以 `float64` 计算 LayerNorm 并直接输出下一投影层所需的 dtype（混合精度前馈扩展输出 `float32`，完整序列 reference 求值输出 `float64`）；指定 `execution="torch"` 时在相同策略下改用 PyTorch LayerNorm。对于有界的 CUDA 批次，混合精度 Transformer 的梯度重放会以 `float64` 本地归约重复的 token 与相位梯度，避免对参数表做原子累加；更大布局则沿用 PyTorch 标准查表反向传播。

## RTX 4090 D 上的误差受控 NNBF 投影（Certified Projection）

面对大阶数实数 Slater head，`PrecisionPolicy.certified_projection()` 利用 INT8 Tensor Cores 加速 NNBF 轨道位移的占据行计算，同时对每个组态施加严格的算术误差上界控制。核函数以 `int32` 累加分块乘积，在 `float64` 中重建轨道投影，并估算量化误差经由带符号行列式求和后的传播上界；凡对数模长误差界超过 `1e-9` 的组态（包括符号不确定或靠近节点的行），都会自动逐行以 `float64` 重算。隐藏层、梯度重放、master parameters 与自然梯度求解全程保持 `float64`。

```python
from nqs_torch.precision import PrecisionPolicy
from nqs_torch.vqs import MCState

state = MCState(model, sampler, chunk_size=1024, precision=PrecisionPolicy.certified_projection())
print(state.precision_report())
```

自动选择要求 backflow 输入宽度为 128 或 256，以免填充到下一档宽度造成额外开销。显式策略允许下面的完整宽度范围。支持 SM89、PyTorch 2.12 或 2.14、CUDA 12.6 和 Triton 上的实数 FP64 非自旋限制 NNBF，具体条件如下。

- Slater 矩阵阶数 $N \in [48, 64]$、行列式数为 1 或 2、backflow 输入维度在 $[128, 256]$ 之间，且 $1.5N \le \text{modes} \le 128$；
- 单次 value chunk 包含 1024–2048 个组态，且在关闭梯度的 eager 模式下执行（若显式构造 estimator，请将其 `chunk_size` 设为 `1024`）。

超出上述尺寸的批次、求导、CUDA Graph 捕获及不支持的布局都会回退到 reference 精度。资格通过时，`precision_report()` 在 value 与 derivative 角色中显示 `backflow = ["certified_projection", "reference"]`；可设 `on_unsupported="error"` 强制要求静态满足条件。该判据仅约束波函数投影的算术误差，最终的 VMC 能量与方差仍须按下文使用独立参考样本测量。

## 局部覆盖、自定义区域与独立求值

```python
import torch

from nqs_torch.local_energy import local_energy
from nqs_torch.precision import PrecisionPolicy, evaluate, precision_scope

policy = PrecisionPolicy.mixed(forward_dtype=torch.float32, derivative_dtype=torch.float32)
values = evaluate(model, x, precision=policy)
replayed_values = evaluate(model, x, precision=policy, role="derivative")

with precision_scope(model, policy), torch.no_grad():
    energies = local_energy(H, model, x)
```

将同一 `policy` 传入 `MCState(model, sampler, precision=policy)`，训练期间符合条件的网络区域即会以 `float32` 执行。若希望某个敏感层（例如 `NNBF` 的轨道投影层）保留原生精度，可附加模块级覆盖规则：

```python
policy = policy.with_module("backflow", forward_dtype="reference", derivative_dtype="reference")
```

规则按已注册的仿射模块路径匹配，`precision_report()` 会列出各角色生效的路径与精度；路径不存在或共享参数收到冲突规则时会抛出异常。显式指定的 `float32` value 与 derivative 策略也可在 CPU 上使用。

- **自定义复杂模型。** 为自定义模型类注册 `precision_regions`（或定义同名方法），返回 `{模块路径: 是否默认纳入 mixed}` 的映射。在对应区域内通过 `nqs_torch.precision.dense(layer, inputs)` 执行仿射变换，并在进入相位或行列式计算前将输出提升回敏感精度。在 `MCState` 之外，可通过 `evaluate` 或 `precision_scope` 启用策略；作用域外直接调用 `model(x)` 仍执行原生 `forward`。
- **操作数缓存与 CUDA 矩阵乘标志。** 无梯度低精度操作数副本会随 PyTorch 参数版本计数更新而自动刷新；若通过绕过版本计数的方式修改张量或变更网络结构，请调用 `state.invalidate_precision()`。CUDA 混合精度作用域会临时启用 IEEE `float32` matmul 并确保 `float16` 算子使用 `float32` 累加，退出时恢复进程级设置，因此请勿在作用域内并发修改这些标志。已编译的 reference 自回归抽样保留原编译路径，混合精度自回归抽样则采用与完整求值一致的 eager 解码。

## CUDA Graph 重放

在受支持的 PyTorch 2.12–2.14 CUDA 运行时上，符合条件的 VMC 与 TDVP 工作负载会自动捕获并重放固定形状的 CUDA Graph，在降低 Python 与核函数启动开销的同时严格保持数值与随机数语义一致：

- **短程 Metropolis 轨迹（RTX 4090 D）。** 对于符合条件的混合精度 `NNBF`、受支持的实数网络以及稳态 `float64` Metropolis 短块（通过有界多流 LRU 缓存隔离生产、观测与验证随机流），固定形状轨迹会以 CUDA Graph 重放，直接读取当前 master parameters 与 sampler 的 CUDA RNG。
- **固定大小的 local energy 邻居批次（A100 与 RTX 4090 D，PyTorch 2.14）。** 当匹配的[原生 wheel](native_development.md#安装预编译原生-wheel) 提供 `float64` 批量 LU 时，符合条件的 `NNBF` 也会以 CUDA Graph 重放 `local_energy` 中的满尺寸邻居块，仅对长度不定的尾块走 eager 路径。
- **长程 `float64` Metropolis burn-in（A100 与 RTX 4090 D，PyTorch 2.14）。** 在相同运行时与原生 `float64` LU 下，符合条件的 `float64` `NNBF` 还可按固定块大小重放长程 Metropolis 热化过程；Graph 在链初始化阶段捕获，重放时完整保留每条链的随机流与 sweep 计数。
- **FullSum `Dense` TDVP 阶段（RTX 4090 D）。** 单卡纯张量 FullSum 阶段同样支持有界 CUDA Graph 重放，详见[含时变分原理（TDVP / tVMC）](tdvp.md#已验证的执行加速与硬件支持范围)。

每种输入形状仅在首次捕获时产生一次性开销，受 `MemoryPolicy` 预算约束，并在从 checkpoint 恢复后按需重新捕获。

## 两阶段精修、数值回退与最终评估

### 低精度预训练与 `float64` 精修

如需先用低精度快速预训练、再切回 `float64` 精修，请从 `float64` master parameters 起步，并在切换前后沿用同一个 `MCState` 与 optimizer：

```python
vmc.run(pretraining_steps)
state.set_precision("reference")
vmc.run(refinement_steps)
```

调用 `set_precision("reference")` 会保留已训练参数、optimizer 状态和随机流，同时丢弃旧马尔可夫链并在下一次参数更新前按 sampler 配置重新执行 burn-in。请根据预训练后波函数的分布特性设置足够的热化步数。若在独立作业中进行精修，先以 `precision="reference"` 构造 `MCState`，再对预训练检查点调用 `load_checkpoint`。切换时机应依据预设更新步数或训练前确定的判据，而不要依赖参考能量。

### 数值异常回退与 Checkpoint

启用 `on_failure="reference"` 后，若在参数更新前检测到数值异常，各 rank 会协调执行一次回退重试：丢弃失败估计与旧采样链、保留已推进的随机流，并在 reference 精度下重新热化采样链；后续迭代保持 reference 精度，直至再次显式调用 `set_precision(...)`。自定义分布式组件须确保各 rank 的局部计算与集合通信顺序一致。启动长时间训练前，建议先在一批固定组态上对比低精度与 reference 的有限值舍入误差。

V2 HDF5 checkpoint 会将请求策略、生效策略与唯一的 master state 一并保存：

- 构造 `MCState` 时若未显式指定 `precision`，加载 checkpoint 会恢复原先保存的策略请求；
- 若构造时显式指定了 `precision`，则以新策略为准，并在数值执行方式发生变化时重新热化采样链；
- 缺少 precision 元数据的旧版 checkpoint 按 `"reference"` 模式加载。

更换精度策略或计算设备都会改变后续的蒙特卡洛演化轨迹。

### 独立参考测量

发表或汇报科学结果时，请基于训练结束的 master parameters，使用全新的随机种子和重新热化的 sampler 在 reference 精度下独立评估能量、方差与蒙特卡洛标准误，并一并记录评估开销。需要 `float64` 参考基准时，请使用 `float64` master parameters 或独立验证过的 `float64` 计算视图。
