# 波函数计算精度

[English](../precision.md) · [中文文档](README.md)

`MCState` 默认沿用模型的原生计算精度。`precision="mixed"` 启用分离的 value 和 derivative replay。`precision="reference"` 显式选用模型的原生计算，因此 FP32 master parameters 在 reference 模式下依然使用 FP32。

```python
from nqs_torch.vqs import MCState

state = MCState(model, sampler, precision="mixed")
print(state.precision_report())
```

[完整 VMC 示例](../../examples/mixed_precision_vmc.py) 用普通 `nn.Module` 表示横场 Ising 模型的波函数，并在训练后独立做一次 reference 测量。

## 计算边界

Mixed policy 按区域和计算角色选择精度。在 NVIDIA SM70 上，FP16 仿射层 value 计算使用 FP32 GEMM 累加和输出。启用低精度求导的区域用 FP32 operands 重放 forward，replay 导数对应这次计算。

| 区域 | 精度 |
| --- | --- |
| 符合条件的仿射层 | 降精度区域通常用 FP32，SM70 上启用 FP16 的区域以 FP16 做 value 计算 |
| 激活、网络归一化 | FP32 或模型原精度 |
| Transformer attention 和 KV cache | 默认 mixed policy 保留模型原精度 |
| Phase | 模型原精度 |
| Slater 矩阵、行列式和 spin-adapted 组装 | 模型原精度，projection 在轨道组装前提升精度 |
| Autoregressive mask、归一化和 log probability 累积 | 整数或 Boolean mask，FP64 概率 |
| Local-energy 比值、权重、force、QGT 与求解 | 保持 FP64 或 complex128 契约 |
| Master parameters、optimizer、TN contraction | 原有表示 |

Sampler、中心组态及连接组态共享同一 value policy。符合条件的无状态实数 PyTorch 网络可以直接使用混合精度。自动识别的仿射层在两种角色下均使用 FP32。验证某一模块的数值精度后，可用显式模块规则将其 value 设为 FP16。NNBF 读取占据组态的第一层使用 FP16，后续隐藏层和生成轨道位移的 projection 使用 FP32。Spin-adapted backbone 直接生成空间轨道，也使用 FP32。Transformer 的 feed-forward expansion 使用 FP32，attention、residual update 和 logits 保持 FP64。`ProductWavefunction` 中符合条件的神经因子沿用各自网络的规则。其余模型和未验证设备使用原生精度。需要严格要求启用时，可设置 `on_unsupported="error"`。

自动识别会检查训练、梯度、inference mode 和对应设备 autocast 的不同组合。只要这些设置改变计算图，模型就按原有的 `forward` 和原生精度执行。需要对这类模型使用混合精度时，可以显式声明精度边界。

在符合条件的 Volta Transformer 推理中，一个 kernel 以 FP64 计算 LayerNorm，并直接写入下一次 projection 所需的 dtype。FP32 feed-forward expansion 直接读取 FP32 输出。符合条件的完整序列 reference 求值也使用该 kernel，LayerNorm 的归约和输出均为 FP64。`execution="torch"` 在相同精度策略下使用 PyTorch LayerNorm。

Transformer 的 CUDA mixed derivative replay 在工作区容许时，以 FP64 归约重复的 token 和相位梯度，避免对同一参数做原子累加。更大的输入沿用 PyTorch lookup backward。这个局部优化保持采样和优化器设置。

## 局部规则和独立求值

```python
import torch

from nqs_torch.precision import PrecisionPolicy, evaluate, precision_scope

policy = PrecisionPolicy.mixed(on_failure="reference").with_module(
    "backflow", forward_dtype=torch.float32, derivative_dtype=torch.float32
)
values = evaluate(model, x, precision=policy)
replayed_values = evaluate(model, x, precision=policy, role="derivative")

with precision_scope(model, policy), torch.no_grad():
    energies = local_energy(H, model, x)
```

上面的 `backflow` 是 `NNBF` 的投影层名称。局部规则按已注册的仿射层路径指定，`"reference"` 选用该区域的原始 dtype。报告列出各区域的有效精度。未知路径或共享参数收到冲突规则时会报错。CPU 可以显式使用 FP32 value 和 replay。

复杂用户模型可为对应类型注册 `precision_regions`，也可定义同名方法。返回仿射层路径与布尔值的映射，布尔值表示 mixed preset 是否默认启用该区域。在对应区域调用 `nqs_torch.precision.dense(layer, inputs)`。在相位或行列式计算前，将输出提升到所需的敏感区精度。独立场景可通过 `evaluate` 或 `precision_scope` 启用策略。作用域外直接调用模型时，使用其原生 `forward`。

无梯度 operand copies 随参数更新失效。绕过 PyTorch 版本计数修改张量或更换模型结构后，调用 `state.invalidate_precision()`。SM70 value 作用域临时设置进程级 CUDA matmul flags 以保证 FP32 累加，退出时恢复。并发修改这些 flags 应安排在作用域外。已编译的 reference autoregressive rollout 保留原路径。Mixed rollout 使用与完整求值匹配的 eager decode。

在 Volta 和 PyTorch 2.14 上，VMC 可将符合条件的混合精度 NNBF 与实数网络的短程固定形状 Metropolis 轨迹捕获为 CUDA Graph。每种形状首次捕获有额外开销，重放使用当前 master parameters 和 sampler 的 RNG。从 checkpoint 恢复后按需重建 graph。

计算 packed 分子行时，符合条件的混合精度 NNBF 也可重放完整的邻居批次。每个 block 从当前 master parameters 刷新 compute operands，并沿用指定的波函数 chunk size。最后不足一块的组态走 eager 求值。

符合条件的自定义网络可重放完整的邻居批次，也可对有界固定大小的批次重放局部协方差 VJP。VJP 保留每次采样的归一化权重，并读取当前 master parameters。全局梯度沿用 FP64 归约。

## 回退、续算和最终测量

`on_failure="reference"` 允许在检测到更新前的数值失败时，由各 rank 协调重试一次。状态丢弃失败估计和旧链，保留已推进的随机流，并按 reference 分布重新执行 sampler 的 burn-in。后续步骤继续使用 reference，直到显式调用 `set_precision(...)`。自定义分布式组件需要保证各 rank 的局部计算和 collective 顺序匹配。长时间训练前，用固定组态对拍检查有限值的舍入误差。

V2 HDF5 checkpoint 保存 requested 和 effective policy，以及唯一的 master state。构造时未显式指定策略的状态可恢复保存的请求。构造时指定的策略优先，数值执行改变时重新热化。缺少 precision 元数据的旧 checkpoint 按 reference 读取。变更策略或设备时，训练轨迹也会改变。

最终科学结果应基于训练结束的 master parameters，用独立随机种子和新建或重新热化的 sampler，做 reference 能量、方差和 Monte Carlo 误差测量，并计入测量耗时。需要 FP64 oracle 时，采用 FP64 master parameters 或独立支持的 FP64 compute view。
