# 波函数计算精度

[English](../precision.md) · [技术文档](README.md)

`MCState`、`MultiState`、`evaluate` 与 `precision_scope` 默认完整保留模型自身的原生 dtype（以 `torch.float64` 构建模型即执行标准 `float64` / `complex128` 参考计算）。仅当显式传入 `PrecisionPolicy` 时才会降低神经网络层的计算精度，而敏感的量子力学归约、Slater 矩阵组装、线性方程求解与主参数权重始终严格保持 `float64` / `complex128`。

```bash
python examples/mixed_precision_vmc.py
```

```python
import torch
from nqs_torch.precision import PrecisionPolicy
from nqs_torch.vqs import MCState

# 可跨 CPU、V100 (SM70)、A100 (SM80) 与 RTX 4090 D (SM89) 移植的 FP32 神经网络求值：
fp32_policy = PrecisionPolicy.mixed(forward_dtype=torch.float32, derivative_dtype=torch.float32)
state = MCState(sampler, model, n_samples=1024, precision=fp32_policy)
print(state.precision_report()["effective"])

# 预设字符串 precision="mixed" 在 SM80/SM89 上启用 FP16 前向 / FP32 求导策略
# （在 CPU 与 SM70 上会按默认 fallback 安全回退至 reference FP64）：
sm89_state = MCState(sampler, model, n_samples=1024, precision="mixed")
```

`precision_scope` 返回 `PrecisionReport`。`effective` 给出各模块求值和求导使用的实际精度，`fallback` 记录未采用请求精度的原因。`MCState.precision_report()` 还通过 `numerical_fallback` 和 `resume` 记录数值回退与恢复时的策略变化。`MultiState` 沿用模型原生精度时，`precision_report()` 返回 `None`。

## 按模块区域与计算角色划分精度边界

`PrecisionPolicy` 按 **模块区域（region）** 与 **计算角色（role：`"value"` 用于抽样及局域能量前向，`"derivative"` 用于梯度重放）** 独立指派算术精度：

| 计算区域 | 实际执行精度 |
| --- | --- |
| 通过资格审查的仿射神经网络层 | `PrecisionPolicy.mixed(forward_dtype=torch.float32)` 下在 CPU/SM70/SM80/SM89 均走 `float32`；在 SM80/SM89 上显式启用时支持 `float16` 输入配 `float32` GEMM 累加 |
| 激活函数与 LayerNorm | `float32` 或模型原生精度 |
| `Transformer` 注意力、KV 缓存、掩码与 $\log P$ | 整数/布尔掩码、`float64` 条件概率与模型原生精度注意力 |
| 波函数相位、Slater 矩阵、行列式与自旋适配求和 | 模型原生精度（轨道投影在组装行列式前先行升回高精度） |
| 局域能量比值、权重、变分力、QGT、线性求解与主权重 | 严格 `float64` / `complex128` 与主参数精度 |

- **自动模型资格审查。** 计算图跨 `train` / `grad` / `inference_mode` 保持不变的无状态实数普通 `nn.Module` 会自动获准执行 `float32` 前向与求导。内置 `NNBF` 与 `SpinAdaptedNNBF` 仅降低空间/回流仿射层至 `float32`；`Transformer` 仅将前馈扩展层降至 `float32` 而保持注意力、残差与 logits 为 `float64`。在 `MultiState` 上传入 `value_dtype=torch.float32` 可在抽样与原始算符作用期降低合格稠密层精度，同时保持导数、Gram 求解与 Ritz 代数为 `float64`。

## SM89 上带严格误差上界的 FP64 Tensor Core 与 SIMT 算子

在 Ada SM89 上，`execution="auto"` 按可用工作区为符合条件的 FP64 运算选择下列路径。

1. **精确 base-256 整数 Tensor Core FP64 矩阵积（`SpinAdaptedNNBF` 与 `MinSR`）。** 大型对齐 `float64` 已占轨道投影、复制单态/多态 `MinSR` 特征 Gram（$A A^\mathsf{T}$、$D D^\mathsf{T}$、$D^\mathsf{T} A$）以及复制 Cholesky 尾块更新将按 2 的幂缩放后的 `float64` 输入精确编码为 10 位有符号 base-256 数字并在 `int32` Tensor Core 上累加（单个接受内积的相对误差 $< 4 \cdot 2^{-53}$）。遇到不安全指数、相消过小或非有限值的子块自动回退直接 `float64` 内积重算，且每次 Cholesky / 耦合求解均在原始 `float64` 位移方程上严格校验相对残差（任一 rank 未达标即跨卡重跑标准 `float64` 求解）。RTX 4090 D 还可用原生 FP64 内核分解 1536 至 4096 阶实矩阵的对角块。各进程先确认可用性，若分解失败或原方程残差超限，则共同回退。
2. **复数 MinSR 的宽雅可比矩阵。** 在 Ada 上，使用压缩振幅基的求解器可将参数列分为 1,024 列一组，每组独立缩放。归一化的 FP64 元素舍入到含 80 个小数位的二进制定点网格。令 $H$ 为含补齐部分的组宽，若两行均非零且缩放后的内积绝对值小于 $H 2^{-28}$，或遇到不安全的指数和非有限输入，则直接用 FP64 重算。跨组求和及求解使用 FP64。组间相消仍可能放大最终相对误差。并行处理的组数受可用工作区约束，空间不足时沿用原有对称矩阵乘法。
3. **1-ULP 修正索引自旋行列式 LU。** Ada 上的 `SpinAdaptedNNBF` 对 2–7 阶实数索引行列式每个矩阵分配一个线程。8–11 阶使用半 warp 或单线程寄存器分解。寄存器路径通过 FMA 残差判据修正主元商。两条路径按同一列顺序累积主元。若其绝对值均在 $[2^{-76},2^{77})$，先求补偿乘积再取一次对数，11 项相乘仍在 FP64 正常范围。遇到零主元、极端值或非有限值则沿用逐项对数归约。
4. **可移植参考路径切换。** 在模型或估计器上设置 `execution="torch"`（或开启 `torch.use_deterministic_algorithms(True)`）即可随时强制使用纯 PyTorch `float64` 算术。

## 带误差上界认证的 INT8 Tensor Core 投影（`certified_projection`）

在 RTX 4090 D 上的大规模实数非限制 `float64` `NNBF` 计算中（Slater 阶数 $N \in [48, 64]$、1–2 个行列式、回流宽度 $128$–$256$、$1.5N \le \text{modes} \le 128$、无梯度前向分块 $1024$–$2048$ 行），`PrecisionPolicy.certified_projection()` 利用 INT8 Tensor Core 加速已占行投影并逐构型计算行列式对数模误差上界：任何估计误差超过 `1e-9` 的行（含近节点或符号不确定构型）均自动回退 `float64` 精确重算：

```python
state = MCState(sampler, model, chunk_size=1024, precision=PrecisionPolicy.certified_projection())
```

## 子模块精度覆盖、自定义模型与 CUDA Graph 重放

```python
import torch
from nqs_torch.local_energy import local_energy
from nqs_torch.precision import PrecisionPolicy, evaluate, precision_scope

policy = PrecisionPolicy.mixed(forward_dtype=torch.float32, derivative_dtype=torch.float32)
policy = policy.with_module("backflow", forward_dtype="reference", derivative_dtype="reference")

values = evaluate(model, x, precision=policy)
with precision_scope(model, policy), torch.no_grad():
    energies = local_energy(H, model, x)
```

对于自定义复波函数，可注册 `precision_regions(model) -> {module_path: include_in_mixed}` 并在降精度区域内通过 `nqs_torch.precision.dense(layer, inputs)` 调用线性层，随后在进入相位或行列式代数前升回高精度。

在 PyTorch 2.12–2.14 CUDA 环境中，定形内层循环会在 `MemoryPolicy` 预算内自动捕获为 CUDA Graph 重放，覆盖 Metropolis 短提案块（SM89）、安装了匹配 [预编译原生 wheel](native_development.md#安装预编译原生-wheel) 时的全尺寸 `local_energy` 邻居分块与长预烧块（SM80/SM89），以及单卡 `Dense` FullSum TDVP 子阶段（[TDVP / tVMC](tdvp.md#已验证的执行加速与硬件支持范围)）。

## 两阶段 `float64` 精修、跨卡回退与断点保存

- **混合精度预训练 $\to$ `float64` 精修。** 以 `float64` 主参数配合 `PrecisionPolicy.mixed(...)` 快速预训练，随后调用 `state.set_precision("reference")`（保留主参数、优化器动量与 RNG 流，同时丢弃旧链重新以 `float64` 预烧）完成高精度精修（[examples/mixed_precision_vmc.py](../../examples/mixed_precision_vmc.py)）。
- **跨卡协调回退与 v2 checkpoint。** 设置 `on_failure="reference"` 可在更新前出现数值异常时跨全卡协调回退至 `"reference"` 精度重试。V2 HDF5 checkpoint 同时记录请求策略、实际生效策略与 `float64` 主权重；最终科学报告的能量务必在冻结主参数、`"reference"` 精度与独立抽样种子下认证。

---

相关文档：[混合精度 VMC 示例](../../examples/mixed_precision_vmc.py) · [显存预算](memory.md) · [可选 CUDA 算子](native_development.md)
