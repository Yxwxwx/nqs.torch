# Core VMC

`nqs.torch` 建议把空间、波函数、采样、算符估计和参数更新分别构造。三个完整示例涵盖[自定义 Hamiltonian](../examples/custom_vmc.py)、[四种 N₂ Hamiltonian](../examples/molecular_vmc.py)和[分布式 H₅₀](../examples/hydrogen_chain_vmc.py)。

## 波函数与空间

波函数接受形状 `[batch, sites]` 的 int64 局域组态，返回同设备上的 `[batch]` 张量。正波函数可以返回实数 `log|ψ|`。带符号或复数波函数返回 `log|ψ| + iφ`。零振幅用实部 `-inf` 表示。同一个组态在一次估计或微分中要求返回确定的波函数值。训练参数用实数 PyTorch tensors。核对结果时使用 FP64，复振幅与复算符使用 complex128。

`nqs_torch.hilbert.Space` 根据有序局域 Q 基和完整或部分 sector 约束构造。已编译的 Hamiltonian 公开 `H.space`。`contains(x)` 返回同设备上的逐行合法性掩码，在支持的 NVIDIA GPU 上自动融合局域范围与扇区检查。`contains(x, execution="torch")` 选择可移植实现。合法随机初始化按 suffix-charge 选择可完成的局域状态，不需要构建全空间秩。组态也可无损转换为 int64 多字表示，字数取决于局域维度和位点数。

`NNBF` 为固定电子数的分子空间提供可训练的多行列式 backflow。SZ 将局域 ID `[0, 1, 2, 3]` 解为交错的空、α、β、αβ。SGF 每位点是一个自旋轨道。DHF 使用 `NNBF(..., complex_phase=True)` 来训练连续相位。无梯度前向复用投影缓冲叠加基轨道。满足已验证尺寸范围的 Volta FP64 批次会合并占据行选择与基轨道叠加。行列式计算由 `nqs_torch.linalg.slogdet` 派发，可微前向使用 PyTorch。普通 `nn.Module` 可以直接替换 NNBF。

在固定 `Nα = Nβ` 的 SZ 空间可用 `NNBF(H.space, spin_restricted=True)`。额外固定的量子数必须在自旋交换下守恒，例如空间轨道的 AbelianPG。网络只读取每轨道的总占据数 `0/1/2`。每个行列式项由同一套空间轨道上的 α、β Slater 相乘，产生自旋单重态。初始化时向 `model.orbitals` 写入形状 `[n_determinants, n_spatial_orbitals, Nα]` 的空间轨道。波函数仍使用交错 Fock 基的符号。若开启连续相位，两个自旋块共用只依赖总占据数的相位。

## 采样与估计

`MetropolisSampler.sample(model, state=..., n_samples=..., generator=...)` 返回 `SampleBatch` 和可在参数更新后继续使用的 `SamplerState`。每次采样刷新保留组态的波函数。samples 按采样时间再按链编号排列，保留重复行和时间信息。配置的 `n_chains` 是 rank 局部值。独立的 `ExactSampler` 按 Born 概率抽取 IID 样本，适用于显式可枚举的小空间。它和 `FullSumState` 均设有组态数和内存上限。

规则以 `rule(space, x, generator=...)` 返回候选组态和逐行 `log(q(x|y)/q(y|x))`。对称规则可以把第二项设为 `None`。采样器拒绝落在 sector 外的候选组态。`FermionHopRule(pairs=...)` 在用户指定的轨道对上对称提案，也可与全局跳跃及双激发混合。固定点群时，单激发可能锁住若干不连通的组态。`ConstrainedRule` 为每个合法态提供正概率并自动计算 Hastings 修正。用户规则的遍历性取决于转移图以及波函数的非零支撑。

在支持的 CUDA/Triton SZ 和 SGF 布局，全局单跳与双激发会直接按随机秩选取占据和空轨道。它与普通 PyTorch 路径使用相同的随机数顺序，重复供体或受体仍作为空步。额外扇区约束仍由采样器检查。

`nqs_torch.sampler.rules.UniformExcitationRule()` 可用于固定粒子数的 SGF 或固定两种自旋占据数的 SZ 电子空间。它在保持占据数的全部单激发、双激发及一个空步中均匀抽样，额外量子数由采样器检查。各类激发的概率取决于占据与空轨道数。若训练使用该规则，构造 `MetropolisSampler(space, rule=UniformExcitationRule(), ...)`。

`MetropolisSampler(..., sampling_power=1.0, parallel=parallel)` 将链的目标分布展平为 `|ψ|`。其返回的 `SampleBatch.weights` 按 `|ψ|**(2 - sampling_power)` 还原 Born 期望，`log_psi` 仍为原模型的值。一般支持 `0 < sampling_power <= 2`，默认 2 执行普通 Born 采样。多卡时给采样器和 `MCState` 传入同一个 `SampleParallel`，跨 rank 共用权重缩放。自归一化权重在有限样本下可能产生偏差，请同时观察有效样本数与独立评估的能量。

`LocalEnergyEstimator` 调用已有的 `local_energy`，复用 exact、semistochastic 和 direct 实现。随机局域能保持重复行的独立抽样语义。`chunk_size` 是波函数前向批次的上限。CPU direct 自动路径会按实系数 FP64 NNBF 的轨道布局和投影规模限制批次，降低临时投影和 LU 工作集。诊断中的 observation variance 包括内层局域能抽样噪声。能量实部的标准误差按原始链顺序使用 Geyer 的初始正序列估计自相关。时间 ID 可以有缺口，滞后按原编号的时间差计算。ESS 以独立加权样本的有效数为上限。样本频数表示重复次数，权重表示每次出现的质量，两者只相乘一次。

## 期望值与更新

`MCState.expect(H)` 返回全局加权期望。不同保持同一扇区的算符可复用同一个 state。`expect_and_grad(H)` 从无反向图的局域能和中心组态的 VJP 计算能量梯度。协方差在去除公共能量偏移后合并重复组态。复波函数保留共轭和虚部，更新在实参数坐标进行。

`FullSumState.expect(H)` 通过精确矩阵行计算归一化 Rayleigh quotient，适合独立核对小空间。它在零振幅处直接使用矩阵乘法。含零振幅的模型可实现 `amplitude(x, *, log_scale)`，返回 `exp(-log_scale) * ψ(x)`，使 `expect_and_grad(H)` 包括穿过零节点的导数。梯度接口用于 Hermitian 算符。

`FullSumState.expect_and_grad(H)` 可在 CPU 和 NVIDIA GPU 上对内置 FP64 NNBF 共用带主元的 Slater LU，计算振幅和精确梯度。导数工作区受总内存预算约束，每次调用按当前参数重建。连续调用 NVIDIA CSR 精确梯度时复用本 rank 的扇区组态。未指定 `chunk_size` 时，Volta 会在预算允许时按 1024 个组态分块。显式传入 `chunk_size` 可固定大小。自定义模型、奇异行列式及预算不足均使用通用 PyTorch 微分。`FullSumState(space, model, execution="torch")` 可显式选择通用微分以便对拍。

用 `FullSumState(H.space, model, parallel=parallel)` 在已初始化的进程组中运行精确求和。各 rank 使用相同的 Hamiltonian、模型参数和扇区，将按字典序排列的 bra 行分片保存。`sample()`、`expect(H)` 和 `expect_and_grad(H)` 都由所有 rank 调用。`sample()` 返回本地组态和具有共同缩放的 Born 权重，`expect` 返回全局能量，`expect_and_grad` 还返回全局梯度。计算仅汇集 ket 振幅，再归约能量和梯度。这里的 `max_states` 仍是全局组态数上限，内存预算约束每个 rank 的工作。

CPU 和 NVIDIA GPU 上，内置 Hamiltonian 在预算允许时将本地矩阵行保留为 CSR，直到换算符或设备。权重更新及 `.chk` 恢复后会重算波函数，CSR 可继续复用。自定义矩阵行提供者、其它设备及预算不足继续按块计算矩阵行。`execution="torch"` 也可选择流式矩阵行作为精确参考。

扇区可在预算内枚举时，可以直接对 Rayleigh 能量做确定性优化。以下代码使用已有的 `H` 和 `model` 完成一个 L-BFGS block。

```python
import torch

from nqs_torch.vqs import FullSumState

state = FullSumState(H.space, model)
parameters = tuple(p for p in model.parameters() if p.requires_grad)
optimizer = torch.optim.LBFGS(parameters, line_search_fn="strong_wolfe")


def closure():
    energy, gradients = state.expect_and_grad(H)
    for parameter, gradient in zip(parameters, gradients, strict=True):
        parameter.grad = gradient
    return energy.real


optimizer.step(closure)
energy = state.expect(H).real
```

分布式运行时给 `FullSumState` 传入共同的 `parallel`，各 rank 从相同权重开始并调用相同的优化器步骤。每次线搜索使用完整的扇区期望与梯度。

`VMC(..., optimizer=torch.optim.SGD(...))` 和 `torch.optim.Adam` 都支持普通梯度。传入 `SR`、`MinSR` 或 `MatrixFreeSR` 可先求自然梯度方向，再由 PyTorch 优化器执行更新。相同的中心组态共享 log derivative，权重与各次局域能按原始出现次数聚合。

自定义 sampler 实现 `sample(model, *, state, n_samples, generator)`，返回 `SampleBatch` 和下一次调用所需的采样状态。自定义 estimator 接收 `(H, model, x, *, generator)`，在 `x` 的设备上返回 `[B]` 个逐行物理量。自定义预条件器实现 `direction(model, estimate, gradient, *, chunk_size, parallel)`，返回 `nqs_torch.optimizer.solver.SolveResult`，方向按可训练参数的模块顺序展平。三者均可独立替换。

MinSR 在样本空间求解。NNBF 的每层权重导数可拆成激活与反传系数的外积。使用连续复相位时，每个样本对应振幅与相位两行，保留共享参数的交叉项。分布式因子路径汇集窄的激活矩阵，将反传系数按列分片，再对各 rank 的局部 Gram 之和做一次全局归约。FP64 NNBF 复用这些因子将样本空间解变换回参数方向，并在参数空间检查真实残差。此路径将存储限制在因子和样本空间矩阵。一般模型可使用稠密 MinSR 或分块的 `MatrixFreeSR`。标准 `MCState` 与 `MinSR` 组合时，全局能量协方差力与 MinSR 方向复用同一组因子或稠密 log derivative，计时一并记入 `natural_gradient`。

NVIDIA NCCL 上，因子化 MinSR 在 2048 至 4095 行的区间把 Gram 规约到进程组的 rank 0。该 rank 中心化矩阵并求解，再广播样本空间系数。每个 rank 仍参与参数方向和残差的全局计算。

CPU 上，当整块乘积的临时内存超出 `MinSR.memory_budget_bytes` 时，因子化 MinSR 可按行分块生成 Gram 矩阵。全局样本、交叉项和 Cholesky 求解保持完整。预算仍需容纳最终矩阵、分解和因子工作区。

`MatrixFreeSR` 用分块 JVP 和 VJP 实现全局度量，用真实相对残差核验 CG 收敛。NNBF 可在当前求解的预算内复用 Slater 行列式微分系数，减少 CG 迭代的重复分解。

## 并行、记录与续跑

`SampleParallel` 接收已初始化的 PyTorch process group。默认单进程。分布式运行复制模型，保持初值一致，由各 rank 分别管理链和采样器、估计器的随机流。`MCState.n_samples` 是全局预算，按商和余数分片。分布式示例还把全局链预算明确分给每个 rank。

`VMC.run(n_steps, callback=..., log_every=...)` 可直接配合 `JSONLLogger(path, provenance=...)`。建议在 provenance 记录输入哈希、参数和算符配置、seed 及软件版本。多 rank 训练可由 rank 0 写全局记录。各 stage 时间报告最大 rank 耗时，峰值反映各 rank 的最大进程 RSS 和已分配 CUDA 张量。

checkpoint 使用 HDF5。模型、优化器状态和已完成的迭代号存一份，采样链以及 PyTorch、采样器和估计器的随机数状态按 rank 保存。所有 rank 写入成功且迭代号一致后，才原子替换 `.chk` 文件。普通 HDF5 工具可以检查 `model/`、`optimizer/` 和 `ranks/`。

```python
from nqs_torch.checkpoint import load_checkpoint, save_checkpoint

# 每个 rank 都调用，path 指向同一共享文件。
save_checkpoint(vmc, "run.chk", fingerprint=config_hash)

# 重建相同配置的 vmc 后从已完成的迭代接着跑。
load_checkpoint(vmc, "run.chk", fingerprint=config_hash)
vmc.run(n_steps=100)
```

调用者提供稳定的 fingerprint，建议使用积分、Hamiltonian/扇区和训练配置的摘要。精确续跑需要相同的 world size、rank 排布和设备类型。CPU 与 CUDA 之间可以用 `load_model_state` 迁移权重，再初始化目标设备的优化器和采样状态。可在每段 `vmc.run` 后保存，长作业可以分段写盘。使用 checkpoint 的自定义 sampler 应返回 `SamplerState` 或 `None` 作为持久状态。自定义模块和优化器的 state dict 可包含张量、字典、列表、元组及普通标量。调用者管理的学习率调度器状态需要另外保存。

传入目录时写入 `checkpoint.chk`。已有 `manifest.json` 与 `.pt` 的目录仍可直接恢复。`load_model_state(path)` 在 CPU 上读取模型权重，适合单独做推理或评估。

[分子 VMC 示例](../examples/molecular_vmc.py) 先用 PySCF 生成一份固定的数值输入。首次训练和续跑都读取这份积分。第三条命令从第 20 步的状态再执行 20 步，并更新同一个文件。

```bash
python examples/molecular_vmc.py --prepare-input n2-rhf.npz
python examples/molecular_vmc.py --input n2-rhf.npz --steps 20 --checkpoint n2.chk --checkpoint-every 5
python examples/molecular_vmc.py --input n2-rhf.npz --steps 20 --checkpoint n2.chk --checkpoint-every 5 --resume
```

`--checkpoint-every 5` 在累计迭代号为 5 的倍数时更新文件，每次运行结束也会保存。作业中断后，`--resume` 从文件中最近一次完整写入的迭代继续。Slurm 续跑时让各 rank 使用同一个作业结束后仍可访问的路径。

分子示例的输入指纹包括有序对称轴、轨道布局、各模式的荷、积分与 irrep 约定。恢复旧版示例生成的文件时应使用创建它的示例版本；这些字段改变了示例的指纹，HDF5 文件格式沿用原有定义。

已有积分时可直接从第二条命令开始。生成积分所需的 PySCF 通过 `nqs-torch[pyscf]` 安装。

[H₅₀ 四卡示例](../examples/hydrogen_chain_vmc.py) 也支持这三个选项。两次启动都使用相同的积分和轨道文件，以及相同的 rank 和训练配置。再次提交时追加 `--resume`，`--steps` 指定本次新增的更新次数。

```bash
torchrun --standalone --nproc-per-node=4 examples/hydrogen_chain_vmc.py \
  --device cuda --integrals h50.npz --orbitals h50-rhf-orbitals.npz \
  --spin-restricted --steps 20 --checkpoint h50.chk --checkpoint-every 5
```

### 独立自回归抽样

`AutoregressiveSampler` 可返回逐次独立抽样，也可返回每个唯一组态的出现次数。相同的 `MCState`、优化器、四卡样本分配与 HDF5 检查点适用于这两种表示。[自回归 VMC](autoregressive.md)

变分态同样可以持有可训练 quimb 张量、冻结的外部 MPS 或它们与神经网络的乘积。[TN × NQS 单文件训练示例](../examples/tensor_network_vmc.py)
