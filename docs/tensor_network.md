# 张量网络波函数

在项目环境安装可选依赖后，可以用 quimb 构造物理张量网络，用 PyTorch 保存其变分参数。局域组态仍采用 Hamiltonian 的站点顺序和局域整数基。

```bash
uv sync --locked --extra tensor-network
```

锁文件使用 quimb 1.16.0、cotengra 0.8.4、symmray 0.5.0 和 autoray 0.11.0。基础安装可以直接使用已有的神经波函数。block2 仅用于外部 DMRG 初态与参考数据。[quimb 的 PyTorch 接口](https://quimb.readthedocs.io/en/latest/examples/ex_quimb_within_torch.html) · [symmray 的块布局](https://symmray.readthedocs.io/en/latest/block_layout.html)

## 原始振幅与可训练参数

`TensorNetworkWavefunction(space, tn, site_inds=...)` 将第 i 个整数局域态绑定到明确指定的第 i 条物理腿；每条开腿必须恰好出现一次并与对应局域维数相符。密集的 MPS、小树和可在预算内精确收缩的 PEPS 使用同一个入口。quimb 的图和 cotengra 的路径决定收缩顺序。每批从当前 PyTorch 参数中选出物理切片，共享的张量只登记一次。复张量的实部和虚部是独立的 FP64 参数，`trainable=False` 将它们登记为缓冲区。

`model(x)` 返回原始 complex128 对数振幅，含符号或相位。节点为 `-inf+0j`。`model.amplitude(x, log_scale=s)` 直接计算缩放后的振幅，保留节点导数。沿收缩树按组态保存尺度，quimb 网络的十进制指数转换为自然对数。参数所有权在构造时转给独立副本。HDF5 恢复时先重建同一结构，模型会核对站点顺序、局域基、电荷、张量连接与参数共享关系。

## 训练 TN 与神经网络的乘积

`ProductWavefunction(tn, correlator)` 接受普通 PyTorch 模块。模型对数振幅等于各因子之和。冻结 TN 可以只训练神经网络，设置 `trainable=True` 可以联合训练。一般实振幅因子会改变 Born 分布，可使用已有的 MetropolisSampler。相位因子保留 Born 分布。有限因子不能填补 TN 的真零节点。含节点的因子在 FullSum 的节点梯度计算中必须提供真实的 `amplitude(x, log_scale=...)`。当前概率为零且参数导数非零的组态可能对精确梯度有贡献，普通 MC 只观察到非零概率的组态。

局域提议需要能连接所关心的支持集。对支撑很稀疏的模型，可用合法且振幅非零的 `SamplerState.configurations` 初始化持久链。Metropolis 初始化最多重抽 32 轮，遇到不可用初态会报错。[混合 VMC 单文件示例](../examples/tensor_network_vmc.py) · [三种拓扑与精确能量](../examples/tensor_network_graphs.py)

## Abelian 块与 block2 SZ

symmray 的 sparse 布局保留每个块的实、虚 PyTorch 参数，并用 quimb 精确收缩选中的物理块。支持显式完整目标的 U1 和 U1×U1。对 SZ，外部块电荷取 `((N+ms2)//2, (N-ms2)//2)`。相连虚腿的电荷重数相同、方向相反。所有物理腿在最终收缩中按 `site_inds` 排列，symmray 负责交换奇宇称腿的符号。

费米网络还需传 `site_basis[site][local_id]=(external_id, sign)`，分别标明外部基序和单个基矢的相位。示例采用空、α、β、α†β† 四态和 C1 轨道，在一次全局相位对齐后逐项核对 block2 系数、模长和能量，再训练乘积波函数。用 `trainable=False` 可以冻结导入的块。示例中的 block2 可独立安装，核心只接收 quimb 对象。[block2 SZ 导出与混合训练](../examples/block2_tensor_network_vmc.py)

## OBC MPS 的精确独立采样

物理腿按开链顺序排列的 dense MPS 可接 `AutoregressiveSampler(space, method="iid")` 或 `method="tree"`。右环境按剩余电荷分块，通过 quimb 的无截断 LQ 构造正半定权重的因子。指定扇区时分支权重包含该扇区所有合法尾部的振幅平方。相同可达性下，这些分支也可以有完全不同的概率。权重为零的前缀没有条件概率，直接查询会报告错误。

`log_born_normalizer(model, space=space, device=device)` 返回同设备 FP64 标量 log Z。普通前向和样本始终给出原始波函数的尺度和相位。`validate=True` 复用一次采样的右环境检验 `2*log_psi.real-logZ`。每次采样从当前参数重新建环境。`cache="auto"` 同时复用左前缀，`cache="none"` 重新收缩左前缀。tree 样本的 `counts` 是出现次数。诊断项 `cache_materialization_bytes` 统计分支实际复制的前缀字节，`kv_materialization_bytes` 保留相同含义。多卡沿用样本并行，每个 rank 独立构造本地树。[投影 MPS 采样示例](../examples/tensor_network_autoregressive.py)

采样预检使用模型和采样器两者中较小的预算，计算共享右环境、可达电荷表、构造工作区和最终前向所需空间；分支与输出在剩余预算中分块。模型参数、PyTorch 分配器保留空间和线性代数库内部工作区另计。一般图和周期 MPS 可用 Metropolis。稀疏块布局当前使用按行有界的 symmray 收缩。

## 收缩与内存

一般图使用 cotengra 的固定精确路径。批量物理选择的前向按工作区预算分块；开启梯度时还须容纳整批保留的计算图。开链可将同一站点不同物理态的矩阵合并到一次矩阵乘，避免为每行复制整块虚键矩阵。小键维、短链保留普通收缩。在紧凑精确局域能路径中，满足工作量和预算条件的开链可以共享中心构型的左右单层振幅环境，对邻居只收缩第一处到最后一处变更之间的区间。它返回含相位和原始尺度的完整对数振幅。乘积模型会同时评价各个因子。定点环境仅限当前参数和当前批次，训练更新后重新构造。

计算中复数张量拆分为实参数坐标。固定样本与单独波函数调用一样，可以用 `LogDerivatives`、SR、MinSR 和 MatrixFreeSR。模型以纯数据保存图、参数共享、局域基、块布局和依赖版本；优化器、迭代和各 rank 的采样随机数继续由同一 HDF5 checkpoint 管理。

## 支持范围

| 表示 | 精确振幅和普通反传 | 自回归采样 | 微分与优化 |
|---|---|---|---|
| 密集开边界 MPS | CPU、NVIDIA V100，实 FP64 和复 complex128 | 无约束和按 Space 投影的精确 IID/tree | 实参数坐标的 Jacobian、JVP/VJP、SR、MinSR、MatrixFreeSR |
| 密集树、小型 PEPS | CPU、V100，物理腿按用户顺序，收缩必须在预算内 | Metropolis 可采这些模型 | 支持 PyTorch 自动微分，小图可用独立稠密向量检验 |
| symmray sparse U1、U1×U1 | CPU、V100，按组态选择块，含分级费米交换 | Metropolis；稀疏 MPS 使用同一矩阵行估计器 | 普通反传、参数替换；小型固定块已验证 JVP/VJP 和三种 SR。Jacobian 可逐行回退到受预算约束的普通反传 |
| block2 SZ 导入 | C1、显式四态基序，实际 DMRG 系数在 CPU 校核 | 使用导入后的 symmray 模型 | 可训练或冻结，优化过程中由 PyTorch 持有参数 |

稀疏块的布局依赖所选局域态。直接传入 `x[B,L]` 可保留顺序和重复项。额外套一层组态 `vmap` 和稀疏全图编译超出这一路径的支持范围。flat、packed、SU2 reduced、SGF/SOC 与带非平凡分子点群的 block2 导入各需独立的物理映射。稀疏 CUDA 参考路径会将构型标签拷至主机选择块，数值块和普通反传在张量设备上完成。

对拓扑、批次形状稳定并且会重复求值的密集模型，可直接尝试 PyTorch 编译接口。先在目标设备用一批合法组态对拍原始输出，再单独评估编译成本和后续调用耗时。

```python
expected = model(x)
compiled = torch.compile(model, fullgraph=True, dynamic=False)
torch.testing.assert_close(compiled(x).exp(), expected.exp())
```

单机多卡使用已有的 `SampleParallel`。每个 rank 保有同一模型，每个样本只归一个 rank；所有 rank 通过同一个 HDF5 checkpoint 恢复各自的随机数和链状态。
