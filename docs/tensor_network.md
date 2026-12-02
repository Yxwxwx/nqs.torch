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
