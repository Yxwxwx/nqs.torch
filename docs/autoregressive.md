# 自回归波函数与独立 Born 抽样

对局域组态 x，自回归模型把 Born 概率写为逐位条件概率的乘积。波函数的实对数模是这些对数概率之和的一半，虚部是整行组态的相位。直接生成样本时只需要条件概率。局域能与梯度使用完整波函数，包括相位。

## 从已有 Hamiltonian 开始

```python
from nqs_torch.driver import VMC
from nqs_torch.models import Transformer
from nqs_torch.sampler import AutoregressiveSampler
from nqs_torch.vqs import MCState
import torch

model = Transformer(H.space, d_model=32, n_heads=4, n_layers=2, dim_feedforward=64)
sampler = AutoregressiveSampler(H.space, method="tree")
state = MCState(model, sampler, n_samples=2048, seed=42)
vmc = VMC(H, state=state, optimizer=torch.optim.Adam(model.parameters(), lr=0.001))
step = vmc.run(10)
```

默认估计器计算精确局域能。也可以传入 `LocalEnergyEstimator` 选择 `direct` 或 `semistochastic`，或者给 VMC 提供 SR、MinSR 或 MatrixFreeSR。可微的全序列前向提供中心组态的对数导数。采样、解码缓存和局域能推理均在关闭梯度的作用域内执行。[完整 Ising 例子](../examples/autoregressive_vmc.py) · [VMC 与求解器](vmc.md)

## 接入自己的网络

`Autoregressive(space, amplitude_model, phase_model=None)` 接受一个因果 PyTorch 网络。设最大局域维数为 D，模型收到右移后的 int64 token 张量 `[B,T]`，第一列是 BOS（编号 D），返回实 logits `[B,T,D]`。位置 i 的 logits 只能依赖此前的物理 token。训练和推理都必须对同一组态给出确定的结果。相位网络接收完整的局域组态 `[B,L]`，返回弧度制实数 `[B]`。省略相位时波函数为非负实数。内置 Transformer 默认采用 FP64 参数和可训练相位，可用 `phase_model=` 替换相位，或用 `complex_phase=False` 取正振幅。

空间的合法后继由局域基、群的组合规则和目标 sector 决定。归一化前屏蔽不可能完成目标的 token；合法分支允许 logits 为负无穷，此时其 Born 概率恰为零。每个被求值的前缀至少需要一个合法、有限的 logit。表按可达量子数构建，支持部分 sector、异构局域维数、模加法和点群 XOR，以及维度超过 int64 的空间。构造 `PrefixConstraint` 的默认预算是 256 MiB，转移表按需放到对应设备。[自定义转移表例子](../examples/custom_autoregressive.py)

已有第三方模型也可以直接提供下列能力，或在每个进程初始化时用同名操作的 `.register(模型类)` 注册函数。[可选操作的分派规则](models.md)

| 操作 | 输入与结果 |
|---|---|
| `forward(x)` | 整行 int64 局域组态，返回 FP64 或 complex128 绝对 `logψ[B]`。 |
| `conditional_log_probs(prefix, *, site)` | 前缀宽度为 site。返回同设备 FP64 的 `[B, d_site]`，非法后继为负无穷，每行沿局域状态归一。 |
| `finalize_autoregressive(x, *, log_probability)` | 可选。用累计 log Born 概率和整行相位构造绝对 logψ。缺省时调用完整前向。 |
| `prepare_autoregressive(*, space, device, cache, memory_budget_bytes)` | 可选。返回一次采样拥有的解码 session，或返回 None 使用通用条件求值。 |

增量 session 的 `initial(B)` 创建空历史。`step(prefix, site=i, cache=c)` 在 i=0 消费 BOS，其余位置消费前缀的最后一个 token，返回归一化条件和新历史。`branch(c, parent)` 按索引或切片选择父历史，多个子分支可安全共享历史。调度器使用 `workspace(site)`、`row_bytes(site)` 的每行字节上界和 `retained(cache)` 的驻留字节数，并读取 `peak_bytes`、`materialized_bytes`。共享缓存可提供 `branch_bytes(site)` 表示每个子分支新增的字节上界，及 `storage_tensors(cache)` 返回其持有的全部张量。接近预算时，调度器按实际底层存储为共享页计费一次。异常和正常退出时均调用 `close()`。

## 采样方法与工作区

`sampler.sample(model, n_samples=N, generator=g)` 返回 `(SampleBatch, None)`。`g` 是与模型同设备的显式生成器。默认 `method="iid"` 返回按抽样顺序排列的 N 行。选择 `"tree"` 后，对共享前缀按条件多项分布分配整数计数，返回唯一叶及其出现次数。两种方法对应同一个 Born 分布。算法、调度、chunk 和设备会影响随机数消费顺序。零样本 rank 保持 RNG 状态。

- `traversal="auto"` 和 `"bfs"` 均按批展开前缀。`"bfs"` 优先同层队列，`"auto"` 遇到分块时先完成当前子树。`"dfs"` 优先处理根的单个子树。工作区不会通过删除小概率分支来缩小树。FP64 二项抽取支持每个 rank 至多 2⁵³ 次树抽样。
- 内置 Transformer 的 `cache="auto"` 在 V100 上为 FP64、序列长度至多 128、每头维度至多 32 的增量解码选择共享 KV 页。每个实际前缀写一次 K/V，各子分支按自己的路径直接读取祖先页。其余形状和设备默认使用连续 KV。可显式选择 `"none"`、`"contiguous"` 或 `"shared_prefix"`。共享模式在可移植实现中按索引重建历史。session 独占其缓存，在同一个 CUDA 流上创建、扩展和消费它。
- `chunk_size=2048` 限制一起求值的前缀数。默认 `memory_budget_bytes=2 << 30`，树调度计入前缀、叶输出与拼接、索引、解码历史和估算的临时工作区。预算连最小工作单元或输出都容不下时抛出 `MemoryError`。模型参数、常驻量子数表、框架分配器预留以及用户自定义网络的内部激活需另计。
- `validate=True` 独立检查合法性、归一化，以及抽样返回的绝对 logψ 与完整前向的一致性。适合首次接入新模型。生产采样默认关闭逐步对拍。采样器的 `execution="torch"` 使用可移植抽样；模型的同名参数独立控制量子数掩码与增量解码。双侧都设为 `"torch"` 即可对拍。
- 对二态、固定形状、纯张量的条件模型，可以显式调用 `AutoregressiveSampler(space, method="iid", cache="none").compile()`。首次调用由 TorchInductor 编译整段生成循环，随机数仍由传入的生成器产生，末端仍调用模型相位。模型或批形状改变可能重编译。适用于重复调用；小批量偶发运行应计入冷启动。

## 计数、误差与振幅复用

计数 c 表示独立样本出现次数。普通独立等权抽样的组质量是 c/N，ESS 为 N。每次出现另有权重时，先乘出现次数，再做全局归一化。相同组态的组质量 m 在 ESS 的平方权重和中贡献 m²/c。确定性局域能只需在每个唯一中心求一次。随机估计器为每次出现独立取样，以分块方式保存组均值和组内二阶矩。实能量标准误包含组内实部方差，观测方差使用复数绝对偏差。自定义估计器沿用 `estimator(H, model, x, *, generator)`；自有批处理可提供 `estimate_batch` 返回逐行均值和两个归并前的离差平方和。统计与梯度使用同一批次和全局权重。

`MCState` 可将刚刚生成的绝对中心 logψ 交给同一次估计，参数、缓冲区、设备、训练状态、模型操作和样本都须匹配。独立传入的样本重新求值。自定义模型只有声明可靠的单组态确定性才适合设置 `sample_log_reuse=True`；影响结果的可变状态应作为参数或缓冲区登记。`LocalEnergyEstimator(reuse_sample_logs=False)` 关闭这种复用。跨窗口的精确键振幅表用 `amplitude_cache_bytes` 设置驻留预算，默认 0。内置 Transformer 也允许通过 `neighbor_cache_bytes` 为 compact exact 连接预留前缀历史，默认 0。高重复的昂贵推理最有可能从缓存获益。[局域能接口](local_energy.md)

## 多卡、日志与 restart

用每 rank 一个模型、一张卡和显式 `SampleParallel`。传给 `MCState` 的 `n_samples` 是全局次数，各 rank 用各自的生成器独立展开自己的前缀树。采样结束后共同归一并计算梯度，逐 token 解码期间没有跨卡集合通信。诊断记录各 rank 唯一行数之和，因此两个 rank 上的相同组态各计一次。`VMC.run(..., log_every=k)` 只在选定步收集完整统计。HDF5 checkpoint 保存模型、优化器、迭代数和每个 rank 的两个生成器状态。保持 rank 数、样本划分、模型参数化、轨道顺序和积分一致即可连续运行。

```bash
python examples/molecular_autoregressive_vmc.py --checkpoint molecule.chk
python examples/molecular_autoregressive_vmc.py --checkpoint molecule.chk --resume
torchrun --standalone --nproc-per-node=4 examples/molecular_autoregressive_vmc.py \
  --device cuda --integrals molecule.chk.integrals.npz --checkpoint four-rank.chk
```

首次运行分子例子会用可选 PySCF 生成活性空间积分，并随 checkpoint 保存一份 NPZ，以固定简并轨道的方向。也可以直接提供带 `h1`、`g2`、`ecore`、`noa`、`nob` 的数值文件，此时只需基础包。[完整分子、分布式与重启例子](../examples/molecular_autoregressive_vmc.py)

对于具有精确条件概率的开边界 MPS，采样器复用同一次调用的电荷分辨右环境。`log_born_normalizer` 提供当前扇区的原始尺度，用于检验采样概率。[MPS 条件概率与原始振幅](tensor_network.md)
