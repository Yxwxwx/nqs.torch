# 稀疏 exact diagonalization

[English](../exact.md) · [技术文档](README.md)

构造好[自定义](hamiltonian.md)或[分子 Hamiltonian](molecular_local_energy.md) 后，调用 `H.diagonalize(...)` 即可在声明的对称扇区内求解最低的若干代数本征对。

```bash
python examples/hubbard_2d.py
```

```python
result = H.diagonalize(k=3, device="cpu", representation="auto", tol=1e-10)
print(result.eigenvalues, result.residuals, result.selection_reason)
```

## 基矢约定与收敛校验

`H.index` 提供当前扇区的维数以及按字典序排列的 `rank`、`unrank` 和 `iter_chunks` 方法。返回的本征向量以列向量形式按该基矢顺序存储。与其他软件核对结果时，请先对齐轨道排序与 Fock 相位约定；遇到简并本征值时，应比较整个简并子空间而非单个向量。

求解器在返回前会独立重算每个本征对的相对/绝对残差及本征向量正交性。若迭代停滞或未达到 `tol`，则抛出 `ConvergenceError`，并把已得的部分结果与诊断信息附在 `error.result` 中。

## 选择矩阵表示

| `representation` | 行为与适用场景 |
| --- | --- |
| `auto` | 默认选项。满足条件时优先在 GPU 上使用二态直接寻址。其余情况结合 `memory_budget_bytes` 估算 CSR 存储与 Krylov 工作区，内存足够时选 `csr`，否则切换为 `matrix_free`。 |
| `csr` | 一次性组装稀疏矩阵行并在多次 Krylov 迭代中复用；适合重复生成矩阵行开销较大的情形。 |
| `matrix_free` | 每次矩阵–向量乘都直接由行计划或算符实时施加，大幅降低矩阵存储占用。 |
| `dense` | 构造稠密矩阵并调用 `torch.linalg.eigh`，适合极小扇区或需要全谱的场景（默认上限 `dense_max_dimension=256`）。 |

传入 `memory_budget_bytes="auto"` 可根据当前可用 CUDA 显存规划。默认上限为 1 GiB，也可以指定数值，同时约束 CPU 上的 CSR 组装和 GPU 显存。

如需直接接入自定义 CPU 流程，可用 `H.to_scipy_csr()` 分块组装 SciPy CSR 矩阵，或用 `H.as_linear_operator()` 获取 CPU `LinearOperator`。两者均要求自定义行提供者返回已合并的精确 bra 行矩阵元。完整目标量子数与部分对称扇区共用同一接口。

### 外部算符

用户对象提供 `H.space`（`Space`）、`H.dtype`（`torch.float64` 或 `torch.complex128`）和 `connections(x)` 即可调用 `nqs_torch.exact.diagonalize(H, k=2)`，无需继承基类或实现扇区编号。ED 与 local energy 共用可选的[行生成器](../../examples/custom_hamiltonian_rows.py)。CSR 在 CPU 上组装，matrix-free 在求解设备上生成行。用 `PreparedRows.capacity` 或普通对象的 `row_capacity` 声明**每行非对角邻居数上限**，避免按稠密矩阵估算内存。传入 `execution="torch"` 可绕过注册的加速器。

### 求解器与硬件后端

单进程 CPU 稀疏求解采用 SciPy ARPACK（`eigsh`），并内置正交降维（deflation）检验，避免在简并子空间漏根。GPU 与分布式求解采用 restarted block Rayleigh–Ritz，稠密对角化仅限于小维度的投影子空间。在受支持的 NVIDIA GPU 上，二态交换模型会自动启用压缩 matrix-free 核函数，大尺度 CSR 计算则会开启调优后的 SpMV。若需可移植基准对照，可在相同表示与精度下传入 `execution="torch"`。

在完整二态直积空间里，字典序行号就是以第 0 个格点为最高位的位串。对角项和固定的单点、双点翻转可以直接定位向量元素，省去全空间查表。编译器根据局域矩阵判断是否适用，与算符名称及晶格形状无关。固定粒子数的交换扇区仍使用独立的编号表。每张 GPU 预分配本地 Krylov 工作区，迭代和重启时只写入新增列或保留列。

## 多 GPU 求解单个扇区

要在多张 GPU 上联合求解同一个大扇区，请在计算分配内按每卡一进程启动程序。[examples/distributed_ed.py](../../examples/distributed_ed.py) 演示了 `LOCAL_RANK` 绑定与 NCCL 初始化：

```bash
torchrun --standalone --nproc-per-node=4 \
  examples/distributed_ed.py --device cuda --sites 24 --roots 4
```

在自己的脚本中，先在各 rank 上构造完全相同的 `H`，再将各 rank 的本地 `device` 与已初始化的 `process_group` 传给 `H.diagonalize(...)`。`representation` 可选 `"auto"`、`"csr"` 或 `"matrix_free"`（`"dense"` 仅支持单进程），设置每 rank 的 `memory_budget_bytes` 时请为通信临时缓冲留出余量。

每个 rank 仅保存本地分片的矩阵行与 Krylov 向量。每次矩阵–向量乘会在 rank 间汇集当前向量块，内积与残差则做全局归约。各 rank 得到的本征值和残差完全一致；`result.eigenvectors` 只包含 `result.basis_slice` 对应的本地行，如需完整向量可按切片顺序拼接。多卡扩展性取决于扇区维数与卡间互连带宽。该示例也支持 `--device cpu`（走 Gloo 后端）用于本地正确性测试。
