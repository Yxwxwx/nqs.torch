# 分子 Hamiltonian 与批量局域能

## 安装与运行

基础安装可读取任意来源的实数或复数分子积分，并计算矩阵行、稀疏 ED 和局域能。

```bash
uv sync --locked --group dev
mkdir -p logs
sbatch --partition=cpu --cpus-per-task=4 --mem=8G --time=00:05:00 \
  tools/cpu.sbatch .venv/bin/python examples/molecular_local_energy.py
```

从现有 PySCF RHF 对象提取积分时，运行 `uv sync --locked --extra pyscf`。通过 pip 安装时使用 `pip install 'nqs-torch[pyscf]'`。单文件示例直接定义数值积分和两行列式 NNBF，然后计算指定组态的局域能。[单文件示范](../examples/molecular_local_energy.py)

## 提取积分

```python
from nqs_torch._pyscf.ao2mo import integrals as itg

ncas, n_elec, spin, ecore, h1e, g2e, orb_sym = itg.get_rhf_integrals(
    mf, ncore=0, ncas=None, pg_symm=True, g2e_symm=8
)
```

`mf` 提供已收敛的共享实轨道。活性轨道按原 MO 顺序取 `[ncore:ncore+ncas]`。`ncas=None` 选取剩下的全部轨道。冻结轨道必须双占据。活性电子数是总电子数减去 `2*ncore`，`spin` 是 `Nα−Nβ`。以 Hartree 为单位，`h1e` 包含冻结芯势，`ecore` 包含核排斥和冻结芯常数。无冻结芯时 `ecore` 等于核排斥。关闭 `pg_symm` 或使用无对称性分子时，`orb_sym` 是全零列表。

提取器提供 PySCF 的 `s1`、`s4` 和 `s8` 形状，对应 `g2e_symm=1/4/8`。默认是 `1`。大输入可用 `8` 保持紧凑。提取器支持 C1、Ci、Cs、C2、C2v、C2h、D2 和 D2h。使用线性群或其他群时，可在所选有限阿贝尔子群中重新标注 MO。

## 用数组构造 H

```python
from nqs_torch import HamiltonianDriver, local_energy

driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi", "U1", "AbelianPG")
Q = driver.Q
driver.initialize_system(ncas, target=Q(n_elec, spin, 0), orb_sym=orb_sym)
H = driver.get_qc_hamiltonian(h1e=h1e, g2e=g2e, ecore=ecore, iprint=1)

rows = H.connections(x)
solution = H.diagonalize(k=1, representation="csr")
values = local_energy(H, model, x, chunk_size=4096)
```

三轴分别是活性电子数、两倍自旋投影与 XOR irrep。第三轴取 0 选全对称扇区。初始化时传 `sector={0: n_elec, 1: spin}` 会保留该粒子数和投影的所有 irrep。两轴模式使用 `set_symmetry_groups("U1Fermi", "U1")` 和 `target=Q(n_elec, spin)`。三轴构造需要每个轨道的归一化标签，C1 使用显式全零。标签为整数 0–7，物理含义取决于声明的群和编码。读取 FCIDUMP 等文件时，按文件的群和已知编码映射标签。基准中的 N₂ 文件使用 Molpro D2h 表，转换到 PySCF 的编号。

每站点依次是 `0, α, β, αβ`，其 irrep 为 `0, γp, γp, 0`。Fock 基按站点升序、站点内 α 再 β。与自旋分块软件比较时，需要将 $(-1)^{\sum_{i<j}n_{i\beta}n_{j\alpha}}$ 同时应用于波函数和 H 的基序变换。

`h1e` 在 RHF 路径是形状 `(n,n)` 的实对称数组。`g2e` 是 chemist $(pq|rs)$。一电子项为 $h_{pq}a^\dagger_{p\sigma}a_{q\sigma}$，二电子项为 $\tfrac12 (pq|rs)a^\dagger_{p\sigma}a^\dagger_{r\tau}a_{s\tau}a_{q\sigma}$，对全部指标求和。设 `p = n*(n+1)//2`，支持 `(n,n,n,n)`、`(p,p)` 或 `(p*(p+1)//2,)`。配对索引按较大轨道号对应的下三角行计算。对称性校验允许至多 `1e-12 Eh` 的舍入差。稍有差异的对称伙伴合并为其平均值，PG 禁阻元素归零，超阈值报错。`iprint=1` 显示禁阻元素统计与激发模板数。所有合法激发保留精确非零系数。给同一份积分传 `ecore=0` 可计算去常数的活性空间 H，原 H 的每个对角、谱根和局域能相差一次常数。

## UHF、GHF 和 DHF

四种提取器都返回 `(ncas, n_elec, spin, ecore, h1e, g2e, orb_sym)`，保留输入 MO 次序。`ncore` 代表冻结的已占据对。

| SCF | 扇区和局域基 | 积分 |
| --- | --- | --- |
| RHF | SZ，空间轨道的四态基 | 共享轨道积分；实轨道可打包，复轨道使用 complex128 s1 |
| UHF | SZ，空间轨道的四态基 | `(hα, hβ)` 和 `(gαα, gαβ, gββ)`；复轨道使用 complex128 s1 |
| GHF | SGF，自旋轨道的 `0/1` 基 | FP64，自旋轨道 s1/s4/s8 |
| DHF | SGF，无对近似下的旋量轨道 `0/1` 基 | Complex128，旋量轨道 s1 |

`get_uhf_integrals(mf, ncore=..., g2e_symm=8)` 对同自旋积分返回 s8，对混合自旋 `gαβ` 返回 s4。混合积分的左轨道对是 α，右轨道对是 β，交换轨道对得到 `gβα`。`orb_sym` 可传一个共用标签向量，或传 `(labels_alpha, labels_beta)`。双占据站点的 irrep 为两标签 XOR。

对已经准备好的复空间轨道，RHF/UHF 提取时用 `g2e_symm=1, pg_symm=False`。用 `general_s1`、轨道布局和完整的模式荷构造 H。复共轭作用在每个轨道对的第一个指标，混合自旋块按轨道对交换恢复。冻结芯密度用共轭转置构造，冻结能量的虚部经过检查。已缓存的打包 AO 积分只有在完整恢复同时满足 32 MiB 和 `mf.max_memory` 四分之一的限制时才展开，否则按实部和虚部依次变换。无 AO 缓存时使用 PySCF 的磁盘半变换，内存中仍需容纳返回的活性空间四指标张量。[有向积分与活性空间的荷](symmetry.md)

GHF 和 DHF 的输入 `ncas` 计轨道对，返回的第一项计展开后的单个自旋轨道数。传给 driver 的 `n_sites` 使用这个返回值。SGF 使用电子数轴及可选的阿贝尔点群轴，返回元组中的 `spin` 保留 PySCF 的名义自旋。DHF 在无对近似下取四分量参考的电子分支，并按 PySCF 的 Gaunt 或 Breit 设置变换两电子积分。DHF 使用 `pg_symm=False`。提取器检查两电子积分的粒子交换和复共轭对称性，在不超过 `1e-11 Eh` 的差异内平均对称伙伴。矩阵行按 `H[x,y]` 返回。

```python
mf = scf.DHF(mol).set(with_gaunt=True, with_breit=True).run(conv_tol=1e-12)
n, electrons, _, ecore, h1, g2, labels = itg.get_dhf_integrals(mf, pg_symm=False)
driver = HamiltonianDriver()
driver.set_symmetry_groups("U1Fermi")
driver.initialize_system(n, target=driver.Q(electrons), orb_sym=labels)
H = driver.get_qc_hamiltonian(h1e=h1, g2e=g2, ecore=ecore)
exact = local_energy(H, model, x)
sampled = local_energy(H, model, x, method="direct", threshold=1e-3, n_draws=1000)
```

[N₂ 四种 SCF 的完整 ED 示例](../examples/molecular_ed.py) · [复数 DHF 局域能示例](../examples/relativistic_local_energy.py) · [block2 积分接口](https://github.com/block-hczhai/block2-preview/blob/master/pyblock2/_pyscf/ao2mo/integrals.py)

## 用户波函数

`x` 为 `[B,L]` 整数站点组态。函数在输入设备上把 int64 张量交给普通 `nn.Module` 或 callable。模型返回同设备的 `logψ[B]`，可以返回切片或共轭视图。实数输出表示正振幅的自然对数。带符号实振幅用相位 0 或 π 的复数输出，复波函数用任意有限相位，实部为 `log|ψ|`。

估计器按 bra 行计算 $H_{xx}+\sum_{y\ne x}H_{xy}\exp(\log\psi(y)-\log\psi(x))$，保留重复组态、行序、设备及逐行虚部。邻居的 `log|ψ|=-inf` 贡献零，中心为零时抛出包含批次行号的 `ValueError`。累加使用 FP64 或 complex128，并按行缩放加权振幅比。空批次返回 H dtype 的空向量。

估计器在无梯度模式运行，模型的训练或评估模式由调用者设置。模型对同一组态应给出确定的振幅，允许分块和去重。模型可在连续前向间复用输出缓冲，估计器会在分块之间保存其值。模型参数或缓冲可以在调用之间更新。振幅在一次调用结束时释放，H 持有只读系数与可重用的设备结构。始终按原始模型精度计算前向。较大网络可通过 `chunk_size` 限制前向组态数，行生成也分块处理。

## 执行器

分子构造器直接读取 s4/s8 的紧凑配对布局，预编译单、双激发及旁观电子贡献。固定电子数的 SGF 和固定 `Nα,Nβ` 的 SZ 用占据字按行选择激发。SZ 按 α₀、β₀、α₁、β₁ 排列，SGF 按输入旋量顺序排列。CPU 支持一个占据字，NVIDIA CUDA 支持最多两个，每个模式占一位。连接筛选应用声明的 XOR 轨道标签。GPU 可在压缩字上去重，再按模型分块解码和归约。DHF 的复数连接和局域能分别保留矩阵元与波函数的相位。

适用的 GPU 格点局域能也在固定宽度行上运行。大批量先对有效目标和代表零权重槽的中心组态去重，再评价波函数并按原行归约。

通用自定义 H 和其他分子扇区可使用 PyTorch 路径。更换 H 或模型沿用同一调用。使用 `H.connections(x, execution="torch")` 和 `local_energy(H, model, x, execution="torch")` 切换到可独立核对的张量执行。行查询和局域能按输入组态工作。稀疏与 matrix-free ED 另外建立全扇区编号。[稀疏 ED](exact.md)

## 可选 CUDA 加速

可选 CUDA 库提供压缩组态精确哈希，以及实数和复数的批量对数行列式。对应头文件、绑定和内核分别在 `csrc/cuda/local_energy/` 和 `csrc/cuda/linalg/`。基础安装可直接使用 CPU，使用 `nqs-torch[nvidia]` 可准备 NVIDIA Triton 路径。普通导入无需 CUDA Toolkit。用运行环境的 Python 显式构建，再在构造模型前调用 `torch.ops.load_library(library_path)`。

```bash
MAX_JOBS=2 TORCH_CUDA_ARCH_LIST=7.0 python -m nqs_torch._native.build /path/to/nqs_cuda.so
```

构建命令中的 `7.0` 对应 V100。源码包和 wheel 都包含构建所需的源码。构建需要 Ninja，以及与运行环境匹配的 PyTorch、CUDA Toolkit 和 C++ 编译器。构建命令可在任意工作目录运行。

加载可选库后，适用大小的 CUDA 占据字批量使用精确哈希去重。算子在调用者的 CUDA 流上比较完整占据字。中心和邻居合计至多 65536 个字时，算子还可直接写出用户模型所需的组态。解码缓冲区按输入字数预留，实际只写出唯一组态。唯一组态的顺序由执行决定，局域能仍按原始样本顺序输出。哈希表和排名表合计最多 4 MiB。其它输入沿用排序去重。

用户模型可以调用 `from nqs_torch.linalg import slogdet`。输入形状为 `[..., n, n]`，返回同一设备上的单位相位（实数时为符号）和实数对数幅值。批量大小 `B` 是全部前导维度之积，包含实际参与本次求值的行列式。用户也可以直接用 PyTorch 实现 `logψ(x)`，传给同一个 `local_energy(H, model, x)`。

下表给出已加载可选库时，V100（SM70）上稠密、非空 eager 推断的自动选择。

| 矩阵 | 实现 |
|---|---|
| FP64，1–16 阶 | PyTorch |
| FP64，17–32 或 65–128 阶 | cuBLAS 批量 LU，Triton 归约 |
| FP64，33–64 阶 | 行主序或列主序连续矩阵使用 warp LU，其余布局使用 PyTorch |
| complex128，1–24 阶，或 25–32 阶且 `B ≤ 128` | warp LU |
| complex128，其余 25–128 阶 | cuBLAS 批量 LU，Triton 归约 |

cuBLAS 使用带部分选主元的分解。归约从一基枢轴恢复置换符号，对每个对角元分别计算相位和对数幅值。遇到零枢轴、极端幅值或非有限结果时，同一 GPU 程序在私有工作区用原矩阵复核。精确奇异结果为相位 0、对数幅值负无穷。算子使用调用者的 CUDA 流，保留输入张量和进程的线性代数库偏好。行主序可用普通转置视图，受支持的非连续视图会先压紧。

CPU、超出已验证阶数的输入、要求梯度的矩阵、`torch.func`、`torch.compile` 以及未加载扩展的环境使用 PyTorch。较旧的可选库仍可在其支持的范围内提供 warp LU。便携路径的极端值精度取决于 PyTorch 和设备库。在测试的 V100 软件栈上，部分含非零次正规枢轴的矩阵会在 PyTorch LU 中返回非有限结果。

固定电子数的分子可使用[半随机直接生成](local_energy.md)。强单、双激发精确计算，弱双激发通过按源轨道对预编译的热浴表抽取。落在已占据目标上的尝试贡献为零，其概率保留在归一化中。
