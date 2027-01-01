# 用边际 NES 求解 Kramers 双重态

[English](../kramers.md) · [单文件示例](../../examples/kramers_marginal_nes.py) · [激发态](excited_states.md)

奇电子体系的时间反演满足 $T^2=-1$。零场下，厄米且保持时间反演对称性的 Hamiltonian 具有成对的本征态。默认示例求解含自旋轨道耦合的三电子 Hund 模型最低三个双重态。物理空间保留固定粒子数的全部行列式，无需指定总自旋或自旋投影。

```bash
python examples/kramers_marginal_nes.py --steps 2 --audit quick
torchrun --standalone --nproc-per-node=2 examples/kramers_marginal_nes.py \
    --seed 42 --steps 160 --pairs 3 --pilot-init --audit full
torchrun --standalone --nproc-per-node=2 examples/kramers_marginal_nes.py \
    --h2s 4 --seed 42 --steps 120 --pairs 2 --pilot-init --audit full
python examples/kramers_marginal_nes.py --input H2S-5-1.npz --steps 10 --no-ed
```

仅 `--h2s` 需要可选依赖 `pyscf`。两步训练和三组链的快速复测用于检查接口。单独使用 `--ed` 时只执行至多 56 个行列式的只读对角化，随后退出。训练和复测都不读取 ED。可选的 `--pilot-init` 按历史 CPU 顺序抽取线性层初始值，求值前将权重全部转为 FP64。

## Spinor 与积分

使用创建算符升序和相邻排列的 spinor，约定 $T|p\rangle=|\bar p\rangle$、$T|\bar p\rangle=-|p\rangle$。`nqs_torch.kramers.time_reverse(x)` 返回互换后的占据和多体相位。仅当一对中只有第二个 spinor 占据时，贡献一个负号。双占据时交换次序的负号与单粒子相位抵消。输入为每个 spinor 一个占据数的 int64 张量。

使用库内编译的 spinor 量子化学 Hamiltonian，保留完整伙伴，只固定一个 `U1Fermi` 轴。二电子积分采用完整复数化学家记号 s1。`check_kramers_hamiltonian(H)` 检查一、二电子积分是否满足上述规范。Zeeman 项、缺失伙伴或固定非零自旋投影的扇区超出当前支持范围。一般 spinor 必须先转换基底，同时变换积分与初始轨道。仅靠数值对称性检查无法恢复原始基底约定。

`--input` 读取含 `h[L,L]`、`g[L,L,L,L]`、标量 `ecore`、`nelec`、`units="Eh"` 和 `layout="adjacent:T(p)=pbar,T(pbar)=-p;chemist-s1"` 的 NumPy 归档。示例训练时移除芯能常数，报告绝对能量时加回一次。`--h2s 4` 和 `--h2s 5` 分别生成畸变 H₂S⁺ 的 3e/8 与 5e/10 输入。使用标量 X2C ROHF 轨道、一体 X2C 的自旋迹和自旋相关余项、裸 Coulomb 排斥。未计入二电子图像变换、自旋轨道屏蔽和动态相关。

## 配对模型

`nqs_torch.models.KramersAdaptedNNBF` 在 $K$ 个开壳 spinor 间共享实参数网络和 $m=(N-1)/2$ 个闭壳 Kramers 对。每个代表态与其时间反演伙伴交错排列，形成 $d=2K$ 个复数列。每组轨道对每列贡献一个行列式。代表态的复系数在伙伴列取共轭。`initialize_holes(noise=0.06)` 依次在前 $m+1$ 个占据对留出不同空穴，要求使用内置骨干且 $R=K\le m+1$。一般初始化允许其他 $R$。

对于五或七电子体系，可在 Ada GPU 上用 `KramersAdaptedNNBF(..., accelerate_cofactors=True)` 启用已有的 complex128 Triton 余子式内核。示例对应 `--accelerate-cofactors`。该开关只影响行列式求导，默认关闭。不支持的形状、确定性模式和高阶变换沿用 PyTorch 路径。

自定义 `orbital_net` 的输入是 `[B,L]` 的实数不变特征。设每对占据为 $(a,b)$，输入为 $(a+b-1,(a-b)\sigma)$，其中 $\sigma$ 取首个单占据的方向符号。返回 `[B,R,L,m+K]` 的复轨道修正，或在末尾增加一维存放实部和虚部。精度和设备须与模型一致。模块需逐行确定性求值，可训练参数为实数。`orbitals` 提供初始轨道偏移，`coefficients` 形状为 `[R,K]`。

`KramersPairedStates(space, representatives, n_pairs=K)` 可以包装 K 个独立代表态或共享的 K 输出网络。要保留节点导数，请实现 `amplitude(x, log_scale=...)`。只有 `forward` 时须显式指定 `forward_returns="amplitude"` 或 `"log"`。仅有对数输出无法提供零点处的原始导数。两种配对模型的 `forward` 返回复对数，精确零点相位为零。`amplitude` 返回乘以 $\exp(-\mathrm{log\_scale})$ 的振幅。尺度使用标量或显式的 `[B,1]`、`[1,d]`、`[B,d]` 轴。

## 测度与目标

```python
from nqs_torch.driver import ExcitedVMC
from nqs_torch.models import KramersAdaptedNNBF
from nqs_torch.objective import NES
from nqs_torch.optimizer import MinSR
from nqs_torch.sampler import QuaternionicMetropolis
from nqs_torch.vqs import MultiState
import torch

# 使用示例中的 3e/8 spinor H，单进程运行
model = KramersAdaptedNNBF(H.space, n_pairs=2, hidden_sizes=(12,), n_orbital_sets=2)
model.initialize_holes()
sampler = QuaternionicMetropolis(
    beta=0.85, row_floor=1e-8, n_chains=48, n_discard=25, n_rethermalize=4
)
state = MultiState(
    H.space,
    model=model,
    sampling=sampler,
    n_samples=240,
    seed=215,
    action_method="systematic",
    action_threshold=0.025,
    action_draws=12,
)
loop = ExcitedVMC(
    H,
    state=state,
    optimizer=torch.optim.SGD(model.parameters(), lr=0.28),
    objective=NES(
        born_estimator="marginal",
        energy_reduction="mean",
        coalesce_rows=True,
        marginal_diagnostics=True,
    ),
    preconditioner=MinSR(diag_shift=0.002, memory_budget_bytes=1 << 30),
)
record = loop.step()
audit = loop.audit_kramers(seed=10420000)
print(audit.values, audit.standard_errors)
```

采样器的 `n_chains` 是**每进程链数**，`n_samples` 是**全局元组数**。每个元组含 K 个有向代表和 K 个伙伴。其对数密度为

$$
\log |\det_{\mathbb C} X_A| + \sum_{a\in A}\log t_a,\qquad
t_a=(\Vert f_x\Vert^2+\delta)^{-\beta}.
$$

$f_x$ 包括物理行 $x$ 的所有列，每个组态对只贡献一次。`beta=0` 为纯体积律，`beta=0.85` 是开发设置。尺度下限 $\delta$ 与行模平方同量纲。若振幅整体乘以 $c$，需将下限同乘 $|c|^2$。`TupleBatch.quaternionic` 保存冻结的测度描述。模型或测度改变后，旧固定批次失效。切换测度时请重新建立状态。使用通用 driver 断点接口，指纹需覆盖积分、日程和种子映射。断点记录采样配置，恢复时会检查代表列的输出约定。

单对采用解析边缘，多对拟合 Tyler 方向。边际估计器对原始物理行和作用同步撤销倾斜，对导数尺度施加对应位移，再重建物理重叠矩阵与投影 Hamiltonian。变分残差保留未经厄米化的投影。每次出现先独立抽弱边，随后才合并导数行。`mirror_pairs=False` 可计算双侧作对照。`action_method="exact"` 只枚举已采中心的连接。原有普通 Born 和 guided 元组保持各自定义。配对体积律要求等根权、按态取均值、固定抽数、保留每次元组出现。精确作用可用计数表示固定批次的重复元组。随机作用需保留每次出现及其权重。用 `coalesce_rows=True` 缩减导数工作量。

**区分两种失败。** 即使模型满秩，某个真子空间饱和也可能令 Tyler 相对尺度无法唯一确定。查看包含率、曲率、条件数、残差和重要权重集中度。整对零点在任意有限下限下体积仍为零，原始导数却可能对力有贡献。用 `sampler.check_support(model, probe_rows)` 拒绝已知缺失对。仅靠已采行无法证明其余位置的支撑。正引导独立提议可以检查遗漏的贡献。库不会自动切换算法或正则化形状矩阵。

## 独立复测

`loop.audit_kramers` 冻结一份模型副本，从新链启动。默认 12 组，每组 **全局** 96 链，热化 40 个 sweep，保留 8 个 sweep。给每个进程和链组预留不重叠的种子，每个进程使用连续两个流分别负责提议和作用。打开 `retain_observations=True` 可保留每进程的原始元组和按已知尺度表示的行量，供重放。原来的 `loop.audit` 仍用于独立物理行测量。

先合并原始样本，再拟合并求解广义 Ritz 问题。记录原始矩阵的厄米与自对偶缺陷，以及施加自对偶约束前的双根差。配对后的谱本身不能证明物理简并。`values` 先给出 K 个双重态能量，再按下三角顺序给出全部能隙，例如 $10,20,21$。每次留一均从其余组重新拟合。非线性统计量应从 `jackknife_values` 逐次计算。`group_values` 用于诊断小批求根偏差。`mixing` 先给出固定拟合时能量和能隙的元组影响量诊断，再给出空间占据诊断。重拟合误差条计入形状波动，未计入模型和 Hamiltonian 近似误差。

### 分开设置形状拟合与 Hamiltonian 作用预算

体积律默认沿用一般复数求解器和单一采样池。在 `QuaternionicMetropolis` 中指定 `shape_solver="self_dual"` 即可启用自对偶求解器。对两对或三对双重态，实无迹厄米自对偶切空间维数为 $2K^2-K-1$。每次 Newton 试探保持形状正定，且只接受矩方程残差下降的步。通过一个完整 Kramers 基元组的真子集检查饱和。配对子空间饱和或数值上不可辨识时明确报错。MinSR 阻尼只用于参数求解。单对情形使用解析边缘，只允许 $x=1$，训练和审计均报告拟合元组数为零。

`fit_multiplier=x` 可取 1、2、4、8、16。每组的 $M$ 个主元组与独立链生成的 $(x-1)M$ 个额外元组共同拟合形状。两池分别全局归一后按 $1/x$ 和 $(x-1)/x$ 混合。相同组态的每次出现都贡献统计质量。只有 $M$ 个主元组参与 Hamiltonian 作用、物理 Ritz 积分和导数计算。对物理行对 $X_a$，主池积分权正比于
$$
\frac{m_i^H}{t_a\ell_a(\widehat G)},\qquad
\ell_a(G)=\tfrac12\operatorname{Tr}(X_aG^{-1}X_a^\dagger).
$$
求导时冻结 $\widehat G$。固定 $M$ 比较完整步耗时。额外样本有机会减少形状噪声，弱边作用仍有独立噪声。启用 `cache_rows=True` 可在一次抽样内复用未变化的代表行。每次开始抽样重新求值初始行，整元组提议重新求值所有槽。请在目标硬件上实测开关效果。

启用边际诊断后，`marginal_max_inclusion` 是主元组包含某个物理行的最大经验概率，重复槽只计一次。当 $K>1$ 时，体积律另报 `marginal_fit_max_inclusion`，覆盖完整拟合池。积分仍保留所有重复出现。

### 独立槽正引导

在上例构造 `MultiState` 前，可将体积律采样器换为下列任一种。

```python
from nqs_torch.sampler import PairPilot, PositivePairMetropolis

chains = dict(n_chains=48, n_discard=25, n_rethermalize=4)
i1 = PositivePairMetropolis(row_offset=0.04, **chains)
qr = PositivePairMetropolis(row_offset=1e-8, **chains)
i2 = PositivePairMetropolis(pilot=PairPilot(samples=512), **chains)
```

每个槽使用对称的费米子跳跃或全局均匀提议，默认全局跳转概率 0.2。允许槽间重复，相邻 sweep 存在相关性。每对两行使用同一个**单槽密度**的倒数。偏移量方案为 $q_a\propto r_a+\eta$，其中 $r_a=\|f_x\|^2$。历史 I1 对 3e/8 分子使用 0.04，对 Hund 模型使用 0.05。`qr` 的小偏移量用于单独对照。整体缩放振幅时，偏移量与 `row_floor` 按振幅模方同比例缩放。

I2 用独立的均匀预抽样估计 $\sum_a t_a X_a^\dagger X_a$。样本数为全局总数。先将迹归一至 $2K$，再向单位阵收缩 5%。引导密度为
$$
\widetilde q_a=t_a\ell_a(G_0)+\epsilon\bar q,\qquad
\bar q=\operatorname{mean}_{\rm pilot}\{t_b\ell_b(G_0)\}.
$$
默认 $\beta=0.85$、$\delta=10^{-8}$。默认 $\epsilon=0.01$ 控制均匀尾部的相对尺度，实际混合比例依赖未知归一化常数。`PairPilot(samples=0)` 使用 $G_0=I$ 和 $\bar q=1$。非空预抽样若全无正质量会报错。训练时每次抽样更新预抽引导。复测时所有组和留一重算共享同一份新引导，误差条以该引导为条件。要计入预抽波动，需用独立种子重做整次复测。不同引导的数据不能直接拼接。正引导跳过 Tyler，要求节点处有可微的原始振幅。极小的正概率仍可能导致混合慢、区间失真。

### 复测与恢复

```python
fit_check = loop.audit_kramers(
    seed=10430000, shape_solver="self_dual", fit_multiplier=2, batch_groups=True
)
independent = loop.audit_kramers(seed=10440000, sampling=i2, batch_groups=True)
print(independent.complete, independent.bias, independent.covariance)
```

上述调用保持示例的体积律训练配置。默认复测为 12 组共 $M=9216$ 个主元组。每次留一同时去掉该组和它的辅助链，重新拟合并求根。`batch_groups=True` 使用独立生成器合批抽取各组，与串行模式的提议流不同。重放时固定后端、进程数和分组方式。预留互不重叠的种子范围，包括翻转第 30 位得到的辅助链种子或翻转第 29 位得到的预抽种子，最低位记为第 0 位。簇重抽使用第 28 位。持久断点包含各训练链和随机数生成器状态。显式调用 `state.warmup_chains(sweeps, seed=...)` 用临时随机流推进链，保留训练的主流、预抽或辅助流。在 CPU 上按种子低 32 位划分互不重叠的范围。清空链也会清空随链保存的辅助流。独立重复应使用不同的复测种子。

先检查 `complete` 再引用误差。必要留一失败时协方差无效。相邻双重态间隙不超过 `degeneracy_gap_tol` 或两倍留一标准误时归为同一簇，暂停报告受影响的单根误差。`diagnostics["cluster_bootstrap"]` 记录整组重抽得到的簇重心、主角（弧度）、投影距离及重拟合失败。增加同样热化长度的组数无法纠正共同的热化偏差。建议比较独立初态、延长热化和第二种复测测度。

```bash
torchrun --standalone --nproc-per-node=2 examples/kramers_marginal_nes.py \
    --input H2S-5-1.npz --no-ed --pilot-init --pairs 3 --steps 5 --audit off \
    --shape-solver self_dual --fit-multiplier 2 --cache-rows --checkpoint step5.h5
torchrun --standalone --nproc-per-node=2 examples/kramers_marginal_nes.py \
    --input H2S-5-1.npz --no-ed --pilot-init --pairs 3 --steps 10 --audit off \
    --shape-solver self_dual --fit-multiplier 2 --cache-rows --resume step5.h5 --checkpoint step10.h5
torchrun --standalone --nproc-per-node=2 examples/kramers_marginal_nes.py \
    --input H2S-5-1.npz --no-ed --pilot-init --pairs 3 --audit-only step10.h5 \
    --shape-solver self_dual --fit-multiplier 2 --cache-rows --audit full \
    --audit-sampler i2 --audit-seed 22050000 --batch-groups --output audit.json
```

`--steps` 指累计已提交步数。恢复时保持训练选项一致。体积律复测可通过 `--audit-shape-solver` 和 `--audit-fit-multiplier` 单独配置。正引导训练用 `--sampler i1`、`qr` 或 `i2` 并省略 Tyler 参数。`--write-input` 和 `--output` 要求新路径。JSON 给出 Eh、mEh 和逆厘米三种单位的化学绝对能量及能隙。标准误、留一谱和簇重心分位数使用基本单位，协方差使用基本单位的平方。常数项只平移绝对能量。JSON 还记录训练日程和按谱量、空间占据排列的 `mixing` 诊断。Hund 模型使用自身单位。
