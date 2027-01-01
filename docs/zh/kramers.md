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
