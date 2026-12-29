# 独立能量测量

[English](../audit.md) · [技术文档](README.md) · [可运行示例](../../examples/marginal_nes.py)

在 [VMC](vmc.md) 或 [ExcitedVMC](excited_states.md) 提交参数更新后，所有进程一起调用 `audit`。驱动复制波函数并切到求值模式，用新物理样本测量当前参数。训练链、梯度和优化器状态保持不变。训练日志中的能量对应更新前的参数。

```python
from nqs_torch.sampler import GuidedMixture

report = vmc.audit(
    sampling=GuidedMixture(n_chains=64, n_discard=128),
    n_samples=8192,
    seed=51973,
    measure_spin=True,
)
print(report.seed, report.values, report.half_widths, report.issues)
print(report.estimate.spin_squared, report.mixing)
```

仅在自旋空间兼容时开启 `measure_spin`。也可以直接调用 `nqs_torch.estimator.audit_subspace(H, states=model, ...)`，传入单个模块、模块序列或多态模型。所有进程使用同一 `parallel` 组。默认用新的 `GuidedMixture` 抽取全局 2048 行。建议全局样本数能被总链数整除。显式种子应与训练的各条随机流错开，省略时自动生成并记录。重放还需相同输入、模型参数、进程划分和测量选项。

分布式测量时，各进程应使用相同的采样方式、全局样本数、种子、算符作用与统计设置、参照和观测量名称。样本数和种子也可在所有进程同时省略。观测量字典的插入顺序可以不同。各进程要确保同名观测量对应相同的物理算符。库会核对名称和设置，模型与算符本身无需跨进程复制。

## 读懂结果

- `estimate` 含物理 Ritz 解、方差和选定观测量。三态时 `values` 依次为 $E_0,E_1,E_2, E_1-E_0, E_2-E_0, E_2-E_1$，单位随 Hamiltonian。`gaps` 给出后三项。各根按能量升序排列。
- `root_covariance` 给出各根能量的分块 jackknife 协方差。每次留一重算谱和全部能隙。`half_widths` 对所有根和能隙做 Bonferroni 校正，给出双侧 Student 区间半宽，默认联合置信水平 95%。近似区间依赖样本有代表性、分块相互独立等假设，未计入训练波动、系统偏差和参考值自身的误差。
- `mixing` 按根给出实部能量影响函数的有效样本量，条件允许时给出经典分裂 R̂。`estimate.sampling_diagnostics` 含重要性权重、前后半段差异、退秩及单块方差占比。静止链、历史不足、分裂 R̂ 超过 `max_r_hat`（默认 1.05）等会阻止达标判断。诊断正常也无法保证抽遍了有效支持集。
- 提供升序的 `reference_energies` 和同单位的绝对阈值 `tolerance` 可一次检查所有项。诊断有效且每项绝对误差加半宽均在阈值内时，`within_tolerance` 为 `True`。诊断有效且任一绝对误差减半宽超过阈值时为 `False`。其余情况含证据不足均为 `None`。请查看 `issues`，将参考值与调参隔离。
- 提供 `reference_states` 后，在同一批物理行上重算参照态的谱。`tracking.assignment` 通过最大化总重叠模方把参照根映射到当前根。近简并时用 `tracking.cluster_cosines` 判断对应子空间。抽样测度应覆盖参照态的支持集。

## 重放物理观测

小体系可用 `sampling=ExactSum()`，省略 `n_samples`。完整枚举并精确作用时，抽样半宽为零。枚举时若使用随机算符作用，仍需独立估计误差。传入已有 `MeasureBatch` 时会标记 `source="provided"`，样本独立性由调用者保证。链编号要全局唯一，每条链放在同一进程，保留整数抽样时刻和未合并的原始记录。

设置 `retain_observations=True` 可在 `estimate.observations` 中保留当前进程的样本、积分权重、缩放后的振幅和算符作用，抽弱边时还保留第二份独立作用。各进程应分别保存。这些张量会占用模型所在设备的内存。只需矩阵元时可直接调用 `estimate_subspace`。
