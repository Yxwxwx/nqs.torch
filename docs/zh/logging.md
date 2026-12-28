# 训练日志与恢复

[English](../logging.md) · [技术文档](README.md)

`VMC`、`ExcitedVMC` 与 `TDVP` 共用 `nqs_torch.logging` 中的统一 `log` 接口：传入文件路径可按行追加 JSONL，传入日志器或可调用对象 `(step_record) -> None` 可实时消费记录，传入元组则可同时分发至多个输出端：

```python
from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.logging import ConsoleLogger, RuntimeLog

history = RuntimeLog()
vmc.run(100, log=(ConsoleLogger(), history, "run.jsonl"), log_every=10)
save_checkpoint(vmc, "state.chk", fingerprint="model-and-integrals-v1")

# 在新进程续算前，先按相同配置重新构造兼容的 driver：
load_checkpoint(vmc, "state.chk", fingerprint="model-and-integrals-v1")
vmc.run(20, log="run.jsonl", log_every=10)
```

## 步号约定、开销控制与分布式输出

- **从零计数的 `step` 与已提交 `iteration`。** `VMC` 和 `ExcitedVMC` 以从零开始的 `step` 标记**更新前**的状态：上例首次 100 步输出 `0, 10, ..., 90, 99`（始终包含末步），续算后自然从 `100` 接续；`RuntimeLog`（`history.data`）与 JSONL 记录同时保留 `iteration`，表示供回调与 checkpoint 使用的**已提交**更新步数。`TDVP` 则按已接受的演化端点计数（`log_every=10` 输出第 `10, 20, ...` 步与终点，或通过 `times=[...]` 指定物理观测时刻；如需初态 $t_0$ 观测值，请在演化前调用 `driver.measure(observe)`）。
- **非报告步零额外诊断开销。** 各驱动默认静默运行，不打印也不写文件；未提供 `log` 与 `callback` 时，`run(n_steps)` 仅在最后一步收集详细阶段计时、覆盖统计与 Born NES 诊断谱求解（建议单次调用 `run(n_steps)` 而非循环 `run(1)`，手写循环可传 `step(diagnostics=False)`；数值有限性检查在每一步始终生效）。
- **多卡汇总与缓冲 JSONL。** 分布式运行在每次 `run()` 入口统一协商报告步次：仅 rank 0 调用 `log` 输出端（阶段耗时取最慢 rank），独立的 `callback` 则在所有提供它的 rank 上执行。JSONL 将非有限标量编码为 `null`；单进程自定义循环可使用 `with JSONLLogger("run.jsonl", provenance={"seed": 7}) as log:` 并按需调用 `log.flush()` 立即落盘。

## 原子 HDF5 恢复

所有 rank 须同步调用 `save_checkpoint` 与 `load_checkpoint`，并使用可唯一标识物理体系、基底、对称扇区与训练协议的 `fingerprint` 字符串；精确延续随机轨迹需保持相同的进程数（world size）与设备类型（仅调用 `load_model_state` 导入模型权重不会恢复游走链与随机数流）。

Checkpoint 采用带校验信息的强类型 HDF5 数据集，待主机端暂存完成后以原子重命名方式发布。在 CUDA 上，相邻同类型小张量会合并至最多 8 MiB 的锁页主机缓冲区（pinned host buffer）批量传输，大模型则经由 CPU `state_dict` 逐项恢复，避免在显存中产生第二份完整模型副本。

## 检查训练平台期

在仓库根目录运行 `python tools/check_convergence.py run.jsonl --window 20 --atol 0.001`。工具检查最近 20 条日志观测，包含末步。若 `energy_real` 的最大值与最小值之差不超过绝对容差，退出码为 0。波动过大或数据不足返回 1，输入无效返回 2。可用 `--metric` 指定其他标量，容差单位与指标一致。

采样链冻结也可能产生平坦曲线。判断物理收敛还需检查链的移动、组态覆盖和独立能量估计。
