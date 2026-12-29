# 训练日志与恢复

[English](../logging.md) · [技术文档](README.md)

`VMC`、`ExcitedVMC` 与 `TDVP` 在 `nqs_torch.logging` 中共享统一的 `log` 接口：可直接传入文件路径追加 JSON Lines、传入日志器或回调函数 `(step_record) -> None`，或传入元组同时输出到多个目标：

```python
from nqs_torch.checkpoint import (
    load_checkpoint,
    load_checkpoint_metadata,
    load_model_state,
    save_checkpoint,
)
from nqs_torch.logging import ConsoleLogger, RuntimeLog

history = RuntimeLog()
vmc.run(100, log=(ConsoleLogger(), history, "run.jsonl"), log_every=10)
save_checkpoint(vmc, "state.chk", fingerprint="model-and-integrals-v1")

# 在新进程中重建完全匹配的驱动后恢复续算：
meta = load_checkpoint_metadata("state.chk")
load_checkpoint(vmc, "state.chk", fingerprint="model-and-integrals-v1")
vmc.run(20, log="run.jsonl", log_every=10)
```

## 步数编号、零开销静默步与分布式日志

- **零基 `step` 与已提交 `iteration`。** `VMC` 与 `ExcitedVMC` 用零基 `step` 标记**更新前**的状态：首次运行 100 步记录 `0, 10, ..., 90, 99`（始终包含末步），恢复续算后从 `100` 无缝衔接。`RuntimeLog`（`history.data`）与 JSONL 同时记录已提交更新次数 `iteration`（供回调与 checkpoint 使用）。`TDVP` 按已接受演化端点计数（`10, 20, ...` 及终点时刻，或显式指定的物理时刻 `times=[...]`；若需 $t_0$ 初态观测量请先调用 `driver.measure(observe)`）。
- **零开销非报告步。** 默认情况下驱动不写文件、不打印终端输出；当既未传 `log` 也未传 `callback` 时，`run(n_steps)` 仅在最后一步收集详细阶段耗时、覆盖率与诊断本征解（建议单次调用 `run(n_steps)` 而非循环调用 `run(1)`，手动循环中可传 `step(diagnostics=False)`；数值有限性检查在每一步始终生效）。
- **分布式同步与缓冲 JSONL。** 所有 rank 在 `run()` 入口统一对齐报告步点；仅 rank 0 调用 `log` 输出（记录跨卡最慢 rank 阶段耗时），而 `callback` 在所有传入它的 rank 上执行。非有限标量序列化为 JSON `null`。自定义单进程循环可使用 `with JSONLLogger("run.jsonl", provenance={"seed": 7}) as log:` 并调用 `log.flush()`。

## 原子 HDF5 断点续算

在**所有** rank 上以标识 Hamiltonian、基组、对称扇区与训练协议的 `fingerprint` 字符串同步调用 `save_checkpoint` 与 `load_checkpoint`。精确延续原轨迹要求相同的总进程数与设备类型（仅导入模型权重而不恢复链与 RNG 流请调用 `load_model_state(path)`；分阶段续算前可通过 `load_checkpoint_metadata(path)` 先读取保存的阶段参数）。

Checkpoint 以带 SHA-256 摘要的类型化 HDF5 数据集写出，并在分阶段传输全部完成后通过原子重命名发布。CUDA 上相邻同类型张量通过上限 8 MiB 的锁页主机缓冲区批量搬运，大模型恢复时经由 CPU 状态字典加载以避免在显存中同时驻留两份完整副本。

## 训练能量平台期检查（`tools/check_convergence.py`）

```bash
python tools/check_convergence.py run.jsonl --metric energy_real --window 20 --atol 0.001
```

读取最后 `--window` 条日志记录（含末步）：若所选标量（默认 `energy_real`）的最大值减最小值不超过 `--atol`（单位与该指标一致）则返回退出码 `0`，超出容差或记录数不足返回 `1`，输入无效返回 `2`。由于停滞的马尔可夫链同样可能产生平坦轨迹，宣称物理收敛前请务必核查链混合指标（`sampling_statistics`）与独立抽样能量估计。

---

相关文档：[Variational Monte Carlo](vmc.md) · [激发态与多态 VMC](excited_states.md) · [含时变分原理（TDVP / tVMC）](tdvp.md)

## 训练更新吞吐量

从相同检查点重建一个专供测试的 `VMC` 或 `ExcitedVMC`，在所有进程调用 `benchmark_updates`。
调用会实际推进优化器和采样随机流。请用输入、断点、精度、模型、采样器、优化器和全局工作量
生成同一份任务标识，例如上述配置及文件校验值的哈希。

```python
import json
from nqs_torch.driver import benchmark_updates

report = benchmark_updates(vmc, workload=fingerprint, warmup=3, steps_per_window=10, windows=3)
if rank == 0:
    with open("candidate.json", "x", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False)
```

每个窗口关闭诊断，计时覆盖完整的已提交更新，取各进程最大耗时。计时器仅在窗口边界同步。
首步计入预热，构建模型和恢复断点的时间单独计算。GPU 峰值覆盖预热及测量期，调用会重置
PyTorch 的峰值计数器。CPU 峰值为进程启动以来的最高常驻内存。请独立核对设备型号、时钟、
输入哈希、参数更新和科学误差。若要求稳态速比至少达到 0.98，可执行

```bash
python tools/check_performance.py baseline.json candidate.json --min-speedup 0.98
```

速比为基线窗口耗时中位数除以候选窗口耗时中位数。退出码 0、1、2 分别表示通过、低于阈值、
记录有误或不可比。工具核对任务标识、记录中的硬件与软件栈、计数、重试和受精度回退影响的步数。
请在目标设备上重复实测后再确定阈值。

重复测量时保持同一任务和配置，轮换实际运行顺序。命令中的每一对文件都按基线、候选的顺序传入。
以下示例分别检查各对热运行速比的中位数与总时间速比的中位数。总时间包含一次预热，首步计入预热。
阈值仅作演示。记录了 Triton 包版本时，比较双方的版本应一致。

```bash
python tools/check_performance.py base1.json new1.json --repeat base2.json new2.json \
    --repeat base3.json new3.json --min-speedup 0.98 --min-total-speedup 0.98
```
