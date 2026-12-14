# 训练日志与恢复

[English](../logging.md) · [技术文档](README.md)

VMC、ExcitedVMC 和 TDVP 共用 `log` 接口。传入路径即可按行追加 JSON，传入 callable 可接收完成的 step 记录。用元组同时输出到多个位置。

```python
from nqs_torch.checkpoint import load_checkpoint, save_checkpoint
from nqs_torch.logging import ConsoleLogger, RuntimeLog

history = RuntimeLog()
vmc.run(100, log=(ConsoleLogger(), history, "run.jsonl"), log_every=10)
save_checkpoint(vmc, "state.chk", fingerprint="model-and-integrals-v1")

# 在新进程中恢复前，先重新构造兼容的 driver。
load_checkpoint(vmc, "state.chk", fingerprint="model-and-integrals-v1")
vmc.run(20, log="run.jsonl", log_every=10)
```

上例从零开始时，VMC 在第 1、11、21 等步和最后一步输出。能量对应**更新前**的采样状态，checkpoint 保存**更新后**的参数。TDVP 输出已接受的端点，支持指定观测时刻。[自定义 VMC 示例](../../examples/custom_vmc.py)展示了完整运行过程。

只有 rank 0 调用日志输出器。分布式写文件时直接传路径。独立的 `callback` 仍在提供它的各个 rank 上执行。阶段计时取最慢 rank。输出可能触发设备同步，非报告步会跳过详细计时、覆盖统计和 Born NES 诊断谱求解，保留数值有效性检查。

`history.data` 保存标量记录。JSON 用 `null` 表示非有限值。单进程可从 `nqs_torch.logging` 导入 `JSONLLogger`，用 `with JSONLLogger("run.jsonl", provenance={"seed": 7}) as log:` 缓冲写盘，调用 `log.flush()` 可立即刷新。数组与自定义序列化请使用 callback。

## HDF5 恢复

所有 rank 都要调用保存与恢复接口。fingerprint 应能识别物理模型、基底、输入与训练协议。精确续算应保持原有 rank 布局。单独载入模型权重不会恢复 walkers 和随机流。

Checkpoint 保留数据类型、校验和原子发布。相邻的同类型 CUDA 张量可以合并到最多 8 MiB 的 pinned host buffer 中传输。恢复小模型时也可合并传输。大模型通过 CPU state dictionary 逐项恢复，避免在显存中复制整个模型。写盘前等待暂存完成。即使系统提供 cuFile，这条 HDF5 路径仍使用主机内存。
