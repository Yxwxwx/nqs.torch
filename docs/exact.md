# 稀疏精确对角化

先按[自定义 Hamiltonian](hamiltonian.md)定义物理算符和目标扇区。

## 求解接口

`H.index` 按声明的局域态编号提供字典序 `dimension / rank / unrank / iter_chunks`。本征矢按列返回，可用相同索引恢复组态。`H.to_scipy_csr()` 分块装配，`H.as_linear_operator()` 提供 CPU 的 `matvec` 和 `matmat`。`H.diagonalize(...)` 委派给 `exact.diagonalize(H,...)`。

- `representation` 接受 `csr`、`matrix_free`、`auto`、`dense`。`auto` 同时预算存储和 Krylov 工作区，结果附选择原因。小空间全谱须显式请求 `dense`，默认上限 `dense_max_dimension=256`。
- `which="SA"` 求最低代数根。`k`、`tol`、`maxiter`、`seed`、`device` 和 `memory_budget_bytes` 可配置。返回真残差、正交误差、求解器及可用计数。未收敛抛出带 `result` 的 `ConvergenceError`。
- CPU 稀疏求解用 SciPy ARPACK。加速卡上的 CSR 通过 PyTorch 稀疏乘法应用，matrix-free 直接应用算符，多根求解使用重启的 block Rayleigh–Ritz。稀疏路径的稠密分解限于投影空间。

## 设备与后端

模型定义和 `H.connections` 的行格式独立于设备。传入 PyTorch 设备上的组态即可查询本机行。对可运行通用张量算子的加速卡，可以这样调用 ED。

```python
rows = H.connections(x, execution="torch")
result = H.diagonalize(k=3, device=x.device, representation="matrix_free", execution="torch")
```

`execution="auto"` 会为实测适用的 NVIDIA 模型和形状启用专用路径。`execution="torch"` 使用通用 PyTorch 张量路径和标准稀疏乘法，便于跨设备对拍。ED 保留 FP64/complex128 精度契约。其他设备需要由其 PyTorch 运行时提供相应精度、索引、归约和线性代数算子。

算子派发策略由 `_dispatch.py` 管理，二态扇区的 Triton 矩阵应用实现在 `_kernels/triton/exact/`。

仓库的 `uv.lock` 继续锁定集群的 CUDA 环境。发布 wheel 可安装到已有的兼容 PyTorch 环境，基础依赖不指定 CUDA build，Triton 随可选的 `nvidia` extra 提供。已验证纯 CPU wheel 环境与 4090 D；ROCm、TPU、昇腾和摩尔线程仍需在对应硬件上验收。ROCm 版 PyTorch 也使用 `cuda:0` 设备名，运行时用 HIP build 信息区分。 [PyTorch HIP 文档](https://docs.pytorch.org/docs/main/notes/hip.html)
