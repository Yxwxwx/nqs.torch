# 后端迁移与 MUSA 实机验证

## 在 MUSA 镜像安装

S4000 的已测环境是 MP22、SDK 5.2、Python 3.10.12、PyTorch 2.11.0.post1、torch_musa 2.11.0.post1+b431668 和 Triton-MUSA 3.2.0。保留镜像内配对的三个计算包。在开发机用 `uv build --wheel` 构建项目 wheel，将它与 CPython 3.10 的 h5py 3.12.1 wheel 放在同一个目录。以下命令从项目根目录运行。开发机的 NVIDIA 环境继续使用仓库的 uv.lock。

```bash
python3 -m venv --system-site-packages --without-pip .venv-musa
p="$PWD/.venv-musa/bin/python"
"$p" -m pip install --no-index --find-links "${WHEELHOUSE:?}" \
    -c tools/musa-constraints.txt "$WHEELHOUSE"/nqs_torch-*.whl
"$p" tools/check_musa.py --device 0
"$p" tools/check_musa.py --device 1
"$p" -m torch.distributed.run --standalone --nproc_per_node=2 tools/check_musa.py --distributed
```

检查工具在被调用时初始化设备。单卡检查会核对 Triton 的实际目标与 FP64、complex128 的低位。双卡检查将每个进程绑定到对应设备，验证 MCCL 的 FP64 和 int64 求和。科学计算应保持供应商的双精度降级开关 `TORCH_USE_MUSA_DOUBLE_CAST` 关闭。

## 运行分子计算

已有的 Hamiltonian 和 PyTorch 波函数可以直接传给局域能和 ED。库按输入设备启用双精度张量运算。单独运行用户波函数的前向和反向时，可以把它们放进同一个作用域。

```python
from nqs_torch import device_scope, local_energy

x = x.to("musa:0")
model = model.to(x.device)
energy = local_energy(H, model, x, execution="torch")
roots = H.diagonalize(k=1, device=x.device, representation="csr")

with device_scope(x.device):
    log_psi = model(x)
    log_psi.real.sum().backward()
```

作用域只在调用线程内生效。SDK 5.2 的 FP64 二维矩阵乘可用，部分矩阵向量、批量和逐元素入口会报错或丢失精度。后端用设备上的 muBLAS 和 PyTorch 多张量算子完成这些运算。切回默认流时，后端显式绑定 SDK 的 `musaStreamLegacy`，保证矩阵乘和分解随调用方的流执行。原镜像的 `eigh`、`svd` 会将矩阵送回主机，nqs 的参考路径在设备上做 Hermitian Jacobi 和单边 Jacobi 分解。分子扇区、积分次序与用户波函数的接口沿用公共契约。[torch_musa 上游源码](https://github.com/MooreThreads/torch_musa)

## 加速算子与双卡

`execution="auto"` 在已验证的布局上选择 Triton。MP22 的物理 warp 有 128 个 lane。紧凑分子行使用同一套 Slater–Condon 规则和 mode/pair 荷表；整数位串跨越 64 位时保留两个字。需要加速大量行列式或占据去重时，用镜像自带的 mcc 和 muBLAS 显式构建一次扩展，在计算进程中加载。

```bash
"$p" -m nqs_torch._native.build --backend musa "$PWD/nqs_musa_ops.so"
```

```python
import torch

torch.ops.load_library("/path/to/nqs_musa_ops.so")
```

用户模型调用 `nqs_torch.linalg.slogdet` 即可复用已加载的批量 LU。MP22 上，1–32 阶和至少 16 个矩阵的 33–128 阶推理批次使用该入口。浮点奇异与极小主元会用原矩阵在设备上复核。eager 下梯度和函数变换使用 PyTorch。要编译 `slogdet`，在 `device_scope` 外调用 `torch.compile(slogdet, fullgraph=True)`；供应商 Dynamo 会在外层自定义 dispatch mode 下保留 eager。已核对独立 Inductor 图里的复相位、极小主元和一阶梯度。校验局域能时固定模型、积分和一批组态，比较每个样本的复数值；测性能时把行生成、波函数与归约放在同一个计时区间。

```bash
"$p" -m torch.distributed.run --standalone --nproc_per_node=2 \
    examples/distributed_ed.py --device musa --sites 8 --roots 2
```

每个进程将设备设为自己的 `LOCAL_RANK`，由 PyTorch 选择 MCCL。SDK 5.2 镜像的 MCCL 在空消息和 FP64 MAX 上有已复现的限制。`SampleParallel` 在发送空分片时交换一个占位元素，接收后恢复原长度；对 FP64 最大值收集各 rank 的诊断量并在卡上求最大值。通信性能按最慢 rank 计时，拓扑以 `mthreads-gmi topo -m` 为准。

## 怎样接入下一种计算卡

1. **登记运行时与精度。** 单独固定供应商的解释器、PyTorch、编译器和通信库。在两张物理卡分别检验低位、复相位、符号位、非默认流及设备索引。用独立 CPU 参考检查算术、矩阵乘、分解、梯度和非连续张量。标明失败的具体操作及输入形状。用设备 profiler 查看 DtoH/HtoD 的字节数；矩阵往返主机时，返回张量仍可能标为加速卡。
2. **打通同设备参考。** 在 `_backend.py` 处理显式设备注册、显存、当前流和 RNG。Hamiltonian、用户模型和估计器共用既有张量接口。用独立 Fock 矩阵检查 `H[x,y]`、局域能与真实 ED 残差；分子模式荷与模式对等价类沿用 host 构造的表。
3. **逐算子打开加速。** 在封闭的样例上直接调用 Triton 或原生入口，检查边界、奇异矩阵、无效槽、设备和当前流。比较同一张卡、相同输入和精度下的稳态时间及显存，再在 `_dispatch.py` 设置适用范围。记录冷编译时间。用另一种尺寸复核阈值。
4. **验证多卡所有权。** 每个进程绑定 `LOCAL_RANK`，先检查不等长与空分片通信，再用相同全局输入检查谱、能量、梯度、MinSR 更新及逐 rank 的 checkpoint 恢复。分别测固定总样本和固定每卡样本的最慢 rank 时间。

项目通过 `TensorNetworkWavefunction` 接入 quimb 张量网络，含对称性的稀疏费米网络使用 symmray。项目声明的 quimb 和 symmray 版本要求 Python 3.11 或更高，这套正式接口在当前 S4000 的 Python 3.10 镜像上尚未验证。本轮用一个独立的 PyTorch MPS 探针验证了通用波函数接口的双卡训练和 HDF5 重启。[正式张量网络接口](tensor_network.md)
