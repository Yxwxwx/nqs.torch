# 后端迁移与 MUSA 实机验证

## 在 MUSA 镜像安装

S4000 的已测环境是 MP22、SDK 5.2、Python 3.10.12、PyTorch 2.11.0.post1、torch_musa 2.11.0.post1+b431668 和 Triton-MUSA 3.2.0。保留镜像内配对的三个计算包。在开发机构建项目 wheel，将它与 CPython 3.10 的 h5py 3.12.1 wheel 放在同一个目录。以下命令从项目根目录运行。开发机的 NVIDIA 环境继续使用仓库的 uv.lock。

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

作用域只在调用线程内生效。SDK 5.2 的 FP64 二维矩阵乘可用，部分矩阵向量、批量和逐元素入口会报错或丢失精度。后端用设备上的 muBLAS 和 PyTorch 多张量算子完成这些运算。原镜像的 `eigh`、`svd` 会将矩阵送回主机；nqs 的参考路径在设备上做 Hermitian Jacobi 和单边 Jacobi 分解。分子扇区、积分次序与用户波函数的接口沿用公共契约。[torch_musa 上游源码](https://github.com/MooreThreads/torch_musa)

## 怎样接入下一种计算卡

1. **登记运行时与精度。** 单独固定供应商的解释器、PyTorch、编译器和通信库。在两张物理卡分别检验低位、复相位、符号位、非默认流及设备索引。用独立 CPU 参考检查算术、矩阵乘、分解、梯度和非连续张量。标明失败的具体操作及输入形状。用设备 profiler 查看 DtoH/HtoD 的字节数；矩阵往返主机时，返回张量仍可能标为加速卡。
2. **打通同设备参考。** 在 `_backend.py` 处理显式设备注册、显存、当前流和 RNG。Hamiltonian、用户模型和估计器共用既有张量接口。用独立 Fock 矩阵检查 `H[x,y]`、局域能与真实 ED 残差；分子模式荷与模式对等价类沿用 host 构造的表。
3. **逐算子打开加速。** 在封闭的样例上直接调用 Triton 或原生入口，检查边界、奇异矩阵、无效槽、设备和当前流。比较同一张卡、相同输入和精度下的稳态时间及显存，再在 `_dispatch.py` 设置适用范围。记录冷编译时间。用另一种尺寸复核阈值。
4. **验证多卡所有权。** 每个进程绑定 `LOCAL_RANK`，先检查不等长与空分片通信，再用相同全局输入检查谱、能量、梯度、MinSR 更新及逐 rank 的 checkpoint 恢复。分别测固定总样本和固定每卡样本的最慢 rank 时间。

MP22 的物理 warp 是 128 lane。基础向量加法成功只覆盖该入口。SDK 5.2 上，普通 FP64 矩阵乘的二维、矩阵向量和批量入口有不同的实现；普通 FP64 `exp` 与 PyTorch 的多张量入口也可能走不同内核。验收记录应注明调用入口、dtype、布局、真实设备和误差。
