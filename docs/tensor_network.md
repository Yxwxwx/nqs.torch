# 张量网络波函数

在项目环境安装可选依赖后，可以用 quimb 构造物理张量网络，用 PyTorch 保存其变分参数。局域组态仍采用 Hamiltonian 的站点顺序和局域整数基。

```bash
uv sync --locked --extra tensor-network
```

锁文件使用 quimb 1.16.0、cotengra 0.8.4、symmray 0.5.0 和 autoray 0.11.0。基础安装可以直接使用已有的神经波函数。block2 仅用于外部 DMRG 初态与参考数据。[quimb 的 PyTorch 接口](https://quimb.readthedocs.io/en/latest/examples/ex_quimb_within_torch.html) · [symmray 的块布局](https://symmray.readthedocs.io/en/latest/block_layout.html)
