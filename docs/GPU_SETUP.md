# Windows GPU 启用说明

本项目的 CUDA 版用 `llama-cpp-python 0.3.26`（CUDA 12.5 wheel）+ RTX 5070 验证通过。Windows 下光有 NVIDIA 驱动不够：`ggml-cuda.dll` 还需要 CUDA Runtime 的 `cudart64_12.dll` 和 cuBLAS 的 `cublas64_12.dll`。本目录提供一键脚本补齐。

## 前提

- Windows x64、NVIDIA 显卡（驱动可用 `nvidia-smi` 查看）；
- 已创建并激活项目虚拟环境，已安装 `requirements.txt` 的基础依赖；
- 能访问 `developer.download.nvidia.com`（下载约 395 MB）。

## 1. 下载并解压 CUDA 12.5 Runtime

在项目根目录运行：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_cuda_runtime.ps1
```

脚本会下载并校验（SHA256）、解压到 `cuda125/`，最后检查以下三个 DLL 是否存在：

- `cudart64_12.dll`（CUDA Runtime 12.5.82）
- `cublas64_12.dll`、`cublasLt64_12.dll`（cuBLAS 12.5.3.2）

`rag/generation.py` 中的 `register_cuda_runtime_dirs()` 会自动递归查找 `cuda125/` 下的这些 DLL 目录并注册到 Windows DLL 搜索路径，**不需要手动改 PATH**。

## 2. 安装 CUDA 版 llama-cpp-python

在同一个已激活的虚拟环境中：

```powershell
python -m pip install llama-cpp-python==0.3.26 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu125
```

> 这个 wheel 约 500 MB；如果下载慢，可用浏览器/下载工具从同一版本的官方 wheel 索引获取后本地安装。
> 之前装过 CPU 版也没关系，`pip install` 会覆盖它。

验证 CUDA 是否可用：

```powershell
python -c "from rag.generation import register_cuda_runtime_dirs; register_cuda_runtime_dirs(); from llama_cpp import llama_cpp; print('gpu_offload:', bool(llama_cpp.llama_supports_gpu_offload()))"
```

应该看到 `gpu_offload: True`；跑模型时日志里会出现 `found 1 CUDA devices` 和 `offloaded 29/29 layers to GPU`。

## 3. 运行与注意事项

```powershell
python ask.py "《大学》开篇提出的三纲领是什么？"
```

- 默认会自动检测：有 CUDA 支持时 `n_gpu_layers=-1`（尽量把所有层放 GPU），否则 CPU。
- 每个**新进程**的第一次生成会有约 40 秒的 CUDA 初始化/warm-up；同一进程内的后续请求约 2–3 秒/题。
- 50 题评测因此最好用 GPU （约 150 秒，CPU 约 953 秒）；单条 `ask.py` demo 如果不想等 warm-up，可以临时用 CPU。
- 强制 CPU：`$env:RAG_GPU_LAYERS = "0"`。
- 如果 GPU 版出问题，可回退 CPU wheel：
  ```powershell
  python -m pip install --force-reinstall --no-deps llama-cpp-python==0.3.38 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
  ```

下载链接和校验值：

| 文件 | SHA256 |
|---|---|
| `cuda_cudart-windows-x86_64-12.5.82-archive.zip` | `079dd4349ee536a80308bfeb745a75b729d3957a430dd1cd0051bbd26fe4007e` |
| `libcublas-windows-x86_64-12.5.3.2-archive.zip` | `d3628039eb3d39ba9fe6a5350447b10483dd13d5973b5e4cde1d3e917d457d01` |
