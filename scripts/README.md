# scripts

- `download_models.py`：下载 BGE-small-zh-v1.5 embedding 与 bge-reranker-base reranker 的 ONNX 文件到 `models/`。
- `download_qwen_gguf.py`：下载 Qwen2.5-7B-Instruct Q4_K_M GGUF 两个分片到 `models/Qwen2.5-7B-Instruct-GGUF/`。
- `setup_cuda_runtime.ps1`：Windows 下下载并解压 NVIDIA CUDA 12.5 Runtime 与 cuBLAS，供 CUDA 版 `llama-cpp-python` 使用。

下载脚本都按“脚本所在目录的上一级 = 项目根目录”定位文件，因此请保持仓库目录结构。
