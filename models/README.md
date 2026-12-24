# models 目录

模型权重体积较大，不纳入 Git。请从项目根目录运行：

```powershell
python scripts/download_models.py
python scripts/download_qwen_gguf.py
```

下载后会得到：

```
models/
├── bge-small-zh-v1.5/             # BGE-small-zh-v1.5 ONNX（约 91 MB）
│   ├── model_optimized.onnx
│   ├── config.json
│   └── tokenizer*.json
├── bge-reranker-base/             # bge-reranker-base ONNX（约 300 MB）
│   ├── onnx/model.onnx
│   ├── sentencepiece.bpe.model
│   └── tokenizer*.json
└── Qwen2.5-7B-Instruct-GGUF/      # Qwen2.5-7B-Instruct Q4_K_M（4.47 GB，两个分片）
    ├── qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
    └── qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf
```

下载脚本使用 ModelScope 的公开镜像。若你的网络访问 Hugging Face 更方便，也可以从 Hugging Face 下载对应的 `Xenova/bge-small-zh-v1.5`、`Xenova/bge-reranker-base` 和 `Qwen/Qwen2.5-7B-Instruct-GGUF` 文件，但需要保持上述文件名/目录布局。
