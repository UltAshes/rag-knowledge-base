# 古籍与传统文化 RAG 知识库问答

一个可本地运行的 RAG 问答项目：以 46 篇维基百科条目和维基文库原文为资料，先用 **BM25 + BGE 向量检索 + RRF + Reranker** 找证据，再用 **Qwen2.5-7B-Instruct Q4_K_M** 生成带引用编号的答案；资料不足时明确拒答。项目包含清洗后的语料、向量索引、50 条带证据的评测题和可复现的评测结果。

- [评测报告](reports/EVALUATION.md)：检索/生成对比、失败分析与迭代记录
- [GPU 启用说明（Windows）](docs/GPU_SETUP.md)

## 结果速览

### 检索（42 条可答题，文档级，Top5）

| 方法 | Hit@1 | doc_recall@5 | Top5 含证据句 | 平均延迟 |
|---|---:|---:|---:|---:|
| BM25（字符 bigram + 标题加权） | 97.6% | 96.0% | 90.5% | ~0.002s |
| Dense（BGE-small-zh-v1.5，512 维） | 95.2% | 96.0% | 95.2% | 0.02s |
| Hybrid：BM25 + Dense → RRF | 97.6% | 96.8% | 90.5% | 0.002s |
| **Hybrid + bge-reranker-base** | **100%** | **100%** | **100%** | **1.64s** |

### 生成（50 条题，最终 GPU 配置）

- 可答 42 条：**41 条关键词正确且引用编号合法（97.6%）**
- 无答案 8 条：**8/8 正确拒答且不引用来源**
- 50 题端到端总耗时 **150.6 秒**：新进程首题约 41 秒（CUDA 初始化/warm-up），之后约 **2.24 秒/题**（全 50 题均值 3.01 秒）；CPU 对照均值 19.06 秒/题。
- 唯一失败：E42「《诗经》是否收录《离骚》」（需要否定推断 + 跨文档）
- 说明：关键词/引用检查是自动代理指标，不等同于语义忠实度（见评测报告中的 E25 讨论）

> 评测集与语料同源，是项目自建的小规模评测，结果仅用于项目内比较与迭代，不代表泛化能力。

## 系统架构

```
46 篇资料
  → 清洗（去校注/异文/附录）→ 535 chunks（500 字，80 overlap）
  → 两路召回：
        BM25（中文字符 bigram，标题加权） ┐
        BGE-small-zh-v1.5 embedding ─────┤
  → RRF 融合 Top30 → bge-reranker-base → Top5
  → Qwen2.5-7B-Instruct Q4_K_M → 带 [n] 引用的答案 / 资料不足拒答
  → 评测：Hit@k、MRR、doc_recall、关键词、引用合法性、拒答
```

- **切块**：按段落累积，目标 500 字、重叠 80 字；535 个 chunk，中位 435 字。
- **BM25**：中文字符 bigram，k1=1.5，b=0.75，标题重复 4 次加权。
- **Dense**：BGE-small-zh-v1.5，512 维、L2 归一化、cosine；用 numpy 直接做内积（535 条数据无需向量库）。
- **Hybrid**：两路各取 Top40 → RRF（k=60）→ Top30 候选。
- **Rerank**：bge-reranker-base（ONNX 量化）对 30 个候选打分 → 取 Top5；生成时用 Top3（问题里出现 ≥2 个《书名》时自动扩到 Top5）。
- **生成**：本地 llama.cpp 推理，Qwen2.5-7B-Instruct Q4_K_M GGUF，贪心解码（`temperature=0`），`max_new_tokens=160`。
- **引用**：从回答中解析 `[n]`，检查编号范围以及被引用 chunk 是否能支撑关键词；无答案题不要求强行给引用。

## 目录

```
rag/                   核心代码：检索（BM25/Dense/RRF/Rerank）与生成
clean_corpus/          清洗后的最终语料（46 篇 documents、535 个 chunks）
artifacts/             BGE 向量索引（535×512）+ 对齐文件
eval/                  50 条正式评测题 + 评分规则说明 + 结果
models/                模型下载目录（模型权重不进 Git，见 models/README.md）
scripts/               下载模型、安装 CUDA Runtime 的脚本
reports/EVALUATION.md  完整评测报告
docs/                  GPU 启用说明
ask.py                 命令行问答 demo
build_index.py         重建 embedding 索引
evaluate_retrieval.py  4 种检索策略对比
evaluate_answers.py    端到端生成评测
```

## 快速开始

环境：Python 3.12（在 Windows 11 + RTX 5070 上验证；Linux 上同样可以用 CPU 运行，需要自行安装对应平台的 `llama-cpp-python`）。仓库不包含模型权重和虚拟环境。

```powershell
# 1) 创建环境并安装基础依赖
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 2) 单独安装 llama-cpp-python（按平台选择一个）
# CPU（Windows）：
python -m pip install llama-cpp-python==0.3.38 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
# GPU（Windows + CUDA 12.5，Python 3.12）：
python -m pip install llama-cpp-python==0.3.26 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu125

# 3) 下载模型（约 4.8GB：BGE 两个模型 + Qwen GGUF）
python scripts/download_models.py
python scripts/download_qwen_gguf.py

# 4) 运行问答
python ask.py "《大学》开篇提出的三纲领是什么？"
python ask.py "《大学》开篇提出的三纲领是什么？" --show-context
```

GPU 在 Windows 下还需要 CUDA 12.5 Runtime：先运行 `powershell -ExecutionPolicy Bypass -File scripts/setup_cuda_runtime.ps1`，再按 [docs/GPU_SETUP.md](docs/GPU_SETUP.md) 安装 CUDA 版 llama-cpp-python 并验证。默认会自动检测 GPU；设置 `RAG_GPU_LAYERS=0` 可强制 CPU。

其他入口：

```powershell
python build_index.py          # 重新计算 535 个 chunk 的 embedding
python evaluate_retrieval.py   # 重跑 4 种检索策略
python evaluate_answers.py --llm llama --label qwen25_7b_q4km_cuda_v2 --top-k 3 --adaptive-topk --max-new-tokens 160
```

> GPU 首次生成请求会有约 40 秒 CUDA warm-up；单条 CLI 每次都会重新付这个代价，批量评测/连续服务才划算（50 题总耗时 150.6 秒，而 CPU 为 952.9 秒）。

## 数据来源

46 篇资料来自中文维基百科（26 篇条目）与中文维基文库（20 篇原文），保留原始来源 URL；元数据在 `clean_corpus/documents.jsonl` 中。清洗与切块规则见 `clean_corpus/README.md`。维基百科内容遵循 CC BY-SA 4.0，维基文库原文/整理内容的许可请以各自来源页面为准，详见 [NOTICE.md](NOTICE.md)。

## 已知限制

- 50 条评测集是自建、小规模、与语料同源；不能当作第三方基准的泛化结论。
- 自动评分主要基于关键词组和引用规则，不能完全代替人工正确性/忠实度评估；存在答案正确但附加了资料外解释的情况。
- 目前没有查询改写、多轮对话、流式输出、Web UI 和服务化压测。
- 模型权重和 CUDA/虚拟环境不随仓库分发。

更完整的分析、失败案例与迭代过程见 [reports/EVALUATION.md](reports/EVALUATION.md)。
