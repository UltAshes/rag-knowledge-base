# 古籍与传统文化 RAG 知识库问答

一个可本地运行的 RAG 问答项目：以 46 篇维基百科条目和维基文库原文为资料，先用 **BM25 + BGE 向量检索 + RRF + Reranker** 找证据，再用 **Qwen2.5-7B-Instruct Q4_K_M** 生成带引用编号的答案；资料不足时明确拒答。项目包含清洗后的语料、向量索引、50 条带证据的评测题和一份供人工判断答案的评审表。

- [检索指标说明](reports/EVALUATION.md)
- [GPU 启用说明（Windows）](docs/GPU_SETUP.md)
- 人工评审表：`eval/results/manual_review_50.xlsx`

## 检索结果（42 条可答题，文档级，Top5）

| 方法 | Hit@1 | doc_recall@5 | Top5 含证据句 | 平均延迟 |
|---|---:|---:|---:|---:|
| BM25（字符 bigram + 标题加权） | 97.6% | 96.0% | 90.5% | ~0.002s |
| Dense（BGE-small-zh-v1.5，512 维） | 95.2% | 96.0% | 95.2% | 0.02s |
| Hybrid：BM25 + Dense → RRF | 97.6% | 96.8% | 90.5% | 0.002s |
| **Hybrid + bge-reranker-base** | **100%** | **100%** | **100%** | **1.64s** |

> 这里的指标只评价**检索**：有没有找到期望文档/证据句。它不判断模型生成的自然语言答案是否正确。

## 人工评审（不做自动打分）

50 条题的回答全部由本地 Qwen2.5-7B-Instruct 生成，写入：

```text
eval/results/manual_review_50.xlsx
```

这个 Excel 里有三张表：

- **评审表**：题号、题型、难度、是否可答、问题、参考答案、模型回答、引用编号、引用来源、参考证据摘录、题目说明，最后三列留空：**人工判断**、**引用是否支持**、**备注**；
- **检索上下文**：模型当时看到的全部 chunk 全文、重排分数、是否被答案引用；
- **填写说明**：判分选项和填写方式。

“人工判断”下拉选项：正确 / 部分正确 / 错误 / 合理拒答。项目**不自动判断回答正确与否**，由人工查看参考答案、引用来源和检索上下文后填写。

原始生成记录（JSONL）在 `eval/results/answers_gpu_50.jsonl`，包含每一题的答案、引用、来源、检索 chunk 等。

## 系统架构

```
46 篇资料
  → 清洗（去校注/异文/附录）→ 535 chunks（目标 500 字，重叠上限 80 字）
  → 两路召回：
        BM25（中文字符 bigram，标题加权） ┐
        BGE-small-zh-v1.5 embedding ─────┤
  → RRF 融合 Top30 → bge-reranker-base → Top5
  → Qwen2.5-7B-Instruct Q4_K_M → 带 [n] 引用的答案 / 资料不足拒答
  → 人工评审表
```

- **BM25**：中文字符 bigram，k1=1.5，b=0.75，标题重复 4 次加权。
- **Dense**：BGE-small-zh-v1.5，512 维、L2 归一化、cosine；用 numpy 直接做内积（535 条数据无需向量库）。
- **Hybrid**：两路各取 Top40 → RRF（k=60）→ Top30 候选。
- **Rerank**：bge-reranker-base（ONNX 量化）对 30 个候选打分 → 取 Top5；生成时用 Top3（问题里出现 ≥2 个《书名》时自动扩到 Top5）。
- **生成**：本地 llama.cpp 推理，Qwen2.5-7B-Instruct Q4_K_M GGUF，贪心解码（`temperature=0`），`max_new_tokens=160`。

## 目录

```
rag/                   核心代码：检索（BM25/Dense/RRF/Rerank）与生成
clean_corpus/          清洗后的最终语料（46 篇 documents、535 个 chunks）
artifacts/             BGE 向量索引（535×512）+ 对齐文件
eval/                  50 条正式评测题 + 字段说明 + 结果
models/                模型下载目录（模型权重不进 Git，见 models/README.md）
scripts/               下载模型、安装 CUDA Runtime 的脚本
reports/EVALUATION.md  检索指标说明
docs/                  GPU 启用说明
ask.py                 命令行问答 demo
build_index.py         重建 embedding 索引
evaluate_retrieval.py  4 种检索策略对比
generate_manual_review.py  生成 50 题答案并导出人工评审 Excel
```

## 快速开始

环境：Python 3.12（在 Windows 11 + RTX 5070 上验证）。仓库不包含模型权重和虚拟环境。

```powershell
# 1) 创建环境并安装基础依赖
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 2) 单独安装 GPU 版 llama-cpp-python（Windows + CUDA 12.5，Python 3.12）
python -m pip install llama-cpp-python==0.3.26 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu125

# 3) 下载模型（约 4.8GB：BGE 两个模型 + Qwen GGUF）
python scripts/download_models.py
python scripts/download_qwen_gguf.py

# 4) 运行问答
python ask.py "《大学》开篇提出的三纲领是什么？"
python ask.py "《大学》开篇提出的三纲领是什么？" --show-context
```

GPU 在 Windows 下还需要 CUDA 12.5 Runtime：先运行 `powershell -ExecutionPolicy Bypass -File scripts/setup_cuda_runtime.ps1`，再按 [docs/GPU_SETUP.md](docs/GPU_SETUP.md) 安装 CUDA 版 llama-cpp-python 并验证。

其他入口：

```powershell
python build_index.py          # 重新计算 535 个 chunk 的 embedding
python evaluate_retrieval.py   # 重跑 4 种检索策略
python generate_manual_review.py  # 生成 50 题答案并刷新人工评审 Excel
python generate_manual_review.py --refresh  # 忽略已有答案，重新生成全部 50 题
python generate_manual_review.py --limit 3  # 只跑前 3 条（调试）
```

> GPU 首次生成请求会有约 40 秒 CUDA warm-up；单条 CLI 每次都会重新付这个代价，批量生成/连续服务才划算（50 题总耗时 150.6 秒）。

## 数据来源

46 篇资料来自中文维基百科（26 篇条目）与中文维基文库（20 篇原文），保留原始来源 URL；元数据在 `clean_corpus/documents.jsonl` 中。清洗与切块规则见 `clean_corpus/README.md`。维基百科内容遵循 CC BY-SA 4.0，维基文库原文/整理内容的许可请以各自来源页面为准，详见 [NOTICE.md](NOTICE.md)。

## 已知限制

- 50 条评测集是自建、小规模、与语料同源；不是第三方基准。
- 答案正确性需要人工评审；人工判断也有主观性，建议结合引用来源和检索上下文。
- 目前没有查询改写、多轮对话、流式输出、Web UI 和服务化压测。
- 模型权重和 CUDA/虚拟环境不随仓库分发。

更完整的检索指标定义见 [reports/EVALUATION.md](reports/EVALUATION.md)。
