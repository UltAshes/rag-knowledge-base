# 古籍与传统文化 RAG 知识库问答

一个可本地运行的 RAG 问答项目：以 46 篇维基百科条目和维基文库原文为资料，先用 **BM25 + BGE 向量检索 + RRF + Reranker** 找证据，再用 **Qwen2.5-7B-Instruct Q4_K_M** 生成带引用编号的答案；资料不足时明确拒答。

项目不自动判断答案或检索结果对错，所有“正确/错误、是否命中”的判断都来自人工阅读 Top5 原文。

- 答案评审表：`eval/results/manual_review_50.xlsx`
- 检索评审表：`eval/results/retrieval_manual_review_42.xlsx`
- [评审方法与当前结果](reports/EVALUATION.md)
- [GPU 启用说明（Windows）](docs/GPU_SETUP.md)

## 答案人工评审（50 题）

50 条题的回答由本地 Qwen2.5-7B-Instruct 生成，在 `manual_review_50.xlsx` 中逐题判断：

- 表格包含：题号、题型、难度、是否可答、问题、参考答案、模型回答、引用编号、引用来源、参考证据摘录、题目说明；
- 最后三列：**人工判断**、**引用是否支持**、**备注**；
- `检索上下文` sheet：模型实际看到的 chunk 全文、重排分数、是否被引用；
- `填写说明` sheet：选项和填写方法。

当前表的 **助手初审**结果（可自行修改）：

| 人工判断 | 数量 |
|---|---:|
| 正确 | 40 |
| 部分正确 | 1（E25）|
| 错误 | 1（E42）|
| 合理拒答 | 8（R01–R08）|

引用支持：39 条“是”，2 条“部分”（E25、E31），9 条“无引用”（8 条拒答 + E42）。

这是助手阅读原文后的初审，不是独立人工标注；请以表中的备注和来源再做复核。

## 检索人工评审（4 策略 × 42 可答题）

`retrieval_manual_review_42.xlsx` 保存了四策略 Top5 与人工初审结论。判定口径：

- **完整**：Top5 里已有足够原文证据，能回答整道题；
- **部分**：只覆盖一部分子问题，或只有间接线索；
- **未命中**：Top5 没有可用于回答该题的证据。

| 方法 | 完整命中 | 部分命中 | 未命中 | 完整命中率 |
|---|---:|---:|---:|---:|
| BM25 | 38 | 3 | 1 | 90.5% |
| Dense（BGE-small-zh-v1.5） | 38 | 3 | 1 | 90.5% |
| Hybrid（BM25 + Dense → RRF） | 38 | 3 | 1 | 90.5% |
| **Hybrid + bge-reranker-base** | **42** | **0** | **0** | **100.0%** |

- 评审表含“检索评审”“方法汇总”“判定口径”“Top5明细”四张表；
- 每个不完整案例都在“依据/备注”写了原因，例如“只找到了三本书中的两本”“顶部段落只有间接线索”；
- 这仍是助手初审，允许同义改写和一步推断；它不等同于独立人工标注。

## 系统架构

```
46 篇资料
  → 清洗（去校注/异文/附录）→ 535 chunks（目标 500 字，重叠上限 80 字）
  → 两路召回：
        BM25（中文字符 bigram，标题加权） ┐
        BGE-small-zh-v1.5 embedding ─────┤
  → RRF 融合 Top30 → bge-reranker-base → Top5
  → Qwen2.5-7B-Instruct Q4_K_M → 带 [n] 引用的答案 / 资料不足拒答
  → 答案评审表、检索评审表
```

- **BM25**：中文字符 bigram，k1=1.5，b=0.75，标题重复 4 次加权。
- **Dense**：BGE-small-zh-v1.5，512 维、L2 归一化、cosine；用 numpy 直接做内积。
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
reports/EVALUATION.md  评审方法、当前结果与局限
docs/                  GPU 启用说明
ask.py                 命令行问答 demo
build_index.py         重建 embedding 索引
generate_manual_review.py  批量生成答案并导出人工评审 Excel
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
python generate_manual_review.py  # 复用答案并刷新人工评审 Excel
python generate_manual_review.py --refresh  # 重新生成全部 50 题答案
python generate_manual_review.py --limit 3  # 只跑前 3 条（调试）
```

> GPU 首次生成请求会有约 40 秒 CUDA warm-up；单条 CLI 每次都会重新付这个代价，批量生成/连续服务才划算（50 题总耗时 150.6 秒）。

## 数据来源

46 篇资料来自中文维基百科（26 篇条目）与中文维基文库（20 篇原文），保留原始来源 URL；元数据在 `clean_corpus/documents.jsonl` 中。清洗与切块规则见 `clean_corpus/README.md`。维基百科内容遵循 CC BY-SA 4.0，维基文库原文/整理内容的许可请以各自来源页面为准，详见 [NOTICE.md](NOTICE.md)。

## 已知限制

- 50 条评测集是自建、小规模、与语料同源；不是第三方基准。
- 当前评审是助手初审，不是独立人工标注；人工判断也有主观性。
- 目前没有查询改写、多轮对话、流式输出、Web UI 和服务化压测。
- 模型权重和 CUDA/虚拟环境不随仓库分发。

更完整的评审口径与备注见 [reports/EVALUATION.md](reports/EVALUATION.md)。
