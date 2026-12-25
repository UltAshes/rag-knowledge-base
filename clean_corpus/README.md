# clean_corpus — 最终语料（46 篇）

来源：中文维基百科与中文维基文库；每篇文档的原始 URL 保存在 `documents.jsonl` 的 `url` 字段。本目录是项目当前使用的正式语料。

## 规模

- 46 篇：26 篇维基百科条目 + 20 篇维基文库原文
- 206,925 字符
- 535 个 chunk（目标 500 字、重叠上限 80 字）
- chunk 字数：min 49 / median 435 / mean 407.8 / max 576

## 清洗摘要

清洗时去掉了维基百科条目末尾的参考文献与外部链接，也去掉了古籍原文中的校注、异文、附录和篇末评语；其中 10 篇原文做过重点校订，6 篇采用了《古文观止》白文本。

清洗后的正文按段落累积切块：目标 500 字；超长段落先在句子边界拆开，关闭当前块时从块尾尝试保留不超过 80 字的完整小段作为下一块的开头。实际重叠是近似值，不保证每对相邻块都恰好 80 字。

这里只保留最终语料和统计，不再维护版本号、逐篇变更记录或旧候选池。

## 文件

| 文件 | 内容 |
|---|---|
| `documents.jsonl` | 46 行：doc_id, title, type, category, keywords, source, url, chars, cjk, text, n_chunks |
| `chunks.jsonl` | 535 行：chunk_id, doc_id, title, type, category, chunk_index, n_chars, text, url |
| `corpus_stats.json` | 规模统计（chunk 长度、类型/分类计数） |
| `doc_stats.csv` | 每篇文档的字数、CJK 数、chunk 数、URL 表 |

## 下一步数据流

`build_index.py` → `artifacts/chunk_embeddings.npy`（BGE-small-zh-v1.5，512 维）→ `evaluate_retrieval.py`（检索对比）→ `generate_manual_review.py`（生成答案并导出人工评审表）。
