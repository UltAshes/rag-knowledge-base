#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""命令行问答：检索 → 重排 → 生成带引用答案 → 显示来源。

用法：
    python ask.py "天工开物是谁写的"
    python ask.py "先天下之忧而忧的下一句" --top-k 5
    python ask.py "..." --llm api          # 需先设 RAG_LLM_API_KEY（DeepSeek 等兼容 API）
"""
from __future__ import annotations

import argparse
import json
import sys


def make_generator(kind: str):
    """
    根据名称创建生成后端。

    参数:
        kind: "llama" 返回本地 Qwen 的 LlamaCppGenerator；
              "api" 返回 OpenAI 兼容 API 客户端。

    返回:
        可调用 generate(messages, max_new_tokens) 的生成器实例。

    异常:
        ValueError: kind 不是 "llama" 或 "api" 时抛出。
    """
    # 延迟导入生成后端：默认本地模型和可选的 API 后端互不依赖。
    from rag.generation import LlamaCppGenerator, OpenAICompatibleGenerator
    if kind == "llama":
        return LlamaCppGenerator()
    if kind == "api":
        return OpenAICompatibleGenerator()
    raise ValueError(kind)


def main():
    """
    命令行入口：解析参数、检索、生成回答并打印答案与来源。

    参数:
        无（从 sys.argv 解析问题、--top-k、--llm、--show-context、--json 等）。

    返回:
        None。普通模式打印问题、回答、警告与来源；--json 只打印一个 JSON。
    """
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="RAG 知识库问答（BM25 + BGE embedding + rerank + Qwen 生成）")
    ap.add_argument("question", nargs="+", help="问题")
    ap.add_argument("--llm", choices=["llama", "api"], default="llama",
                    help="生成模型：llama=本地 Qwen2.5-7B Q4（默认）；api=OpenAI 兼容 API")
    ap.add_argument("--top-k", type=int, default=3, help="送入生成模型的 chunk 数（默认 3）")
    ap.add_argument("--max-new-tokens", type=int, default=220)
    ap.add_argument("--show-context", action="store_true", help="打印完整检索上下文")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    args = ap.parse_args()
    question = " ".join(args.question).strip()

    # 检索器会加载 BM25 倒排索引、向量矩阵和 reranker；生成器加载 Qwen2.5-7B。
    from rag.retrieval import RetrievalEngine
    from rag.generation import answer_question

    engine = RetrievalEngine(threads=8, load_reranker=True)
    gen = make_generator(args.llm)
    # answer_question 完成：检索 -> 编号上下文 -> 生成 -> 校验引用编号。
    res = answer_question(question, engine, gen, top_k=args.top_k, max_new_tokens=args.max_new_tokens)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return
    print("\n问题：" + question)
    print("\n回答：" + res["answer"])
    if res["invalid_citations"]:
        print("⚠ 非法引用编号：", res["invalid_citations"])
    # 拒答本身不需要引用；其他回答如果没有引用编号就提示格式可能不合格。
    if not res["has_citation"] and "没有相关信息" not in res["answer"]:
        print("⚠ 该回答没有 [编号] 引用")
    print("\n来源：")
    cited = set(res["citations"])
    # 来源列表按上下文编号打印；被答案引用的来源标记“←被引用”。
    for s in res["sources"]:
        mark = "←被引用" if s["n"] in cited else ""
        print(f"  [{s['n']}] {s['title']} | {s['chunk_id']} {mark}")
        print(f"      {s['url']}")
    if args.show_context:
        for i, r in enumerate(res["retrieved"], 1):
            print(f"\n--- [{i}] {r['chunk_id']} score={r['score']} ---\n{r['snippet']}")
    print(f"\n（耗时 {res['elapsed_s']} 秒）")


if __name__ == "__main__":
    main()
