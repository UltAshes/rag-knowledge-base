#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对比 4 种检索策略（文档级指标）并保存结果 JSON/CSV。

用法（项目 venv）： python evaluate_retrieval.py
"""
from __future__ import annotations

import csv
import json
import time

from rag import config
from rag.retrieval import RetrievalEngine, load_qa

MODES = [
    ("bm25", "BM25"),
    ("dense", "Dense (bge-small-zh)"),
    ("hybrid", "BM25+Dense RRF"),
    ("hybrid_rerank", "Hybrid RRF + bge-reranker"),
]
K = 5


def compute_metrics(results: list[dict], expected: set[str]) -> dict:
    """计算单个问题的文档级指标：第一个命中期望文档的排名，以及各种 Hit@k。"""
    docs = [r["doc_id"] for r in results]
    first_rank = None
    for i, d in enumerate(docs, 1):
        if d in expected:
            first_rank = i
            break
    return {
        "hit@1": int(first_rank == 1),
        "hit@3": int(first_rank is not None and first_rank <= 3),
        "hit@5": int(first_rank is not None and first_rank <= min(5, len(docs))),
        "mrr@5": (1.0 / first_rank) if first_rank else 0.0,
        "doc_recall@5": len(expected.intersection(docs)) / len(expected),
        "first_rank": first_rank,
    }


def main():
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    qa = load_qa()
    answerable = [q for q in qa if q.get("answerable", True)]
    print("answerable:", len(answerable), "total:", len(qa), flush=True)
    engine = RetrievalEngine(threads=8, load_reranker=False)
    all_out = {}
    for mode, label in MODES:
        print("mode:", mode, flush=True)
        if mode == "hybrid_rerank":
            # 只在重排模式前加载 cross-encoder，避免 BM25/Dense 基线测试时白白加载模型。
            engine._ensure_reranker()
        t0 = time.time()
        per = []
        durations = []
        for q in answerable:
            t1 = time.time()
            if mode == "hybrid_rerank":
                res = engine.retrieve(q["question"], mode=mode, top_k=K, candidate_k=30, recall_k=40)
            else:
                res = engine.retrieve(q["question"], mode=mode, top_k=K, recall_k=40)
            dt = time.time() - t1
            durations.append(dt)
            # 每题保存召回文档、chunk、分数和名次指标，方便回看“错在哪里”。
            m = compute_metrics(res, set(q["evidence_doc_ids"]))
            per.append({
                "id": q["id"], "question": q["question"], "expected_docs": q["evidence_doc_ids"],
                "returned_docs": [r["doc_id"] for r in res],
                "returned_chunk_ids": [r["chunk_id"] for r in res],
                "top_scores": [round(float(r.get("score", 0)), 4) for r in res],
                **m,
            })
        n = len(per)
        # 汇总时先转成百分比，保留一位小数；延迟用毫秒/秒均可读的小数。
        summary = {
            "mode": mode, "label": label, "n": n, "k": K,
            "hit@1": round(sum(x["hit@1"] for x in per) / n * 100, 1),
            "hit@3": round(sum(x["hit@3"] for x in per) / n * 100, 1),
            "hit@5": round(sum(x["hit@5"] for x in per) / n * 100, 1),
            "mrr@5": round(sum(x["mrr@5"] for x in per) / n, 3),
            "doc_recall@5": round(sum(x["doc_recall@5"] for x in per) / n * 100, 1),
            "avg_latency_s": round(sum(durations) / n, 3),
            "p95_latency_s": round(sorted(durations)[int(0.95 * (n - 1))], 3),
            "total_seconds": round(time.time() - t0, 1),
        }
        all_out[mode] = {"summary": summary, "per_question": per}
        print(json.dumps(summary, ensure_ascii=False), flush=True)

    out = {"k": K, "n_answerable": len(answerable),
           "metric_definition": "文档级：Top-k chunk 的 doc_id 是否命中 evidence_doc_ids；MRR@5；doc_recall@5=期望文档在 Top-5 中的比例",
           "results": {k: v["summary"] for k, v in all_out.items()},
           "per_question": all_out}
    # JSON 保存完整明细；CSV 只保存每种策略的一行汇总，便于直接打开对比。
    (config.RESULTS_DIR / "retrieval_compare.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    # summary CSV
    with (config.RESULTS_DIR / "retrieval_compare.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["mode", "label", "n", "k", "hit@1", "hit@3", "hit@5", "mrr@5", "doc_recall@5",
                  "avg_latency_s", "p95_latency_s", "total_seconds"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for m, _ in MODES:
            w.writerow(all_out[m]["summary"])
    print("saved", config.RESULTS_DIR / "retrieval_compare.json")
    # 简单打印错误分析
    for mode, _ in MODES:
        misses = [x["id"] for x in all_out[mode]["per_question"] if not x["hit@5"]]
        print(mode, "hit@5 misses:", misses)


if __name__ == "__main__":
    main()
