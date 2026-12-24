#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""端到端生成评测：检索+重排 → 生成 → 引用/关键词/拒答的自动检查。

用法：
    python evaluate_answers.py --llm llama --label qwen25_7b_q4km
    python evaluate_answers.py --llm api --label deepseek_chat --limit 10
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import time
from pathlib import Path

from zhconv import convert

from rag import config
from rag.generation import (LlamaCppGenerator, LocalQwenGenerator,
                            OpenAICompatibleGenerator, answer_question)
from rag.retrieval import RetrievalEngine, load_qa

NORM_RE = re.compile(r"[\s，。！？；：,.!?;:\"“”‘’「」『』（）()《》〈〉—\-…、]")
REFUSAL_PATTERNS = ["资料中没有相关信息", "资料中没有找到", "没有相关信息", "没有提到", "未提及",
                    "没有记载", "无法回答", "无法确定", "不知道", "无相关信息", "没有提及"]
MISSING_PATTERNS = ["资料中没有相关信息", "没有相关信息", "未提及", "没有提到", "没有记载", "无法回答", "无法确定"]


def norm(s: str) -> str:
    return NORM_RE.sub("", convert(s or "", "zh-cn")).lower()


def looks_refusal(ans: str) -> bool:
    if any(p in ans for p in REFUSAL_PATTERNS):
        return True
    # 简短回答提到资料不足/没有
    if ("资料" in ans or "材料" in ans) and any(w in ans for w in ["没有", "未", "无法", "不足"]):
        return True
    return False


def score_one(item: dict, res: dict, chunk_by_id: dict) -> dict:
    """自动评分（规则型代理指标，不是人工标准答案的唯一判定）。"""
    ans = res.get("answer", "")
    n = norm(ans)
    out = {"answerable": bool(item.get("answerable", True))}
    ret = res["retrieved"]
    docs = [r["doc_id"] for r in ret]
    out["returned_docs"] = docs
    if item.get("answerable", True):
        expected_docs = set(item["evidence_doc_ids"])
        out["docs_hit@5"] = bool(expected_docs.intersection(docs))
        out["docs_all_in_top5"] = expected_docs.issubset(set(docs))
        # evidence quote in concatenated top-5 text
        ctxt = "".join(chunk_by_id[r["chunk_id"]]["text"] for r in ret)
        cn = norm(ctxt)
        ev_hit = False
        for quote in item.get("evidence_quotes", []):
            for piece in re.split(r"[；;]", quote):
                if piece.strip() and norm(piece) in cn:
                    ev_hit = True
        out["evidence_in_context"] = ev_hit
        groups = item.get("grading_groups", [])
        matched = [any(norm(alt) in n for alt in g) for g in groups]
        out["correct_keywords"] = bool(groups) and all(matched)
        out["group_matches"] = [bool(x) for x in matched]
        out["false_refusal"] = looks_refusal(ans) and not out["correct_keywords"]
    else:
        out["refused"] = looks_refusal(ans)
    # citation
    cited = res.get("citations", [])
    out["has_citation"] = bool(res.get("has_citation"))
    out["invalid_citations"] = res.get("invalid_citations", [])
    out["citation_valid"] = bool(cited) and not out.get("invalid_citations")
    if item.get("answerable", True) and cited:
        valid_nums = [i for i in cited if 1 <= i <= len(ret)]
        cited_text = "".join(chunk_by_id[ret[i - 1]["chunk_id"]]["text"] for i in valid_nums) if valid_nums else ""
        ctn = norm(cited_text)
        groups = item.get("grading_groups", [])
        if groups:
            supported = [any(norm(alt) in ctn for alt in g) for g in groups]
            out["cited_evidence_groups"] = [bool(x) for x in supported]
            out["cited_groups_all"] = all(supported)
        else:
            out["cited_evidence_groups"] = []
            out["cited_groups_all"] = False
    out["correct_and_cited"] = bool(out.get("correct_keywords")) and bool(out.get("citation_valid"))
    return out


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", choices=["llama", "api", "qwen15"], default="llama")
    ap.add_argument("--label", default="run")
    ap.add_argument("--top-k", type=int, default=3,
                    help="送入生成模型的基础 chunk 数；默认 3")
    ap.add_argument("--adaptive-topk", action="store_true",
                    help="问题里出现多个《书名》时自动把 top_k 扩到 top_k+2（跨文档/比较题缺文档时用）")
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（调试）；0=全跑")
    ap.add_argument("--max-known", type=int, default=0, help="只跑可答题/拒答题中前 N 条（调试）")
    ap.add_argument("--reuse-jsonl", action="store_true", help="复用已存在的 answers_<label>.jsonl 结果继续")
    args = ap.parse_args()

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    qa = load_qa()
    if args.limit:
        qa = qa[:args.limit]
    ans_path = config.RESULTS_DIR / f"answers_{args.label}.jsonl"
    done = {}
    if args.reuse_jsonl and ans_path.exists():
        for line in ans_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                x = json.loads(line); done[x["id"]] = x
    engine = RetrievalEngine(threads=8, load_reranker=True)
    if args.llm == "llama":
        gen = LlamaCppGenerator()
    elif args.llm == "qwen15":
        gen = LocalQwenGenerator()
    else:
        gen = OpenAICompatibleGenerator()

    outputs = []
    t0 = time.time()
    with ans_path.open("a", encoding="utf-8") as fa:
        for i, item in enumerate(qa, 1):
            if item["id"] in done:
                outputs.append(done[item["id"]]); continue
            t = time.time()
            k = args.top_k
            if args.adaptive_topk and len(set(re.findall(r"《[^》]{1,24}》", item["question"]))) >= 2:
                k = min(5, args.top_k + 2)
            res = answer_question(item["question"], engine, gen, top_k=k,
                                  max_new_tokens=args.max_new_tokens)
            rec = dict(item)
            rec["run"] = res
            rec["run"]["wall_s"] = round(time.time() - t, 1)
            rec["run"]["top_k_used"] = k
            outputs.append(rec)
            fa.write(json.dumps(rec, ensure_ascii=False) + "\n"); fa.flush()
            print(f"[{i}/{len(qa)}] {item['id']} {rec['run']['elapsed_s']}s | {rec['run']['answer'][:100]!r}", flush=True)
    # scoring
    chunk_by_id = engine.chunk_by_id
    rows = []
    for rec in outputs:
        s = score_one(rec, rec["run"], chunk_by_id)
        row = {"id": rec["id"], "question_type": rec["question_type"], "difficulty": rec["difficulty"],
               "question": rec["question"], "reference_answer": rec["reference_answer"],
               "answer": rec["run"]["answer"], "citations": rec["run"].get("citations", []),
               "returned_chunk_ids": [x["chunk_id"] for x in rec["run"]["retrieved"]],
               "elapsed_s": rec["run"].get("elapsed_s"), **s}
        rows.append(row)

    ans_rows = [r for r in rows if r["answerable"]]
    un_rows = [r for r in rows if not r["answerable"]]
    def pct(x, n): return round(100.0 * x / n, 1) if n else None
    summary = {
        "label": args.label, "llm": args.llm, "n": len(rows), "n_answerable": len(ans_rows),
        "n_unanswerable": len(un_rows),
        "top_k_policy": f"base top_k={args.top_k}; adaptive_topk={args.adaptive_topk}",
        "doc_hit@5": pct(sum(r.get("docs_hit@5", False) for r in ans_rows), len(ans_rows)),
        "evidence_in_context@5": pct(sum(r.get("evidence_in_context", False) for r in ans_rows), len(ans_rows)),
        "keyword_accuracy": pct(sum(r.get("correct_keywords", False) for r in ans_rows), len(ans_rows)),
        "citation_valid_rate": pct(sum(r.get("citation_valid", False) for r in ans_rows), len(ans_rows)),
        "correct_and_cited": pct(sum(r.get("correct_and_cited", False) for r in ans_rows), len(ans_rows)),
        "cited_groups_all_rate": pct(sum(r.get("cited_groups_all", False) for r in ans_rows), len(ans_rows)),
        "false_refusal_rate": pct(sum(r.get("false_refusal", False) for r in ans_rows), len(ans_rows)),
        "refusal_correct": pct(sum(r.get("refused", False) for r in un_rows), len(un_rows)),
        "refusal_no_citation": pct(sum((not r.get("has_citation")) for r in un_rows), len(un_rows)),
        "avg_elapsed_s": round(statistics.mean(r["elapsed_s"] for r in rows), 2) if rows else None,
        "p95_elapsed_s": round(sorted(r["elapsed_s"] for r in rows)[int(0.95 * (len(rows) - 1))], 2) if rows else None,
        "total_wall_s": round(time.time() - t0, 1),
    }
    out_json = config.RESULTS_DIR / f"answer_eval_{args.label}.json"
    out_json.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    with (config.RESULTS_DIR / f"answer_eval_{args.label}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["id", "question_type", "difficulty", "question", "reference_answer", "answer", "citations",
                  "returned_chunk_ids", "correct_keywords", "citation_valid", "correct_and_cited",
                  "cited_groups_all", "evidence_in_context", "false_refusal", "refused", "elapsed_s"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    print("\n" + json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
    print("\nFAILED keyword/citation:")
    for r in rows:
        if r["answerable"] and not (r.get("correct_keywords") and r.get("citation_valid")):
            print(" ", r["id"], repr(r["answer"][:120]), "| oktext", r.get("correct_keywords"), "| cite", r.get("citation_valid"))
    print("\nUNANSWERABLE:")
    for r in un_rows:
        print(" ", r["id"], "refused=", r.get("refused"), "cite=", r.get("has_citation"), repr(r["answer"][:120]))


if __name__ == "__main__":
    main()
