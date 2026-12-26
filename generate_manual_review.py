#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""批量生成 50 条评测题的答案，并导出人工评审表（不做自动判分）。

用法：
    python generate_manual_review.py                 # 复用已有答案，缺失的题才调用模型
    python generate_manual_review.py --refresh       # 重新生成全部答案
    python generate_manual_review.py --limit 3       # 只处理前 3 条（调试）

输出的 Excel 中有两处需要人工填写：
    - 人工判断：正确 / 部分正确 / 错误 / 合理拒答
    - 引用是否支持：是 / 部分 / 否 / 无引用
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from rag import config
from rag.generation import LlamaCppGenerator, OpenAICompatibleGenerator, answer_question
from rag.retrieval import RetrievalEngine, load_chunks, load_qa

DEFAULT_ANSWERS = config.RESULTS_DIR / "answers_gpu_50.jsonl"
DEFAULT_XLSX = config.RESULTS_DIR / "manual_review_50.xlsx"

HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
MANUAL_FILL = PatternFill("solid", fgColor="FFF2CC")
HEADER_FONT = Font(color="FFFFFF", bold=True)
WRAP = Alignment(wrap_text=True, vertical="top")


def read_existing(path: Path) -> dict:
    """
    读取已有答案 JSONL，并按题号建索引。

    参数:
        path: 逐行 JSON 文件（每行是一条带 id 和 run 的答案记录）。

    返回:
        dict: id -> 完整记录。同一题号如果出现多次，以文件中靠后的记录为准；
        文件不存在时返回空字典。
    """
    records = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                records[rec["id"]] = rec
    return records


def ensure_answers(args, qa: list[dict], answers_path: Path) -> dict:
    """
    确保每道题都有答案：缺的才调用当前问答链路，已有的直接复用。

    参数:
        args: argparse 解析结果；会读取 refresh、llm、top_k、adaptive_topk、
              max_new_tokens。
        qa: 本次要处理的评测题列表（已按 --limit 截断）。
        answers_path: 答案 JSONL 的路径。

    返回:
        dict: id -> 评测题记录（题面字段 + run 运行结果）。新生成的记录
        会立刻写入 answers_path，重复运行可接着上次进度继续。

    说明:
        --refresh 会忽略已有记录；若存在答案文件，会在开始补齐前先删除。
        对问题中出现至少两个不同《书名》的题，top_k 会自动增加 2 并封顶为 5。
    """
    records = {} if args.refresh else read_existing(answers_path)
    missing = [q for q in qa if q["id"] not in records]

    if missing:
        engine = RetrievalEngine(threads=8, load_reranker=True)
        if args.llm == "llama":
            gen = LlamaCppGenerator()
        else:
            gen = OpenAICompatibleGenerator()

        if args.refresh and answers_path.exists():
            answers_path.unlink()
        answers_path.parent.mkdir(parents=True, exist_ok=True)
        with answers_path.open("a", encoding="utf-8") as f:
            for i, item in enumerate(qa, 1):
                if item["id"] in records:
                    continue
                k = args.top_k
                # 多个《书名》通常意味着跨文档题：自动多取两块上下文。
                if args.adaptive_topk and len(set(re.findall(r"《[^》]{1,24}》", item["question"]))) >= 2:
                    k = min(5, args.top_k + 2)
                t = time.time()
                res = answer_question(item["question"], engine, gen, top_k=k,
                                      max_new_tokens=args.max_new_tokens)
                rec = dict(item)
                rec["run"] = res
                rec["run"]["wall_s"] = round(time.time() - t, 1)
                rec["run"]["top_k_used"] = k
                records[item["id"]] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                print(f"[{i}/{len(qa)}] {item['id']} {res['elapsed_s']}s | {res['answer'][:100]!r}",
                      flush=True)

    return records


def cited_source_text(rec: dict) -> str:
    """
    把答案引用的编号展开为方便人工核对的文本。

    参数:
        rec: 带 run 的答案记录；run 里需要 citations 与 sources。

    返回:
        str: 每个引用编号一行的“标题 | chunk_id + URL”；
        没有引用时返回“（无引用）”，引用了不存在的编号则显示“无效编号”。
    """
    run = rec["run"]
    numbers = run.get("citations", [])
    if not numbers:
        return "（无引用）"
    source_by_n = {s["n"]: s for s in run.get("sources", [])}
    lines = []
    for n in numbers:
        s = source_by_n.get(n)
        if s:
            lines.append(f"[{n}] {s['title']} | {s['chunk_id']}\n{s.get('url', '')}")
        else:
            lines.append(f"[{n}] 无效编号")
    return "\n".join(lines)


def read_existing_reviews(path: Path) -> dict:
    """
    读取已有评审表中的手工填写列。

    参数:
        path: 已有的人工评审 xlsx。

    返回:
        dict: 题号 -> (人工判断, 引用是否支持, 备注)。只能在读取成功且
        存在“评审表”工作表时返回内容；文件不存在或结构不完整时返回空字典，
        让调用方继续生成新表。重新生成后仍会保留已填的值。
    """
    if not path.exists():
        return {}
    try:
        wb = load_workbook(path, read_only=True, data_only=True)
        ws = wb["评审表"]
        headers = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
        i_id = headers.index("题号")
        i_verdict = headers.index("人工判断")
        i_support = headers.index("引用是否支持")
        i_notes = headers.index("备注")
        saved = {}
        for row in ws.iter_rows(min_row=2, values_only=True):
            qid = row[i_id]
            if qid:
                saved[str(qid)] = (row[i_verdict], row[i_support], row[i_notes])
        wb.close()
        return saved
    except Exception:
        return {}


def build_workbook(records: list[dict], chunk_by_id: dict, out_path: Path,
                   preserve_reviews: bool = True):
    """
    生成人工评审 Excel。

    参数:
        records: 按评测题顺序排列的记录列表，每条包含题目字段与 run 结果。
        chunk_by_id: chunk_id -> 完整 chunk，用于在上下文表里补全文和 URL。
        out_path: 输出 xlsx 路径；父目录不存在时会创建。
        preserve_reviews: 为 True 时按题号保留旧表中的三个手工填写列；
                          --refresh 重新生成答案时应传 False，避免沿用旧判定。

    返回:
        None。写出三张工作表：
        - “评审表”：题目、模型回答、引用和三个手工判定列；
        - “检索上下文”：模型实际看到的每个 chunk 的全文与重排分数；
        - “填写说明”：可选值、填写口径及注意事项。

        同时给人工判断/引用是否支持两列加下拉数据验证，并冻结表头、
        设置自动筛选和自动换行。
    """
    # 正常刷新表时保留已填的人工栏；--refresh 表示答案已重新生成，不再沿用旧判定。
    preserved = read_existing_reviews(out_path) if preserve_reviews else {}
    wb = Workbook()
    ws = wb.active
    ws.title = "评审表"

    headers = ["题号", "题型", "难度", "是否可答", "问题", "参考答案", "模型回答",
               "引用编号", "引用来源", "参考证据摘录", "题目说明",
               "人工判断", "引用是否支持", "备注"]
    widths = [8, 10, 8, 8, 32, 32, 50, 12, 48, 40, 28, 14, 14, 24]

    for col, (header, width) in enumerate(zip(headers, widths), 1):
        cell = ws.cell(row=1, column=col, value=header)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        ws.column_dimensions[cell.column_letter].width = width

    for row_i, rec in enumerate(records, 2):
        run = rec["run"]
        citations = " ".join(f"[{n}]" for n in run.get("citations", [])) or "（无）"
        manual = preserved.get(rec["id"], ("", "", ""))
        values = [
            rec["id"], rec["question_type"], rec["difficulty"],
            "是" if rec.get("answerable", True) else "否",
            rec["question"], rec.get("reference_answer", ""), run.get("answer", ""),
            citations, cited_source_text(rec),
            "\n".join(rec.get("evidence_quotes", [])),
            rec.get("notes", ""),
            manual[0], manual[1], manual[2],
        ]
        for col, value in enumerate(values, 1):
            cell = ws.cell(row=row_i, column=col, value=value)
            cell.alignment = WRAP
            if col >= 12:  # 人工填写区域用浅黄色标出
                cell.fill = MANUAL_FILL
        ws.row_dimensions[row_i].height = 52

    # 给人工判断列加下拉选项，避免填写时格式不统一。
    dv_verdict = DataValidation(type="list", formula1='"正确,部分正确,错误,合理拒答"',
                                allow_blank=True)
    dv_support = DataValidation(type="list", formula1='"是,部分,否,无引用"',
                                allow_blank=True)
    ws.add_data_validation(dv_verdict)
    ws.add_data_validation(dv_support)
    dv_verdict.add(f"L2:L{max(2, len(records) + 1)}")
    dv_support.add(f"M2:M{max(2, len(records) + 1)}")

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:N{max(2, len(records) + 1)}"

    # 第二张表：把模型检索到的完整上下文摊开，便于检查“答案有没有原文依据”。
    ws2 = wb.create_sheet("检索上下文")
    h2 = ["题号", "上下文编号", "文档ID", "标题", "chunk_id", "重排分数", "是否被引用", "URL", "正文"]
    w2 = [8, 10, 8, 20, 14, 11, 11, 40, 90]
    for col, (header, width) in enumerate(zip(h2, w2), 1):
        cell = ws2.cell(row=1, column=col, value=header)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        ws2.column_dimensions[cell.column_letter].width = width

    row_i = 2
    for rec in records:
        cited = set(rec["run"].get("citations", []))
        for item in rec["run"].get("retrieved", []):
            chunk = chunk_by_id.get(item["chunk_id"], {})
            values = [rec["id"], item["n"], item["doc_id"], item["title"], item["chunk_id"],
                      item.get("score"), "是" if item["n"] in cited else "否",
                      chunk.get("url", ""), chunk.get("text", item.get("snippet", ""))]
            for col, value in enumerate(values, 1):
                ws2.cell(row=row_i, column=col, value=value).alignment = WRAP
            row_i += 1
    ws2.freeze_panes = "A2"
    ws2.auto_filter.ref = f"A1:I{max(2, row_i - 1)}"

    # 第三张表：写清楚这张表怎么填，避免把“模型回答”误当成已自动判定的结果。
    guide = wb.create_sheet("填写说明")
    guide.column_dimensions["A"].width = 120
    guide_rows = [
        ["人工评审说明"],
        ["本表只保存模型生成的答案，不进行自动判分；正确与否由你人工填写。"],
        [""],
        ["1. 在“评审表”逐行查看问题、参考答案、模型回答和引用来源。"],
        ["2. “参考证据摘录”/“检索上下文”可用来确认答案是否有资料依据。"],
        ["3. “人工判断”可选：正确 / 部分正确 / 错误 / 合理拒答。"],
        ["4. “引用是否支持”可选：是 / 部分 / 否 / 无引用。"],
        ["5. 无答案题（是否可答=否）如果只说资料中没有相关信息且不给引用，可填“合理拒答”。"],
        ["6. “备注”可写失败原因、值得注意的问题等。"],
        [""],
        ["提示：带颜色（浅黄）的最后三列是留给人工填写的空白栏；不要把它们留给脚本自动填。"],
    ]
    for r, (line,) in enumerate(guide_rows, 1):
        guide.cell(row=r, column=1, value=line)
        if r == 1:
            guide.cell(row=r, column=1).font = Font(bold=True, size=14)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)


def main():
    """
    命令行入口：加载题目、复用/补齐答案，再导出人工评审 Excel。

    参数:
        无（从 sys.argv 解析 --llm、--top-k、--refresh、--limit 等）。

    返回:
        None。写出答案 JSONL（如有新生成）与评审 xlsx，并在终端打印进度。

    说明:
        --limit 调试时默认写入 manual_review_<N>.xlsx，不会覆盖正式的
        manual_review_50.xlsx；与 --refresh 同用时要求 --answers 指向调试文件。
    """
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="生成50题答案并导出人工评审 Excel（不做自动判分）")
    ap.add_argument("--llm", choices=["llama", "api"], default="llama")
    ap.add_argument("--top-k", type=int, default=3, help="基础上下文 chunk 数")
    ap.add_argument("--adaptive-topk", action=argparse.BooleanOptionalAction, default=True,
                    help="多个《书名》时自动追加到 Top5；用 --no-adaptive-topk 关闭")
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 条（调试）")
    ap.add_argument("--refresh", action="store_true", help="忽略已有答案，重新生成")
    ap.add_argument("--answers", type=Path, default=DEFAULT_ANSWERS, help="逐题原始答案 JSONL")
    ap.add_argument("--out", type=Path, default=DEFAULT_XLSX, help="人工评审 Excel 输出路径")
    args = ap.parse_args()

    qa = load_qa()
    if args.limit:
        qa = qa[:args.limit]
        # 调试模式不要覆盖正式的 50 题评审表；除非用户显式传了 --out。
        if args.out == DEFAULT_XLSX:
            args.out = config.RESULTS_DIR / f"manual_review_{args.limit}.xlsx"
        if args.refresh and args.answers == DEFAULT_ANSWERS:
            raise SystemExit("--limit + --refresh 会覆盖完整答案文件；请改用 --answers 指向调试文件")
    records_by_id = ensure_answers(args, qa, args.answers)
    records = [records_by_id[q["id"]] for q in qa]
    chunks = {c["chunk_id"]: c for c in load_chunks()}
    build_workbook(records, chunks, args.out, preserve_reviews=not args.refresh)
    print(f"saved {args.out}")
    print(f"rows: {len(records)}; 人工填写列：人工判断 / 引用是否支持 / 备注")


if __name__ == "__main__":
    main()
