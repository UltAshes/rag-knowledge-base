# -*- coding: utf-8 -*-
"""带引用答案生成：拼 prompt、本地 Qwen 生成、可选 OpenAI 兼容 API、引用解析。"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from typing import Protocol

from . import config

CITATION_RE = re.compile(r"\[(\d+)\]")
# os.add_dll_directory() 返回的句柄必须一直被引用，否则目录注册会失效。
_CUDA_DLL_HANDLES = []


def register_cuda_runtime_dirs():
    """若把 NVIDIA CUDA 12 运行库解压到了 `cuda125/`，把含 DLL 的目录注册进
    Windows DLL 搜索路径（llama.cpp 的 ggml-cuda.dll 依赖 cublas64_12.dll / cudart64_12.dll）。"""
    cuda_dir = config.ROOT / "cuda125"
    if not cuda_dir.is_dir():
        return
    # 三个 DLL 可能分布在不同子目录，逐个找到后注册给 Windows 加载器。
    for leaf in ("cublas64_12.dll", "cudart64_12.dll", "cublasLt64_12.dll"):
        for p in cuda_dir.rglob(leaf):
            d = str(p.parent)
            try:
                _CUDA_DLL_HANDLES.append(os.add_dll_directory(d))
            except (AttributeError, OSError):
                pass
            if d.lower() not in os.environ.get("PATH", "").lower():
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")

# 注：7B 本地模型在更长的“严格格式”系统提示下容易过度拒答（明明上下文有答案却说没有）。
# 下面这版短提示在 Qwen2.5-7B-Instruct Q4_K_M 上更稳，且能稳定按 [n] 标注引用。
SYSTEM_PROMPT = (
    "你是严谨的中文知识库问答助手。只根据用户提供的资料回答；资料里有相关信息就直接作答，不要无故拒答。"
    "每个事实性陈述末尾都用方括号数字标注引用编号，例如[1]；不要输出[n]这样的占位符。"
    "只采用能直接支持答案的内容，不要让只部分相关或仅共享关键词的段落干扰。"
    "资料不足时只回答：资料中没有相关信息。"
)

USER_PROMPT_TEMPLATE = "资料：\n{context}\n\n问题：{question}"


def format_contexts(results: list[dict]) -> str:
    """把检索结果格式化为编号上下文。"""
    parts = []
    # 编号从 1 开始；模型回答里的 [n] 就是这里的第 n 条，便于回溯来源。
    for i, r in enumerate(results, 1):
        parts.append(f"[{i}] 标题：{r['title']}（文档 {r['doc_id']}，{r['type']}）\n{r['text'].strip()}")
    return "\n\n".join(parts)


def build_messages(question: str, results: list[dict]) -> list[dict]:
    user = USER_PROMPT_TEMPLATE.format(context=format_contexts(results), question=question)
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def extract_citations(answer: str) -> list[int]:
    """提取回答中所有 [数字] 引用，去重并升序返回。"""
    return sorted(set(int(n) for n in CITATION_RE.findall(answer or "")))


def validate_citations(answer: str, n_context: int) -> dict:
    """只校验引用编号是否在 1..n_context 内；是否真正支持该句要靠评测/人工检查。"""
    c = extract_citations(answer)
    return {
        "cited_numbers": c,
        "has_citation": bool(c),
        "invalid_citations": [n for n in c if n < 1 or n > n_context],
    }


class Generator(Protocol):
    def generate(self, messages: list[dict], max_new_tokens: int = 256) -> str: ...


class OpenAICompatibleGenerator:
    """DeepSeek / 其他 OpenAI 兼容 chat completions API。

    环境变量：RAG_LLM_API_KEY（或 DEEPSEEK_API_KEY）、RAG_LLM_BASE_URL、RAG_LLM_MODEL。
    """

    def __init__(self, api_key: str | None = None, base_url: str | None = None,
                 model: str | None = None, timeout: int = 120):
        self.api_key = api_key or os.environ.get("RAG_LLM_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
        self.base_url = (base_url or os.environ.get("RAG_LLM_BASE_URL") or "https://api.deepseek.com").rstrip("/")
        self.model = model or os.environ.get("RAG_LLM_MODEL") or "deepseek-chat"
        self.timeout = timeout
        if not self.api_key:
            raise RuntimeError("未设置 RAG_LLM_API_KEY（或 DEEPSEEK_API_KEY）；也可改用默认的 --llm llama 本地 Qwen")

    def generate(self, messages: list[dict], max_new_tokens: int = 300) -> str:
        # 兼容只给 base_url 或给完整 /chat/completions 地址两种配置。
        url = self.base_url if self.base_url.endswith("/chat/completions") else self.base_url + "/chat/completions"
        payload = {
            "model": self.model, "messages": messages, "temperature": 0,
            "max_tokens": max_new_tokens, "stream": False,
        }
        req = urllib.request.Request(
            url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()


class LlamaCppGenerator:
    """Qwen2.5-7B-Instruct Q4_K_M（GGUF）经 llama-cpp-python 推理，默认尝试全部层 offload 到 GPU。

    可用环境变量 RAG_GPU_LAYERS 控制 offload 层数：-1=尽量全部放 GPU，0=关闭 GPU offload。
    可用 RAG_LLM_CTX 调整上下文窗口（默认 8192）。
    """

    def __init__(self, model_path: str | None = None, n_ctx: int | None = None,
                 n_threads: int | None = None, n_gpu_layers: int | None = None,
                 verbose: bool = False):
        # 必须在导入 llama_cpp 之前注册 CUDA 依赖目录，Windows 才能成功加载 llama.dll。
        register_cuda_runtime_dirs()
        from llama_cpp import Llama
        if model_path is None:
            # 只传第一个分片；llama.cpp 会按分片命名自动加载后续文件。
            parts = sorted(config.LLM_GGUF_DIR.glob("*q4_k_m*00001*.gguf"))
            if not parts:
                raise FileNotFoundError(f"找不到 GGUF 模型：{config.LLM_GGUF_DIR}")
            model_path = str(parts[0])
        self.model_path = str(model_path)
        if n_ctx is None:
            # 上下文窗口：需容纳 system prompt、3~5 个 chunk 和回答。
            n_ctx = int(os.environ.get("RAG_LLM_CTX", "8192"))
        if n_threads is None:
            n_threads = int(os.environ.get("RAG_LLM_THREADS", "12"))
        if n_gpu_layers is None:
            env_gpu = os.environ.get("RAG_GPU_LAYERS")
            if env_gpu is not None:
                n_gpu_layers = int(env_gpu)
            else:
                try:
                    # 有 CUDA 支持时尽量把全部层 offload；不支持时回退到非 GPU 模式。
                    from llama_cpp import llama_cpp as _lc
                    n_gpu_layers = -1 if bool(_lc.llama_supports_gpu_offload()) else 0
                except Exception:
                    n_gpu_layers = 0
        self.llm = Llama(model_path=self.model_path, n_ctx=n_ctx, n_threads=n_threads,
                         n_gpu_layers=n_gpu_layers, verbose=verbose, seed=0)
        self.n_ctx = n_ctx
        self.n_threads = n_threads
        self.n_gpu_layers = n_gpu_layers

    def generate(self, messages: list[dict], max_new_tokens: int = 220) -> str:
        # temperature=0：贪心解码，让相同输入尽量得到稳定输出。
        out = self.llm.create_chat_completion(
            messages=messages, max_tokens=max_new_tokens, temperature=0.0,
        )
        return out["choices"][0]["message"]["content"].strip()


def answer_question(question: str, engine, generator: Generator, top_k: int = 5,
                    max_new_tokens: int = 220) -> dict:
    """检索+重排 → 拼编号上下文 → 生成 → 解析/校验引用。"""
    t0 = time.time()
    # 默认走四种策略中最完整的 hybrid_rerank；top_k 是交给模型的 chunk 数。
    results = engine.retrieve(question, mode="hybrid_rerank", top_k=top_k)
    messages = build_messages(question, results)
    answer = generator.generate(messages, max_new_tokens=max_new_tokens)
    # 生成后才做引用校验，不通过（例如编号越界）会记录在 invalid_citations。
    v = validate_citations(answer, len(results))
    return {
        "question": question,
        "answer": answer,
        "citations": v["cited_numbers"],
        "has_citation": v["has_citation"],
        "invalid_citations": v["invalid_citations"],
        # sources 给 CLI/界面展示，retrieved 保留分数和片段，便于评测与调试。
        "sources": [
            {"n": i, "chunk_id": r["chunk_id"], "doc_id": r["doc_id"], "title": r["title"],
             "url": r.get("url", "")}
            for i, r in enumerate(results, 1)
        ],
        "retrieved": [
            {"n": i, "chunk_id": r["chunk_id"], "doc_id": r["doc_id"], "title": r["title"],
             "score": round(float(r.get("score", 0)), 4), "snippet": r["text"][:160]}
            for i, r in enumerate(results, 1)
        ],
        "elapsed_s": round(time.time() - t0, 2),
    }
