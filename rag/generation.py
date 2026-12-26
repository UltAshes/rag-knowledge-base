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
    """
    若把 NVIDIA CUDA 12 运行库解压到了 `cuda125/`，把含 DLL 的目录注册进
    Windows DLL 搜索路径（llama.cpp 的 ggml-cuda.dll 依赖 cublas64_12.dll /
    cudart64_12.dll）。

    返回:
        None。函数会产生两个副作用：把 os.add_dll_directory() 的句柄保存在
        模块级列表（防止被 GC 提前释放），并把 DLL 目录加入当前进程的 PATH。
        没有 cuda125/ 目录时直接返回，资源加载交给 llama.cpp 自身。
    """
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
    """
    把检索结果格式化为带编号的上下文字符串。

    参数:
        results: 检索结果列表；每条至少含 title、doc_id、type、text。

    返回:
        str: 类似 "[1] 标题：...（文档 ...，...）\n正文" 的文本，
        按列表顺序从 1 开始编号，条目之间用空行分隔。
        模型回答中的 [n] 就是这里的第 n 条。
    """
    parts = []
    # 编号从 1 开始；模型回答里的 [n] 就是这里的第 n 条，便于回溯来源。
    for i, r in enumerate(results, 1):
        parts.append(f"[{i}] 标题：{r['title']}（文档 {r['doc_id']}，{r['type']}）\n{r['text'].strip()}")
    return "\n\n".join(parts)


def build_messages(question: str, results: list[dict]) -> list[dict]:
    """
    组装送给聊天模型的 system + user 消息。

    参数:
        question: 用户问题原文。
        results: 检索得到的 chunk 列表，会先经 format_contexts 编号。

    返回:
        list[dict]: OpenAI chat 格式的消息列表，依次为 system 与 user；
        user 里包含带编号的资料和问题。
    """
    user = USER_PROMPT_TEMPLATE.format(context=format_contexts(results), question=question)
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def extract_citations(answer: str) -> list[int]:
    """
    提取回答中所有 [数字] 引用。

    参数:
        answer: 模型回答文本；可以为空字符串或 None。

    返回:
        list[int]: 去重后按数字升序排列的引用编号。
        只做正则提取，不判断编号是否越界，也不判断引用是否支持该句。
    """
    return sorted(set(int(n) for n in CITATION_RE.findall(answer or "")))


def validate_citations(answer: str, n_context: int) -> dict:
    """
    解析回答中的引用编号，并校验它们是否落在有效范围内。

    参数:
        answer: 模型回答文本。
        n_context: 本次提供的上下文条数；合法编号为 1..n_context。

    返回:
        dict: 包含 cited_numbers（升序去重后的编号）、has_citation
        和 invalid_citations（小于 1 或大于 n_context 的编号）。
        这个函数不检查语义：编号合法也不代表引用内容支持该句，
        是否支持需要人工对照原文。
    """
    c = extract_citations(answer)
    return {
        "cited_numbers": c,
        "has_citation": bool(c),
        "invalid_citations": [n for n in c if n < 1 or n > n_context],
    }


class Generator(Protocol):
    """生成后端的统一接口：输入 messages，返回回答文本。"""

    def generate(self, messages: list[dict], max_new_tokens: int = 256) -> str:
        """根据 chat messages 生成回答文本；具体实现由本地或 API 后端提供。"""
        ...


class OpenAICompatibleGenerator:
    """DeepSeek / 其他 OpenAI 兼容 chat completions API。

    环境变量：RAG_LLM_API_KEY（或 DEEPSEEK_API_KEY）、RAG_LLM_BASE_URL、RAG_LLM_MODEL。
    """

    def __init__(self, api_key: str | None = None, base_url: str | None = None,
                 model: str | None = None, timeout: int = 120):
        """
        配置 OpenAI 兼容的 chat completions 客户端。

        参数:
            api_key: API 密钥；为 None 时依次读 RAG_LLM_API_KEY、DEEPSEEK_API_KEY。
            base_url: API 根地址；为 None 时读 RAG_LLM_BASE_URL，默认 api.deepseek.com。
            model: 模型名；为 None 时读 RAG_LLM_MODEL，默认 deepseek-chat。
            timeout: 单次 HTTP 请求的超时秒数。

        异常:
            RuntimeError: 找不到任何 API 密钥时抛出。
        """
        self.api_key = api_key or os.environ.get("RAG_LLM_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
        self.base_url = (base_url or os.environ.get("RAG_LLM_BASE_URL") or "https://api.deepseek.com").rstrip("/")
        self.model = model or os.environ.get("RAG_LLM_MODEL") or "deepseek-chat"
        self.timeout = timeout
        if not self.api_key:
            raise RuntimeError("未设置 RAG_LLM_API_KEY（或 DEEPSEEK_API_KEY）；也可改用默认的 --llm llama 本地 Qwen")

    def generate(self, messages: list[dict], max_new_tokens: int = 300) -> str:
        """
        调用远程 chat completions API 生成一条回答。

        参数:
            messages: OpenAI chat 格式的消息列表。
            max_new_tokens: 最大输出 token 数。

        返回:
            str: 第一条 choice 的回复文本，去掉首尾空白。
        """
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
        """
        加载 GGUF 格式的 Qwen2.5-7B-Instruct 并准备本地推理。

        参数:
            model_path: GGUF 文件路径；为 None 时自动找配置目录下第一个分片。
            n_ctx: 上下文窗口，默认读 RAG_LLM_CTX 或使用 8192。
            n_threads: CPU 线程数，默认读 RAG_LLM_THREADS 或使用 12。
            n_gpu_layers: GPU offload 层数；None 时读 RAG_GPU_LAYERS，
                          否则检测到 CUDA 支持则设 -1（尽量全部放 GPU）。
            verbose: 是否让 llama.cpp 打印详细日志。

        异常:
            FileNotFoundError: 找不到 Qwen GGUF 分片时抛出。
        """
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
        """
        用本地 Qwen 生成一条回答。

        参数:
            messages: OpenAI chat 格式的消息列表。
            max_new_tokens: 最大生成 token 数。

        返回:
            str: 模型回复文本（去掉首尾空白）；temperature=0，使用贪心解码。
        """
        # temperature=0：贪心解码，让相同输入尽量得到稳定输出。
        out = self.llm.create_chat_completion(
            messages=messages, max_tokens=max_new_tokens, temperature=0.0,
        )
        return out["choices"][0]["message"]["content"].strip()


def answer_question(question: str, engine, generator: Generator, top_k: int = 5,
                    max_new_tokens: int = 220) -> dict:
    """
    执行一次完整的 RAG 问答：检索 → 编号上下文 → 生成 → 解析引用。

    参数:
        question: 用户问题。
        engine: 具备 retrieve(query, top_k=...) 的检索对象（通常是 RetrievalEngine）。
        generator: 具备 generate(messages, max_new_tokens=...) 的生成后端。
        top_k: 送给模型的 chunk 数量。
        max_new_tokens: 生成的最大 token 数。

    返回:
        dict: 包含 question、answer、citations、has_citation、invalid_citations、
        sources（每条资料的编号/标题/chunk_id/URL）、retrieved（含分数和摘要）
        以及 elapsed_s（本次调用耗时，秒）。
    """
    t0 = time.time()
    # 主流程固定走混合召回 + 重排；top_k 是交给模型的 chunk 数。
    results = engine.retrieve(question, top_k=top_k)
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
