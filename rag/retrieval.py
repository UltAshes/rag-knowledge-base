# -*- coding: utf-8 -*-
"""混合检索：BM25（字符二元组）+ BGE dense embedding + RRF + BGE cross-encoder rerank。"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import config

TOKEN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+|[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    """中文用字符 bigram（单字串保留单字），英文/数字按词。"""
    out: list[str] = []
    for m in TOKEN_RE.finditer(text.lower()):
        s = m.group(0)
        if s.isascii():
            # 英文、数字保持完整的词/数字串。
            out.append(s)
        elif len(s) == 1:
            # 单字没有相邻字，直接保留为 unigram。
            out.append(s)
        else:
            # 中文连续串取所有相邻两字，避免依赖外部中文分词器。
            out.extend(s[i:i + 2] for i in range(len(s) - 1))
    return out


def load_chunks(path: str | Path | None = None) -> list[dict]:
    """逐行读取 chunks.jsonl；每行是一个 chunk 的完整字典。"""
    p = Path(path) if path else config.CHUNKS_PATH
    with p.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_qa(path: str | Path | None = None) -> list[dict]:
    """逐行读取评测题 qa_set.jsonl。"""
    p = Path(path) if path else config.QA_PATH
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def l2_normalize(mat: np.ndarray) -> np.ndarray:
    """按行做 L2 归一化；之后的向量点积就等价于 cosine 相似度。"""
    mat = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return mat / norms


class BM25Retriever:
    """纯 numpy/标准库 BM25；标题重复计入 title_weight 次作为轻量标题加权。"""

    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75, title_weight: int = 4):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.title_weight = title_weight
        # 把标题重复 title_weight 次，作为轻量标题加权：提到书名/篇名的块更容易被召回。
        self.doc_tokens = [tokenize(c["text"]) + tokenize(c["title"]) * title_weight for c in chunks]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avgdl = sum(self.doc_len) / max(1, len(self.doc_len))
        # 倒排索引：每个 token 记录 (chunk 行号, 在该块中的出现次数)。
        self.df: Counter[str] = Counter()
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for idx, toks in enumerate(self.doc_tokens):
            tf = Counter(toks)
            for tok, freq in tf.items():
                self.df[tok] += 1
                self.postings[tok].append((idx, freq))

    def search(self, query: str, top_k: int = 20) -> list[dict]:
        scores: dict[int, float] = defaultdict(float)
        n = len(self.chunks)
        for tok in tokenize(query):
            if tok not in self.postings:
                continue
            # BM25 的 IDF：只出现在少数 chunk 的词权重更高。
            idf = math.log(1.0 + (n - self.df[tok] + 0.5) / (self.df[tok] + 0.5))
            for idx, tf in self.postings[tok]:
                # 词频饱和度（k1）与长度归一化（b）共同控制该词的贡献。
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[idx] / self.avgdl)
                scores[idx] += idf * tf * (self.k1 + 1) / denom
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        out = []
        for idx, score in ranked:
            r = dict(self.chunks[idx])
            r["score"] = float(score)
            r["bm25_score"] = float(score)
            out.append(r)
        return out


class ChineseEmbedder:
    """fastembed + 本地 BGE-small-zh-v1.5 ONNX 模型（免 torch / 免联网下载）。"""

    def __init__(self, model_path: str | Path | None = None, threads: int | None = 8):
        from fastembed import TextEmbedding
        path = Path(model_path) if model_path else config.EMBED_MODEL_DIR
        self.path = path
        # fastembed 读取本地 ONNX 目录；不需要联网，也不需要导入 torch。
        self.model = TextEmbedding(model_name=config.EMBED_MODEL_NAME, specific_model_path=str(path),
                                   threads=threads)

    def embed_documents(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        vecs = np.asarray(list(self.model.embed(texts, batch_size=batch_size)), dtype=np.float32)
        return l2_normalize(vecs)

    def embed_query(self, query: str) -> np.ndarray:
        v = np.asarray(next(iter(self.model.query_embed([query]))), dtype=np.float32).reshape(1, -1)
        # 与文档向量保持相同长度（已经过 L2 归一化）。
        return l2_normalize(v)[0]


class RetrievalEngine:
    """加载 clean chunks、embedding 矩阵和按需加载的 reranker。

    典型用法：
        eng = RetrievalEngine(load_reranker=True)
        results = eng.retrieve("天工开物是谁写的", mode="hybrid_rerank", top_k=5)
    """

    def __init__(self, chunks: list[dict] | None = None, embeddings_path: str | Path | None = None,
                 threads: int = 8, load_reranker: bool = False, reranker_path: str | Path | None = None,
                 embedder: ChineseEmbedder | None = None):
        self.chunks = chunks if chunks is not None else load_chunks()
        # 后续评测/引用校验经常按 chunk_id 回查正文。
        self.chunk_by_id = {c["chunk_id"]: c for c in self.chunks}
        self.threads = threads
        self.bm25 = BM25Retriever(self.chunks)
        self.embeddings_path = Path(embeddings_path) if embeddings_path else config.EMBEDDINGS_PATH
        self.embeddings: np.ndarray | None = None
        if self.embeddings_path.exists():
            mats = np.load(self.embeddings_path).astype(np.float32)
            # 行数与 chunk 数必须一一对应，否则向量和 chunk_id 会错位。
            if mats.shape[0] != len(self.chunks):
                raise ValueError(f"embeddings rows {mats.shape[0]} != chunks {len(self.chunks)}")
            self.embeddings = mats
        self._embedder = embedder
        self._reranker = None
        self._reranker_path = Path(reranker_path) if reranker_path else config.RERANK_MODEL_DIR
        if load_reranker:
            self._ensure_reranker()

    # ---------- embedding ----------
    def _ensure_embedder(self):
        if self._embedder is None:
            self._embedder = ChineseEmbedder(threads=self.threads)
        return self._embedder

    def dense_rank(self, query: str, top_k: int = 30) -> list[dict]:
        """把问题编码成向量，用矩阵内积找最相似的 top_k 个 chunk。"""
        if self.embeddings is None:
            raise FileNotFoundError(
                f"未找到 {self.embeddings_path}；请先运行 python build_index.py 生成 embedding 索引"
            )
        embedder = self._ensure_embedder()
        qv = embedder.embed_query(query)
        # 文档向量已经 L2 归一化，所以内积就是 cosine 相似度。
        scores = self.embeddings @ qv
        order = np.argsort(-scores)[:top_k]
        out = []
        for idx in order:
            r = dict(self.chunks[int(idx)])
            r["score"] = float(scores[idx])
            r["dense_score"] = float(scores[idx])
            out.append(r)
        return out

    # ---------- rerank ----------
    def _ensure_reranker(self):
        if self._reranker is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            self._reranker = TextCrossEncoder(model_name=config.RERANK_MODEL_NAME,
                                              specific_model_path=str(self._reranker_path),
                                              threads=self.threads)

    def rerank_rank(self, query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
        """用 cross-encoder 对候选重新打分并排序（只处理召回得到的候选集）。"""
        self._ensure_reranker()
        # cross-encoder 同时读取 query 与候选正文，所以这里把标题也拼进去。
        docs = [f"{c['title']}\n{c['text']}" for c in candidates]
        scores = list(self._reranker.rerank(query, docs, batch_size=16))
        merged = []
        for c, s in zip(candidates, scores):
            r = dict(c)
            r["rerank_score"] = float(s)
            r["score"] = float(s)
            merged.append(r)
        merged.sort(key=lambda x: -x["rerank_score"])
        return merged[:top_k]

    # ---------- hybrid ----------
    def hybrid_rank(self, query: str, recall_k: int = 30, top_k: int = 20, rrf_k: int = 60) -> list[dict]:
        """BM25 与 Dense 各取 recall_k，按 RRF 融合后返回 top_k。"""
        bm = self.bm25.search(query, top_k=recall_k)
        de = self.dense_rank(query, top_k=recall_k)
        # 两种检索的原始分数不可直接相加；RRF 只使用排名，1/(k+rank) 越大越靠前。
        bm_rank = {r["chunk_id"]: i + 1 for i, r in enumerate(bm)}
        de_rank = {r["chunk_id"]: i + 1 for i, r in enumerate(de)}
        scores: dict[str, float] = defaultdict(float)
        base = {r["chunk_id"]: r for r in bm + de}
        for cid, rank in bm_rank.items():
            scores[cid] += 1.0 / (rrf_k + rank)
        for cid, rank in de_rank.items():
            scores[cid] += 1.0 / (rrf_k + rank)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        out = []
        for cid, s in ranked:
            r = dict(base[cid])
            r["score"] = float(s)
            r["rrf_score"] = float(s)
            r["bm25_rank"] = bm_rank.get(cid)
            r["dense_rank"] = de_rank.get(cid)
            out.append(r)
        return out

    def retrieve(self, query: str, mode: str = "hybrid_rerank", top_k: int = 5,
                 candidate_k: int = 30, recall_k: int = 40) -> list[dict]:
        """统一入口；hybrid_rerank 先取 candidate_k 候选，再重排成 top_k。"""
        if mode == "bm25":
            return self.bm25.search(query, top_k=top_k)
        if mode == "dense":
            return self.dense_rank(query, top_k=top_k)
        if mode == "hybrid":
            return self.hybrid_rank(query, recall_k=recall_k, top_k=top_k)
        if mode == "hybrid_rerank":
            cands = self.hybrid_rank(query, recall_k=recall_k, top_k=candidate_k)
            return self.rerank_rank(query, cands, top_k=top_k)
        raise ValueError(f"unknown retrieval mode: {mode}")
