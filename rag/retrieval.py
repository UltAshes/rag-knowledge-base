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

# 匹配连续的汉字块或连续的英文字母/数字块，用于简单分词
TOKEN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+|[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    """
    简单分词函数：
    - 英文/数字：按连续字母数字串整体作为一个 token；
    - 中文：连续汉字串切成字符 bigram（相邻两字），单字串保留单字。

    例如：
        "你好abc123世界" -> ["你好", "abc123", "世界"]
        "中"             -> ["中"]
        "中国人"         -> ["中国", "国人"]
    """
    out: list[str] = []

    # 用预编译正则从左到右查找所有“连续汉字块”或“连续英数块”。
    # text.lower() 让英文大小写归一化，英文 token 统一为小写。
    for m in TOKEN_RE.finditer(text.lower()):
        s = m.group(0)  # 当前匹配到的 token 原文

        if s.isascii():
            # 纯 ASCII：说明是 [A-Za-z0-9]+ 匹配到的英文/数字串，
            # 整体保留为一个 token（例如 "abc123" 不拆开）。
            out.append(s)

        elif len(s) == 1:
            # 中文单字：没有相邻字可组成 bigram，
            # 直接保留为 unigram，避免丢失信息。
            out.append(s)

        else:
            # 中文连续串（长度 >= 2）：
            # 取所有相邻两字作为 bigram，例如 "中国人" -> "中国","国人"。
            # 这样不依赖外部中文分词器，也能保留局部上下文。
            out.extend(s[i:i + 2] for i in range(len(s) - 1))

    return out


def load_chunks(path: str | Path | None = None) -> list[dict]:
    """
    逐行读取 chunks.jsonl，返回 chunk 字典列表。

    chunks.jsonl 每行是一个独立的 JSON 对象，代表一个 chunk 的完整数据。
    本函数只做“读文件 + 逐行反序列化”，不做切分、清洗或字段筛选。

    参数:
        path: chunks 文件路径，可为 str 或 pathlib.Path。
              为 None 时使用 config.CHUNKS_PATH 默认路径。

    返回:
        list[dict]: 每行 JSON 解析出的 chunk 字典，按文件中的行顺序排列。
                    空行会被忽略。
    """
    # 未显式传入路径时，回退到配置中的默认 chunks 文件路径；
    # 统一转成 Path 对象，方便后续 open 等操作。
    p = Path(path) if path else config.CHUNKS_PATH

    # 以 UTF-8 打开文件（chunks 内容通常含中文）。
    with p.open("r", encoding="utf-8") as f:
        # 逐行读取：
        # - line.strip() 过滤空行，避免 json.loads("") 报错；
        # - json.loads 把每行 JSON 反序列化为一个 dict；
        # - 列表推导按行顺序收集所有 chunk 字典。
        return [json.loads(line) for line in f if line.strip()]


def load_qa(path: str | Path | None = None) -> list[dict]:
    """
    逐行读取评测题 qa_set.jsonl，返回评测题字典列表。

    每行是一个独立的 JSON 对象，代表一道评测题（如问题、参考答案、
    期望来源文档 id、证据原文等）。本函数只做“读文件 + 切行 + 反序列化”，
    不做任何校验或筛选。

    参数:
        path: qa_set.jsonl 文件路径，可为 str 或 pathlib.Path。
              为 None 时使用 config.QA_PATH 默认路径。

    返回:
        list[dict]: 每行 JSON 解析出的评测题字典，按文件行顺序排列。
                    空行会被忽略。
    """
    # 未显式传入路径时，回退到配置中的默认评测题路径；
    # 统一转成 Path 对象，方便 read_text 等操作。
    p = Path(path) if path else config.QA_PATH

    # 一次性以 UTF-8 读入整个文件文本，再按行拆分：
    # - splitlines() 按换行符切行；
    # - if line.strip() 过滤空行，避免 json.loads("") 报错；
    # - json.loads 把每行 JSON 反序列化为一个 dict；
    # - 列表推导按行顺序收集所有评测题字典。
    return [
        json.loads(line)
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def l2_normalize(mat: np.ndarray) -> np.ndarray:
    """
    对矩阵的每一行做 L2 归一化。

    参数:
        mat: shape=(n, dim) 的向量矩阵，函数内部会转成 float32。

    返回:
        np.ndarray: 同形状、float32 的新矩阵，每行的 L2 范数约为 1。
        每行除以自身的模长；零向量用 1e-12 兜底，避免除以 0。

    归一化后，两个向量的点积就等价于 cosine 相似度。
    """
    mat = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return mat / norms


class BM25Retriever:
    """纯 numpy/标准库 BM25；标题重复计入 title_weight 次作为轻量标题加权。"""

    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75, title_weight: int = 4):
        """
        用全部 chunk 建立内存中的 BM25 倒排索引。

        参数:
            chunks: chunk 字典列表，需含 title、text 等字段。
            k1: 词频饱和度参数，越大则词频继续加分的空间越大。
            b: 文档长度归一化强度（0~1）。
            title_weight: 构建文档词袋时，把标题 token 重复几次，
                          用来给标题词一个轻量加权。

        返回:
            None。初始化后会在 self 上保存分词结果、文档长度、平均长度、
            文档频率 df 以及 token -> (行号, 词频) 的倒排表 postings。
        """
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
        """
        用 BM25 给 query 与所有 chunk 打分，返回得分最高的若干块。

        参数:
            query: 用户问题（或任意查询文本）。
            top_k: 最多返回多少个 chunk。

        返回:
            list[dict]: 按分数从高到低排序的 chunk 拷贝；每个 dict 在原字段
            之外添加 score 与 bm25_score。同分时按 chunk 在 chunks 中的行号
            升序排列；没有任何词命中时返回空列表。
        """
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
        """
        加载本地的 BGE-small-zh-v1.5 embedding 模型。

        参数:
            model_path: 本地模型目录；为 None 时使用 config.EMBED_MODEL_DIR。
            threads: ONNX 推理使用的线程数。

        返回:
            None。模型对象保存在 self.model，目录保存在 self.path。
        """
        from fastembed import TextEmbedding
        path = Path(model_path) if model_path else config.EMBED_MODEL_DIR
        self.path = path
        # fastembed 读取本地 ONNX 目录；不需要联网，也不需要导入 torch。
        self.model = TextEmbedding(model_name=config.EMBED_MODEL_NAME, specific_model_path=str(path),
                                   threads=threads)

    def embed_documents(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        """
        批量编码文档文本。

        参数:
            texts: 待编码的文本列表（这里会传入“标题 + 正文”）。
            batch_size: 每次送进模型的条数。

        返回:
            np.ndarray: shape=(len(texts), dim) 的 float32 矩阵，
            每行已做 L2 归一化，行顺序与 texts 一致。
        """
        vecs = np.asarray(list(self.model.embed(texts, batch_size=batch_size)), dtype=np.float32)
        return l2_normalize(vecs)

    def embed_query(self, query: str) -> np.ndarray:
        """
        把单个查询编码成一个向量。

        参数:
            query: 查询文本。

        返回:
            np.ndarray: shape=(dim,) 的 float32 一维向量，已做 L2 归一化；
            与 embed_documents 的输出维度和向量空间一致。
        """
        v = np.asarray(next(iter(self.model.query_embed([query]))), dtype=np.float32).reshape(1, -1)
        # 与文档向量保持相同维度且处于同一向量空间（已经过 L2 归一化）。
        return l2_normalize(v)[0]


class RetrievalEngine:
    """加载 clean chunks、embedding 矩阵和按需加载的 reranker。

    典型用法：
        eng = RetrievalEngine(load_reranker=True)
        results = eng.retrieve("天工开物是谁写的", top_k=5)
    """

    def __init__(self, chunks: list[dict] | None = None, embeddings_path: str | Path | None = None,
                 threads: int = 8, load_reranker: bool = False, reranker_path: str | Path | None = None,
                 embedder: ChineseEmbedder | None = None):
        """
        组装检索所需的资源：chunk、BM25、embedding 矩阵和可选的 reranker。

        参数:
            chunks: chunk 列表；为 None 时读取 config.CHUNKS_PATH。
            embeddings_path: 已算好的向量矩阵 .npy；为 None 时用 config.EMBEDDINGS_PATH。
            threads: embedding / reranker 的推理线程数。
            load_reranker: 是否在初始化时立即加载 reranker；
                           为 False 则等第一次重排时再加载。
            reranker_path: reranker 模型目录；为 None 时用 config.RERANK_MODEL_DIR。
            embedder: 可注入的 ChineseEmbedder；为 None 时按需创建。

        异常:
            ValueError: 向量矩阵的行数与 chunk 数不一致时抛出，防止行号错位。
        """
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
        """按需创建并缓存 ChineseEmbedder，返回可用的 embedder。"""
        if self._embedder is None:
            self._embedder = ChineseEmbedder(threads=self.threads)
        return self._embedder

    def dense_rank(self, query: str, top_k: int = 30) -> list[dict]:
        """
        把问题编码成向量，用矩阵内积找最相似的 top_k 个 chunk。

        参数:
            query: 查询文本。
            top_k: 返回的 chunk 数量。

        返回:
            list[dict]: chunk 拷贝，附带 score（与每行的内积相等）。
            文档向量和查询向量都已 L2 归一化，因此内积就是 cosine。

        异常:
            FileNotFoundError: 还没有加载到 embedding 矩阵时抛出。
        """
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
        """按需创建并缓存 bge-reranker-base 的 cross-encoder。"""
        if self._reranker is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            self._reranker = TextCrossEncoder(model_name=config.RERANK_MODEL_NAME,
                                              specific_model_path=str(self._reranker_path),
                                              threads=self.threads)

    def rerank_rank(self, query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
        """
        用 cross-encoder 对候选重新打分并排序（只处理召回得到的候选集）。

        参数:
            query: 查询文本。
            candidates: 具有 title、text 等字段的候选 chunk 列表。
            top_k: 重排后保留的数量。

        返回:
            list[dict]: 候选的拷贝，按 rerank_score 从高到低排序。
            每个 dict 新增 rerank_score，并把 score 更新为同一个重排分数。
        """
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
        """
        用 RRF（Reciprocal Rank Fusion）融合 BM25 与 Dense 两路排名。

        参数:
            query: 查询文本。
            recall_k: 每一路各取多少个候选。
            top_k: 融合后返回多少个。
            rrf_k: RRF 平滑常数；每个排名累加的分数是 1/(rrf_k + rank)。

        返回:
            list[dict]: 按 rrf_score 降序排列的 chunk 拷贝，附 rrf_score、
            bm25_rank 和 dense_rank；只出现在一路的块另一个排名为 None。
        """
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

    def retrieve(self, query: str, top_k: int = 5,
                 candidate_k: int = 30, recall_k: int = 40) -> list[dict]:
        """
        主流程检索：BM25 + Dense 混合召回，再用 reranker 重排取 top_k。

        参数:
            query: 查询文本。
            top_k: 最终返回的 chunk 数量。
            candidate_k: 混合召回后送进 reranker 的候选数。
            recall_k: BM25 和 Dense 各自初步召回的块数。

        返回:
            list[dict]: 最终的 top_k 个 chunk，按 rerank_score 降序，
            保留了融合排名和最终摘要分数等字段。
        """
        cands = self.hybrid_rank(query, recall_k=recall_k, top_k=candidate_k)
        return self.rerank_rank(query, cands, top_k=top_k)
