#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从 clean_corpus/chunks.jsonl 计算 BGE-small-zh-v1.5 embedding，保存为 numpy 索引。

用法（项目 venv）：  python build_index.py
"""
import json
import time

import numpy as np

from rag import config
from rag.retrieval import ChineseEmbedder, load_chunks, l2_normalize


def main():
    """
    构建并保存全部 chunk 的 embedding 索引。

    参数:
        无。从 config.CHUNKS_PATH 读取 chunk，将标题与正文一起编码。

    返回:
        None。写出 artifacts/chunk_embeddings.npy（float32、L2 归一化）、
        chunk_ids.json（行号到 chunk_id 的对齐）和 index_meta.json（元信息）。

    异常:
        AssertionError: 向量形状不是 (n_chunks, 512) 或未归一化时抛出，
                         避免写出错位/不可用的索引。
    """
    config.ARTIFACTS.mkdir(exist_ok=True)
    chunks = load_chunks()
    print(f"chunks: {len(chunks)}")
    embedder = ChineseEmbedder(threads=8)
    # 把标题并进被编码的文本：chunk 正文里不一定重复出现书名，标题是重要检索信号。
    texts = [f"{c['title']}\n{c['text']}" for c in chunks]
    t0 = time.time()
    vecs = embedder.embed_documents(texts, batch_size=16)
    secs = round(time.time() - t0, 2)
    # 统一做 L2 归一化，检索时可直接用矩阵内积代替 cos 计算。
    vecs = l2_normalize(vecs)
    norms = np.linalg.norm(vecs, axis=1)
    # 保存前先确认行数、维度、归一化都正确，避免生成一个索引错位的文件。
    assert vecs.shape == (len(chunks), 512), vecs.shape
    assert np.allclose(norms, 1.0, atol=1e-4)
    np.save(config.EMBEDDINGS_PATH, vecs.astype(np.float32))
    # 行号与 chunk_id 的对应关系必须一起保存；只保存向量矩阵是无法回查原文的。
    config.CHUNK_IDS_PATH.write_text(
        json.dumps([c["chunk_id"] for c in chunks], ensure_ascii=False, indent=1), encoding="utf-8"
    )
    meta = {
        "embedding_model": config.EMBED_MODEL_NAME,
        "dim": int(vecs.shape[1]),
        "n_chunks": int(vecs.shape[0]),
        "normalized": True,
        "metric": "cosine",
        "embed_text": "title + '\\n' + chunk.text",
        "query_embedding": "fastembed TextEmbedding.query_embed",
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "embed_seconds": secs,
    }
    config.INDEX_META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {config.EMBEDDINGS_PATH.name}: shape={vecs.shape}, time={secs}s")


if __name__ == "__main__":
    main()
