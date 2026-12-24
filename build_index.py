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
    config.ARTIFACTS.mkdir(exist_ok=True)
    chunks = load_chunks()
    print(f"chunks: {len(chunks)}")
    embedder = ChineseEmbedder(threads=8)
    texts = [f"{c['title']}\n{c['text']}" for c in chunks]
    t0 = time.time()
    vecs = embedder.embed_documents(texts, batch_size=16)
    secs = round(time.time() - t0, 2)
    vecs = l2_normalize(vecs)
    norms = np.linalg.norm(vecs, axis=1)
    assert vecs.shape == (len(chunks), 512), vecs.shape
    assert np.allclose(norms, 1.0, atol=1e-4)
    np.save(config.EMBEDDINGS_PATH, vecs.astype(np.float32))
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
