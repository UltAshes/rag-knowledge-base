# -*- coding: utf-8 -*-
"""项目路径和模型常量。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# 最终语料和评测题。
CLEAN_CORPUS = ROOT / "clean_corpus"
CHUNKS_PATH = CLEAN_CORPUS / "chunks.jsonl"
QA_PATH = ROOT / "eval" / "qa_set.jsonl"
# 预先算好的向量索引：矩阵的每一行与 chunk_ids.json 一一对应。
ARTIFACTS = ROOT / "artifacts"
EMBEDDINGS_PATH = ARTIFACTS / "chunk_embeddings.npy"
CHUNK_IDS_PATH = ARTIFACTS / "chunk_ids.json"
INDEX_META_PATH = ARTIFACTS / "index_meta.json"
# 本地模型目录；权重不随仓库分发，由 scripts/download_*.py 下载。
MODELS_DIR = ROOT / "models"
EMBED_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
EMBED_MODEL_DIR = MODELS_DIR / "bge-small-zh-v1.5"
RERANK_MODEL_NAME = "BAAI/bge-reranker-base"
RERANK_MODEL_DIR = MODELS_DIR / "bge-reranker-base"
LLM_GGUF_DIR = MODELS_DIR / "Qwen2.5-7B-Instruct-GGUF"
# 输出目录：逐题答案 answers_gpu_50.jsonl 与人工评审表 manual_review_50.xlsx。
RESULTS_DIR = ROOT / "eval" / "results"
