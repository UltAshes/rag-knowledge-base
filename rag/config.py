# -*- coding: utf-8 -*-
"""项目路径和模型常量。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLEAN_CORPUS = ROOT / "clean_corpus"
CHUNKS_PATH = CLEAN_CORPUS / "chunks.jsonl"
DOCS_PATH = CLEAN_CORPUS / "documents.jsonl"
QA_PATH = ROOT / "eval" / "qa_set.jsonl"
ARTIFACTS = ROOT / "artifacts"
INDEX_DIR = ARTIFACTS
EMBEDDINGS_PATH = ARTIFACTS / "chunk_embeddings.npy"
CHUNK_IDS_PATH = ARTIFACTS / "chunk_ids.json"
INDEX_META_PATH = ARTIFACTS / "index_meta.json"
MODELS_DIR = ROOT / "models"
EMBED_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
EMBED_MODEL_DIR = MODELS_DIR / "bge-small-zh-v1.5"
RERANK_MODEL_NAME = "BAAI/bge-reranker-base"
RERANK_MODEL_DIR = MODELS_DIR / "bge-reranker-base"
LLM_DIR = MODELS_DIR / "Qwen2.5-1.5B-Instruct"
LLM_GGUF_DIR = MODELS_DIR / "Qwen2.5-7B-Instruct-GGUF"
RESULTS_DIR = ROOT / "eval" / "results"
