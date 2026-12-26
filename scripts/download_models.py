# -*- coding: utf-8 -*-
"""从 ModelScope 镜像下载 fastembed 需要的中文 embedding / reranker ONNX 文件。

HF 直连不可用、hf-mirror 限流，所以改用 ModelScope 的 Xenova ONNX 仓库；
下载后按 fastembed 的模型描述目录布局存放：
  models/bge-small-zh-v1.5/model_optimized.onnx  (对应 BAAI/bge-small-zh-v1.5 描述)
  models/bge-reranker-base/onnx/model.onnx       (对应 BAAI/bge-reranker-base 描述)
"""
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
UA = {"User-Agent": "Mozilla/5.0 RAGCorpusPrep/1.0"}

# 每个模型：从哪个仓库下、落到本地哪个目录、远程文件到本地文件的重命名关系。
# fastembed 按本地目录读取 ONNX 文件，所以文件名需要和这里的目标名一致。
TASKS = [
    {
        "repo": "Xenova/bge-small-zh-v1.5",
        "dest": MODELS / "bge-small-zh-v1.5",
        "files": {
            "config.json": "config.json",
            "tokenizer.json": "tokenizer.json",
            "tokenizer_config.json": "tokenizer_config.json",
            "special_tokens_map.json": "special_tokens_map.json",
            "onnx/model.onnx": "model_optimized.onnx",
        },
    },
    {
        "repo": "Xenova/bge-reranker-base",
        "dest": MODELS / "bge-reranker-base",
        "files": {
            "config.json": "config.json",
            "tokenizer.json": "tokenizer.json",
            "tokenizer_config.json": "tokenizer_config.json",
            "special_tokens_map.json": "special_tokens_map.json",
            "sentencepiece.bpe.model": "sentencepiece.bpe.model",
            "onnx/model_quantized.onnx": "onnx/model.onnx",
        },
    },
]


def repo_sizes(repo):
    """
    向 ModelScope 查询一个仓库的文件清单。

    参数:
        repo: 形如 "Xenova/bge-small-zh-v1.5" 的仓库名。

    返回:
        dict: 仓库内文件路径 -> 字节数，用于判断本地文件是否完整。
    """
    u = f"https://modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Recursive=True"
    req = urllib.request.Request(u, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read().decode("utf-8"))
    return {f["Path"]: f.get("Size") or 0 for f in data["Data"]["Files"] if f["Type"] == "blob"}


def download(repo, path, dest, expected):
    """
    流式下载单个模型文件，校验大小后再改名到正式路径。

    参数:
        repo: ModelScope 仓库名。
        path: 仓库中的远程文件路径。
        dest: 本地目标路径。
        expected: 期望的文件字节数；为 0 表示远程没有提供大小，跳过大小判断。

    返回:
        None。本地文件已存在且大小正确时直接跳过；否则先写 .part，
        只有大小校验通过才替换成正式文件，异常时清理 .part 并重新抛出。
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == expected and expected > 0:
        print(f"  exists {path} ({expected/1e6:.1f} MB)")
        return
    url = f"https://modelscope.cn/models/{repo}/resolve/master/{path}"
    print(f"  downloading {url} -> {dest}")
    t0 = time.time()
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
            total = 0
            last = time.time()
            while True:
                b = r.read(1024 * 1024)
                if not b:
                    break
                f.write(b)
                total += len(b)
                if time.time() - last > 15:
                    print(f"    {total/1e6:.1f} / {expected/1e6:.1f} MB")
                    last = time.time()
        if expected and tmp.stat().st_size != expected:
            raise RuntimeError(f"size mismatch {tmp.stat().st_size} != {expected}")
        tmp.replace(dest)
        print(f"  ok {dest.stat().st_size/1e6:.1f} MB in {time.time()-t0:.1f}s")
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def main():
    """
    下载 embedding 和 reranker 所需的 ONNX 与 tokenizer 文件。

    参数:
        无。目标仓库、本地目录与文件重命名规则来自模块级 TASKS。

    返回:
        None。所有文件都放到 models/ 下对应目录；已完整的文件自动跳过。
    """
    MODELS.mkdir(exist_ok=True)
    for task in TASKS:
        sizes = repo_sizes(task["repo"])
        print("REPO", task["repo"], "->", task["dest"])
        for remote, local in task["files"].items():
            if remote not in sizes:
                raise KeyError(f"{remote} not found in {task['repo']}")
            download(task["repo"], remote, task["dest"] / local, sizes[remote])
    print("done")


if __name__ == "__main__":
    main()
