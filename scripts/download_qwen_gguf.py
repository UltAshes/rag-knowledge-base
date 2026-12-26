# -*- coding: utf-8 -*-
"""从 ModelScope 下载 Qwen2.5-7B-Instruct 的 Q4_K_M GGUF（两个分片）。"""
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "Qwen/Qwen2.5-7B-Instruct-GGUF"
DEST = ROOT / "models" / "Qwen2.5-7B-Instruct-GGUF"
FILES = [
    ("qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf", 3993201344),
    ("qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf", 689872288),
]
UA = {"User-Agent": "Mozilla/5.0 RAGCorpusPrep/1.0"}


def main():
    """
    下载 Qwen2.5-7B-Instruct Q4_K_M 的两个 GGUF 分片。

    参数:
        无。下载仓库与文件大小来自模块级 REPO、FILES，目标为 models/ 下
        的 Qwen2.5-7B-Instruct-GGUF 目录。

    返回:
        None。已存在且大小正确的分片会跳过；新分片先写 .part，
        校验字节数后才改名，方便中断后重试。
    """
    DEST.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES:
        dest = DEST / name
        # 已下载且大小正确的分片直接跳过，支持中断后重新运行。
        if dest.exists() and dest.stat().st_size == expected:
            print("exists", name, flush=True); continue
        tmp = dest.with_suffix(dest.suffix + ".part")
        url = f"https://modelscope.cn/models/{REPO}/resolve/master/{name}"
        print("downloading", name, expected/1e9, "GB", flush=True)
        t0 = time.time(); total = 0; last = time.time()
        # 分块流式写入 .part 文件，每 15 秒打印一次进度。
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r, open(tmp, "wb") as f:
            while True:
                b = r.read(4 * 1024 * 1024)
                if not b:
                    break
                f.write(b); total += len(b)
                if time.time() - last > 15:
                    print(f"  {total/1e9:.2f}/{expected/1e9:.2f} GB  {total/1e6/(time.time()-t0):.1f} MB/s", flush=True)
                    last = time.time()
        if tmp.stat().st_size != expected:
            raise RuntimeError(f"size mismatch {tmp.stat().st_size} != {expected}")
        # 长度校验通过后才改名；否则下次会重新下载。
        tmp.replace(dest)
        print("ok", name, f"{time.time()-t0:.1f}s", flush=True)
    print("done")


if __name__ == "__main__":
    main()
