"""Generalized output-projection (lm_head) extractor for the three-model book.

For each model, streams the single [vocab x hidden] lm_head tensor out of its
safetensors WITHOUT loading the model, converts bf16->fp32 by hand, L2-normalises
rows (so cosine = dot), and saves emb_<id>.f16.npy.

Handles three sources:
  local_file  - one safetensors file on disk (byte offsets known from its header)
  remote      - a safetensors shard on the HF CDN, read via HTTP Range requests

For tied models (Gemma) lm_head == embed_tokens; we reuse the existing matrix.
"""
from __future__ import annotations

import json
import os
import struct
import sys
import urllib.request

import numpy as np

CHUNK_ROWS = 8192


def read_range_local(path, a, b):
    with open(path, "rb") as f:
        f.seek(a)
        return f.read(b - a + 1)


def read_range_remote(url, a, b):
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
    return urllib.request.urlopen(req, timeout=180).read()


def header(reader):
    n = struct.unpack("<Q", reader(0, 7))[0]
    return json.loads(reader(8, 8 + n - 1)), 8 + n


def bf16_to_fp32(raw):
    u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
    return (u16 << 16).view(np.float32)


def extract(spec, out):
    if spec["kind"] == "local_file":
        reader = lambda a, b: read_range_local(spec["path"], a, b)
    else:
        reader = lambda a, b: read_range_remote(spec["url"], a, b)

    hdr, base = header(reader)
    meta = hdr[spec["tensor"]]
    assert meta["dtype"] == "BF16", meta["dtype"]
    rows, cols = meta["shape"]
    off0, off1 = meta["data_offsets"]
    row_bytes = cols * 2

    mat = np.empty((rows, cols), dtype=np.float16)
    for s in range(0, rows, CHUNK_ROWS):
        e = min(s + CHUNK_ROWS, rows)
        a = base + off0 + s * row_bytes
        b = base + off0 + e * row_bytes - 1
        block = bf16_to_fp32(reader(a, b)).reshape(e - s, cols)
        nrm = np.linalg.norm(block, axis=1, keepdims=True)
        nrm[nrm == 0] = 1.0
        mat[s:e] = (block / nrm).astype(np.float16)
        print(f"    {out}: rows {s:>7}-{e:>7}/{rows}", end="\r")
    np.save(out, mat)
    print(f"\n  saved {out} shape={mat.shape} ({os.path.getsize(out)/1e9:.2f} GB)")


HUB = os.path.expanduser("~/.cache/huggingface/hub")


def qwen_shard():
    import glob
    snap = glob.glob(f"{HUB}/models--Qwen--Qwen3.6-35B-A3B/snapshots/*")[0]
    idx = json.load(open(f"{snap}/model.safetensors.index.json"))["weight_map"]
    return os.path.join(snap, idx["lm_head.weight"]), "lm_head.weight"


SPECS = {}


def build_specs():
    qpath, qkey = qwen_shard()
    SPECS["qwen"] = {"kind": "local_file", "path": qpath, "tensor": qkey}
    SPECS["ministral"] = {
        "kind": "remote",
        "url": "https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512/"
               "resolve/main/model-00001-of-00004.safetensors",
        "tensor": "language_model.lm_head.weight",
    }


if __name__ == "__main__":
    build_specs()
    targets = sys.argv[1:] or ["qwen", "ministral"]
    for t in targets:
        print(f"[{t}] extracting lm_head ...")
        extract(SPECS[t], f"emb_{t}.f16.npy")
