"""Extract the tied token-embedding / output-projection matrix from the
gemma-4-12b safetensors WITHOUT torch or loading the 12B model.

We locate the single tensor `model.language_model.embed_tokens.weight`
([262144, 3840] bf16) via the safetensors header, stream its bytes, convert
bf16->fp32 by widening into the high 16 bits, L2-normalize each row, and save
as float16 (~2GB). Normalized rows make cosine similarity a plain dot product.
"""
from __future__ import annotations

import json
import os
import struct

import numpy as np

from harness import snapshot_dir

TENSOR = "model.language_model.embed_tokens.weight"
OUT = "embeddings.f16.npy"
CHUNK = 16384  # rows per chunk


def bf16_to_fp32(raw: bytes) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
    u32 = u16 << 16
    return u32.view(np.float32)


def main() -> None:
    path = os.path.join(snapshot_dir(), "model.safetensors")
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen))
        data_start = 8 + hlen
        meta = header[TENSOR]
        assert meta["dtype"] == "BF16", meta["dtype"]
        rows, cols = meta["shape"]
        off0, off1 = meta["data_offsets"]

        out = np.empty((rows, cols), dtype=np.float16)
        row_bytes = cols * 2
        for start in range(0, rows, CHUNK):
            end = min(start + CHUNK, rows)
            f.seek(data_start + off0 + start * row_bytes)
            raw = f.read((end - start) * row_bytes)
            block = bf16_to_fp32(raw).reshape(end - start, cols)
            norm = np.linalg.norm(block, axis=1, keepdims=True)
            norm[norm == 0] = 1.0
            out[start:end] = (block / norm).astype(np.float16)
            print(f"  rows {start:>6}-{end:>6}", end="\r")
    np.save(OUT, out)
    print(f"\nsaved {OUT}  shape={out.shape} dtype={out.dtype} "
          f"({os.path.getsize(OUT)/1e9:.2f} GB)")


if __name__ == "__main__":
    main()
