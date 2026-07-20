"""Shared core for the three-model book: registry, loaders, concept pooling.

The comparison is done at the CONCEPT level. A concept (an emoji or a word) is
represented in each model by encoding its string with that model's tokenizer and
mean-pooling the (row-normalised) lm_head vectors of its constituent tokens, then
renormalising. This makes three very different tokenizers directly comparable in
their own output-projection geometry.
"""
from __future__ import annotations

import glob
import os
from functools import lru_cache

import numpy as np
from tokenizers import Tokenizer

HUB = os.path.expanduser("~/.cache/huggingface/hub")


def _snap(repo_dir):
    return glob.glob(f"{HUB}/{repo_dir}/snapshots/*")[0]


MODELS = {
    "gemma": {
        "name": "Gemma 4 · 12B", "maker": "Google DeepMind", "params": "12B dense",
        "tokenizer": "SentencePiece", "release": "Jun 2026",
        "vocab": 262144, "hidden": 3840,
        "snapshot": _snap("models--google--gemma-4-12b-it"),
        "matrix": "embeddings.f16.npy",   # tied: lm_head == embed_tokens
        "accent": "#e0a53a",
    },
    "qwen": {
        "name": "Qwen 3.6 · 35B-A3B", "maker": "Alibaba Qwen", "params": "35B MoE · 3B active",
        "tokenizer": "byte-level BPE", "release": "2026",
        "vocab": 248320, "hidden": 2048,
        "snapshot": _snap("models--Qwen--Qwen3.6-35B-A3B"),
        "matrix": "emb_qwen.f16.npy",
        "accent": "#7c5cff",
    },
    "ministral": {
        "name": "Ministral 3 · 14B", "maker": "Mistral AI", "params": "14B dense",
        "tokenizer": "Tekken (byte-BPE)", "release": "Dec 2025",
        "vocab": 131072, "hidden": 5120,
        "snapshot": "models/ministral-3-14b",
        "matrix": "emb_ministral.f16.npy",
        "accent": "#ff6b4a",
    },
}
ORDER = ["gemma", "qwen", "ministral"]


@lru_cache(maxsize=None)
def tokenizer(model_id) -> Tokenizer:
    return Tokenizer.from_file(os.path.join(MODELS[model_id]["snapshot"], "tokenizer.json"))


@lru_cache(maxsize=None)
def matrix(model_id):
    return np.load(MODELS[model_id]["matrix"], mmap_mode="r")


def pool(model_id, strings, add_prefix_space=True):
    """Concept vectors [len(strings), hidden], row-normalised."""
    tok = tokenizer(model_id)
    M = matrix(model_id)
    hidden = M.shape[1]
    # a leading space makes byte-level BPE treat the word as a standalone word,
    # matching how it appears mid-text; harmless for SentencePiece.
    prepped = [(" " + s if add_prefix_space else s) for s in strings]
    encs = tok.encode_batch(prepped, add_special_tokens=False)
    out = np.zeros((len(strings), hidden), dtype=np.float32)
    for i, e in enumerate(encs):
        ids = e.ids
        if not ids:
            continue
        rows = np.asarray(M[ids], dtype=np.float32)
        v = rows.mean(0)
        n = np.linalg.norm(v)
        out[i] = v / n if n else v
    return out


def token_surface(model_id, ids):
    """Decode each token id to its surface string (tokenizer-correct)."""
    tok = tokenizer(model_id)
    return [tok.decode([i]) for i in ids]
