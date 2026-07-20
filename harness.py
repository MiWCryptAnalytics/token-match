"""Gemma-4 token harness.

Loads the tokenizer for google/gemma-4-12b-it straight from the cached
tokenizer.json (bypassing the brand-new `gemma4_unified` arch that the
installed transformers may not know about) and exposes the full output
vocabulary plus decoded surface forms.

The point of entry is `load_vocab()`, which returns a list of TokenInfo.
"""
from __future__ import annotations

import json
import os
import glob
from dataclasses import dataclass, asdict
from functools import lru_cache

from tokenizers import Tokenizer

CACHE = os.path.expanduser(
    "~/.cache/huggingface/hub/models--google--gemma-4-12b-it/snapshots"
)


@lru_cache(maxsize=1)
def snapshot_dir() -> str:
    dirs = glob.glob(os.path.join(CACHE, "*"))
    dirs = [d for d in dirs if os.path.isdir(d)]
    if not dirs:
        raise FileNotFoundError(f"no snapshot under {CACHE}")
    return dirs[0]


@lru_cache(maxsize=1)
def config() -> dict:
    with open(os.path.join(snapshot_dir(), "config.json")) as f:
        return json.load(f)


@lru_cache(maxsize=1)
def tokenizer() -> Tokenizer:
    return Tokenizer.from_file(os.path.join(snapshot_dir(), "tokenizer.json"))


@dataclass
class TokenInfo:
    id: int
    piece: str          # raw vocab piece, e.g. "▁hello" or a byte token "<0x0A>"
    text: str           # decoded surface form ("hello", "\n", ...)
    leading_space: bool  # piece began with the ▁ word-boundary marker


# Gemma/SentencePiece word-boundary marker
SPACE_MARK = "▁"  # ▁


def decode_piece(piece: str) -> str:
    """Best-effort surface form of a single vocab piece."""
    # byte-fallback tokens like <0x0A>
    if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
        try:
            return bytes([int(piece[3:5], 16)]).decode("latin-1")
        except ValueError:
            pass
    return piece.replace(SPACE_MARK, " ")


def load_vocab() -> list[TokenInfo]:
    tok = tokenizer()
    vocab = tok.get_vocab()  # piece -> id
    out: list[TokenInfo] = [None] * (max(vocab.values()) + 1)
    for piece, idx in vocab.items():
        out[idx] = TokenInfo(
            id=idx,
            piece=piece,
            text=decode_piece(piece),
            leading_space=piece.startswith(SPACE_MARK),
        )
    # a handful of ids may be gaps (reserved); drop Nones
    return [t for t in out if t is not None]


if __name__ == "__main__":
    cfg = config()
    vocab = load_vocab()
    declared = cfg["text_config"]["vocab_size"]
    print(f"model: {cfg['architectures'][0]}  model_type={cfg['model_type']}")
    print(f"declared vocab_size: {declared}")
    print(f"tokenizer entries:   {len(vocab)}")
    print(f"max id:              {max(t.id for t in vocab)}")
    print("\nsample pieces:")
    for t in vocab[:5] + vocab[100:105]:
        print(f"  {t.id:>6}  piece={t.piece!r:20} text={t.text!r}")
    print("\nsome word tokens:")
    shown = 0
    for t in vocab:
        if t.leading_space and t.text.strip().isalpha() and len(t.text) > 4:
            print(f"  {t.id:>6}  {t.text!r}")
            shown += 1
            if shown >= 6:
                break
