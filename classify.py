"""Classify every Gemma-4 output token.

Produces:
  - category: coarse bucket (special/byte/whitespace/number/punct/emoji/word/...)
  - script:   dominant Unicode script for letter-bearing tokens
  - flags:    leading_space, has_emoji, is_added(special/unused/reserved)

Writes a compact per-token table to tokens.jsonl and an aggregate summary
to summary.json.
"""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict

import emoji as emojilib

from harness import load_vocab, config, TokenInfo

SPECIAL_RE = re.compile(r"^<.*>$")          # <pad>, <bos>, <unused42>, <|channel>, ...
BYTE_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")


def dominant_script(text: str) -> str | None:
    """First-word-of-unicode-name script for the most common letter."""
    counts: Counter[str] = Counter()
    for ch in text:
        if not ch.isalpha():
            continue
        try:
            name = unicodedata.name(ch)
        except ValueError:
            continue
        # name like "CYRILLIC SMALL LETTER A", "CJK UNIFIED IDEOGRAPH-..."
        head = name.split(" ")[0]
        script = {
            "CJK": "Han", "HIRAGANA": "Hiragana", "KATAKANA": "Katakana",
            "HANGUL": "Hangul", "LATIN": "Latin", "CYRILLIC": "Cyrillic",
            "GREEK": "Greek", "ARABIC": "Arabic", "HEBREW": "Hebrew",
            "DEVANAGARI": "Devanagari", "THAI": "Thai", "BENGALI": "Bengali",
            "TAMIL": "Tamil", "TELUGU": "Telugu", "KANNADA": "Kannada",
            "MALAYALAM": "Malayalam", "GEORGIAN": "Georgian",
            "ARMENIAN": "Armenian", "ETHIOPIC": "Ethiopic", "KHMER": "Khmer",
            "LAO": "Lao", "MYANMAR": "Myanmar", "SINHALA": "Sinhala",
            "TIBETAN": "Tibetan", "GUJARATI": "Gujarati",
            "GURMUKHI": "Gurmukhi", "ORIYA": "Oriya",
        }.get(head, head.title())
        counts[script] += 1
    if not counts:
        return None
    return counts.most_common(1)[0][0]


def classify(t: TokenInfo) -> dict:
    piece, text = t.piece, t.text
    core = text.strip()  # strip the leading-space marker's space
    has_emoji = emojilib.emoji_count(text) > 0

    # order matters
    if BYTE_RE.match(piece):
        cat = "byte"
    elif SPECIAL_RE.match(piece) and piece not in ("<", ">"):
        cat = "special"
    elif core == "":
        cat = "whitespace"
    elif has_emoji:
        cat = "emoji"
    elif any(c.isdigit() for c in core) and all(
        c.isdigit() or c in ".,_- " for c in core
    ):
        cat = "number"
    elif all(not c.isalnum() for c in core):
        cat = "punct"
    else:
        cat = "word"

    script = dominant_script(core) if cat in ("word", "emoji") else None

    return {
        "id": t.id,
        "piece": piece,
        "text": text,
        "cat": cat,
        "script": script,
        "lead": t.leading_space,
        "emoji": has_emoji,
    }


def main() -> None:
    vocab = load_vocab()
    rows = [classify(t) for t in vocab]

    with open("tokens.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    cat_counts = Counter(r["cat"] for r in rows)
    script_counts = Counter(r["script"] for r in rows if r["script"])
    lead = sum(r["lead"] for r in rows)
    emoji_toks = sum(r["emoji"] for r in rows)

    summary = {
        "model": config()["architectures"][0],
        "vocab_size": len(rows),
        "categories": dict(cat_counts.most_common()),
        "scripts": dict(script_counts.most_common()),
        "leading_space_tokens": lead,
        "emoji_bearing_tokens": emoji_toks,
    }
    with open("summary.json", "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"classified {len(rows)} tokens -> tokens.jsonl")
    print("\n== categories ==")
    for k, v in cat_counts.most_common():
        print(f"  {k:12} {v:>7}  {100*v/len(rows):5.1f}%")
    print("\n== scripts (letter-bearing) ==")
    for k, v in script_counts.most_common(20):
        print(f"  {k:12} {v:>7}")
    print(f"\nleading-space tokens: {lead}  ({100*lead/len(rows):.1f}%)")
    print(f"emoji-bearing tokens: {emoji_toks}")


if __name__ == "__main__":
    main()
