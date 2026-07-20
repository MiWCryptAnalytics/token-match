"""Cross-model comparison: quantify how well each model grounds emoji glyphs.

The Grounding Test: for emoji with an unambiguous meaning word, where does that
meaning word rank among 40,000 words by cosine to the emoji, in each model's
space? A grounded model ranks 'love' at the very top for ❤️; an ungrounded one
ranks it near random (~50th percentile).

Also: emoji-family coherence, and the census spectrum.
"""
from __future__ import annotations

import json
import numpy as np
import core

CON = json.load(open("concepts.json"))
W_TXT = [w["w"] for w in CON["words"]]
W_INDEX = {w: i for i, w in enumerate(W_TXT)}

# emoji -> its single canonical meaning word (must exist in the 40k word list)
MEANING = {
    "❤️": "love", "🐶": "dog", "🐱": "cat", "🔥": "fire", "☕": "coffee",
    "⚽": "soccer", "🎸": "guitar", "🧠": "brain", "💰": "money", "🚗": "car",
    "🌊": "ocean", "⛪": "church", "🎮": "game", "📷": "camera", "🍺": "beer",
    "🎵": "music", "🌧": "rain", "⭐": "star", "🐟": "fish", "🌲": "tree",
    "🏠": "house", "👶": "baby", "🔫": "gun", "💉": "injection", "🎨": "painting",
    "🏥": "hospital", "📚": "book", "🍎": "apple", "🌙": "moon", "🐝": "bee",
    "🐍": "snake", "🎂": "cake", "🚀": "rocket", "💧": "water", "🔑": "key",
    "🎁": "gift", "✈": "flight", "🏀": "basketball", "🍕": "pizza", "🐘": "elephant",
}
FAMILIES = {
    "hearts": ["❤️", "💙", "💚", "💛", "💜", "🧡", "🖤"],
    "animals": ["🐶", "🐱", "🐭", "🐰", "🦊", "🐻", "🐼", "🐨"],
    "food": ["🍎", "🍕", "🍔", "🍰", "🍜", "🍣", "🥗"],
    "faces": ["😀", "😂", "😊", "😍", "😭", "😡", "😴"],
}


def analyze(model_id):
    W = core.pool(model_id, W_TXT)
    pairs = list(MEANING.items())
    Eg = core.pool(model_id, [e for e, _ in pairs], add_prefix_space=False)
    per = []
    for k, (emoji, mean_w) in enumerate(pairs):
        sims = Eg[k] @ W.T
        mi = W_INDEX[mean_w]
        pct = float((sims < sims[mi]).mean()) * 100.0
        # also the model's own top word for this emoji (content-ish)
        top = W_TXT[int(sims.argmax())]
        per.append({"e": emoji, "mean": mean_w, "pct": round(pct, 1),
                    "cos": round(float(sims[mi]), 3), "top": top})
    grounding = round(float(np.mean([p["pct"] for p in per])), 1)

    # family coherence: within minus cross
    fam_vecs = {f: core.pool(model_id, es, add_prefix_space=False) for f, es in FAMILIES.items()}
    within = []
    for f, V in fam_vecs.items():
        s = V @ V.T
        within.append(float(s[~np.eye(len(s), dtype=bool)].mean()))
    allv = np.vstack(list(fam_vecs.values()))
    sizes = [len(v) for v in fam_vecs.values()]
    Sall = allv @ allv.T
    mask = np.ones_like(Sall, dtype=bool)
    o = 0
    for sz in sizes:
        mask[o:o+sz, o:o+sz] = False
        o += sz
    cross = float(Sall[mask].mean())
    coherence = round(float(np.mean(within)) - cross, 3)

    return {"grounding": grounding, "coherence": coherence, "per": per}


def main():
    out = {"emoji_meaning": MEANING, "models": {}}
    for mid in core.ORDER:
        print(f"[{mid}] grounding test…")
        r = analyze(mid)
        M = core.MODELS[mid]
        out["models"][mid] = {
            "name": M["name"], "accent": M["accent"], "tokenizer": M["tokenizer"],
            "params": M["params"], "maker": M["maker"],
            **r,
        }
        print(f"  {mid}: grounding={r['grounding']}  family-coherence={r['coherence']}")
    json.dump(out, open("payload_compare.json", "w"),
              ensure_ascii=False, separators=(",", ":"))
    # report a few emoji across models
    print("\n== meaning-word percentile per emoji ==")
    print(f"{'emoji':6} {'means':10}", *[f"{m:>10}" for m in core.ORDER])
    per0 = out["models"]["gemma"]["per"]
    for k in range(min(12, len(per0))):
        e = per0[k]["e"]; mw = per0[k]["mean"]
        vals = [out["models"][m]["per"][k]["pct"] for m in core.ORDER]
        print(f"{e:6} {mw:10}", *[f"{v:>10.1f}" for v in vals])


if __name__ == "__main__":
    main()
