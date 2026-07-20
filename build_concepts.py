"""Build the shared, model-independent concept set: the same emoji and words
embedded into every model. WordNet metadata (domain, specificity) is attached
here once and reused across all three analyses.
"""
from __future__ import annotations

import json
from nltk.corpus import wordnet as wn

# ---- WordNet domain / specificity (shared with the single-model search) ----
DOMAIN_PRIORITY = ["animal", "plant", "food", "body", "artifact", "object",
    "substance", "shape", "person", "location", "phenomenon", "communication",
    "possession", "quantity", "group", "cognition", "act", "event", "process",
    "state", "attribute", "feeling", "relation", "time", "motive"]
PRIO = {d: i for i, d in enumerate(DOMAIN_PRIORITY)}
CONCRETE = {"animal", "plant", "food", "body", "artifact", "object",
            "substance", "shape", "phenomenon"}
GENERIC = set("""
work set return end car man hand test char sub port leg side food can part back
form system person case col need want run pass change base line point kind sort
lot bit way top thing stuff area unit type group level state order class field
value term rate list plan view site page post link mark note face head foot body
ground water fire air light sound name word number char para res cur doe men
import current output input fore sens chang config param temp func elem buff init
""".split())


def domain(w):
    ss = wn.synsets(w, pos=wn.NOUN)
    if not ss:
        return None
    return min({s.lexname().split(".")[1] for s in ss}, key=lambda d: PRIO.get(d, 999))


def spec(w):
    ss = wn.synsets(w, pos=wn.NOUN)
    if not ss:
        return (False, 0, 0, False)
    cp = ss[0].lexname().split(".")[1] in CONCRETE
    nverb = len(wn.synsets(w, pos=wn.VERB))
    nadj = len(wn.synsets(w, pos=wn.ADJ)) + len(wn.synsets(w, pos=wn.ADJ_SAT))
    return (cp, ss[0].min_depth(), len(ss), len(ss) >= nverb + nadj)


def main():
    A = json.load(open("analysis.json"))
    emoji = [{"c": e["emoji"], "name": e["name"]} for e in A["emojis"]]

    rows = [json.loads(l) for l in open("tokens.jsonl")]
    words = {}
    for r in rows:
        if r["cat"] != "word" or not r["lead"] or r["script"] != "Latin":
            continue
        w = r["text"].strip()
        if not (w.isascii() and w.isalpha() and w.islower() and 3 <= len(w) <= 15):
            continue
        if w in words:
            continue
        words[w] = r["id"]
    # cap to the 40k most frequent (lowest id) for tractable pooling
    items = sorted(words.items(), key=lambda kv: kv[1])[:40000]

    out_words = []
    for w, wid in items:
        d = domain(w)
        cp, depth, ns, nd = spec(w)
        out_words.append({"w": w, "id": wid, "d": d, "noun": d is not None,
                          "cp": cp, "depth": depth, "ns": ns, "nd": nd,
                          "gen": w in GENERIC})

    json.dump({"emoji": emoji, "words": out_words}, open("concepts.json", "w"),
              ensure_ascii=False, separators=(",", ":"))
    nn = sum(1 for x in out_words if x["noun"])
    print(f"concepts.json: {len(emoji)} emoji, {len(out_words)} words ({nn} WordNet nouns)")


if __name__ == "__main__":
    main()
