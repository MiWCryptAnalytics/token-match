"""Push the new-emoji search: find CONCRETE concepts Gemma knows but that no
emoji covers, grouped by WordNet semantic domain.

Old method ("far from every emoji") could only ever surface *abstract* gaps,
because distance-from-emoji is essentially a definition of abstractness. Here we
use WordNet lexnames (noun.animal / noun.food / noun.artifact ...) as an
independent domain signal, then within each domain measure emoji coverage:
  covered      best-emoji cosine >= COVER_HI
  near-miss    COVER_LO <= best < COVER_HI  (an emoji is close but not it)
  uncharted    best < COVER_LO              (no emoji nearby at all)

Outputs new_emoji.json for the artifact.
"""
from __future__ import annotations

import json
import numpy as np
from nltk.corpus import wordnet as wn

from harness import load_vocab

E = np.load("embeddings.f16.npy", mmap_mode="r")

# concrete, pictureable domains first; abstract ones last
DOMAIN_PRIORITY = [
    "animal", "plant", "food", "body", "artifact", "object", "substance",
    "shape", "person", "location", "phenomenon", "plant",
    "communication", "possession", "quantity", "group",
    "cognition", "act", "event", "process", "state", "attribute",
    "feeling", "relation", "time", "motive",
]
PRIO = {d: i for i, d in enumerate(DOMAIN_PRIORITY)}
CONCRETE = {"animal", "plant", "food", "body", "artifact", "object",
            "substance", "shape", "phenomenon"}

DOMAIN_LABEL = {
    "animal": "Animals", "plant": "Plants & fungi", "food": "Food & drink",
    "body": "The body", "artifact": "Tools & made things", "object": "Natural objects",
    "substance": "Materials & substances", "person": "People & roles",
    "location": "Places", "phenomenon": "Natural phenomena", "shape": "Shapes",
    "communication": "Signs & language", "cognition": "Ideas & knowledge",
    "act": "Acts & actions", "event": "Events", "process": "Processes",
    "state": "States", "attribute": "Qualities", "feeling": "Feelings",
    "group": "Groups", "quantity": "Quantities", "relation": "Relations",
    "time": "Time", "possession": "Possessions", "motive": "Motives",
}


# generic / polysemous nouns that leak into concrete domains via minor senses
GENERIC = set("""
work set return end car man hand test char sub port leg side food can part back
form system person case col need want run pass change base line point kind sort
lot bit way top thing stuff area unit type group level state order class field
value term rate list plan view site page post link mark note face head foot body
ground water fire air light sound name word number word char para res cur doe men
import current output input fore sens chang config param temp func elem buff init
""".split())


def word_domain(w: str):
    """Broad domain: concrete-favoring over all senses (for stats/probe)."""
    ss = wn.synsets(w, pos=wn.NOUN)
    if not ss:
        return None
    doms = {s.lexname().split(".")[1] for s in ss}
    return min(doms, key=lambda d: PRIO.get(d, 999))


def specificity(w: str):
    """(concrete_primary, depth, n_senses, noun_dominant) for the noun sense.

    Depth is a specificity signal: 'capybara' sits deep in the tree, 'object'
    shallow. Monosemy (few senses) marks unambiguous, picture-able concepts.
    noun_dominant kills words used mainly as verbs/adjectives ('well', 'still',
    'current') whose incidental concrete noun sense would otherwise leak in.
    """
    ss = wn.synsets(w, pos=wn.NOUN)
    if not ss:
        return (False, 0, 0, False)
    cp = ss[0].lexname().split(".")[1] in CONCRETE
    nverb = len(wn.synsets(w, pos=wn.VERB))
    nadj = len(wn.synsets(w, pos=wn.ADJ)) + len(wn.synsets(w, pos=wn.ADJ_SAT))
    noun_dom = len(ss) >= nverb + nadj
    return (cp, ss[0].min_depth(), len(ss), noun_dom)


def main() -> None:
    vocab = load_vocab()
    text = {t.id: t.text for t in vocab}
    rows = [json.loads(l) for l in open("tokens.jsonl")]

    # ---- emoji token vectors ----
    import emoji as emojilib
    seen = set(); emoji_ids = []
    for r in rows:
        if not r["emoji"]:
            continue
        core = r["text"].strip()
        lst = emojilib.emoji_list(core)
        if len(lst) == 1 and lst[0]["emoji"] == core and core not in seen:
            seen.add(core); emoji_ids.append(r["id"])
    Em = np.asarray(E[emoji_ids], dtype=np.float32)
    emoji_chr = [text[i].strip() for i in emoji_ids]
    emoji_name = [emojilib.demojize(c).strip(":").replace("_", " ") for c in emoji_chr]

    # ---- candidate noun words (dedup by lemma, keep lowest id = most frequent) ----
    cand = {}  # lemma -> (id, domain, concrete_primary)
    for r in rows:
        if r["cat"] != "word" or not r["lead"] or r["script"] != "Latin":
            continue
        w = r["text"].strip()
        if not (w.isascii() and w.isalpha() and w.islower() and 3 <= len(w) <= 15):
            continue
        base = wn.morphy(w, wn.NOUN) or w
        if base in cand and cand[base][0] <= r["id"]:
            continue
        dom = word_domain(w)
        if dom is None:
            continue
        cand[base] = (r["id"], dom, specificity(w))

    lemmas = list(cand)
    ids = [cand[l][0] for l in lemmas]
    doms = [cand[l][1] for l in lemmas]
    spec = [cand[l][2] for l in lemmas]  # (cp, depth, nsenses, noun_dom)

    # ---- nearest emoji + cosine for each candidate ----
    best_e = np.empty(len(ids), dtype=int)
    best_s = np.empty(len(ids), dtype=np.float32)
    for s in range(0, len(ids), 4000):
        blk = np.asarray(E[ids[s:s + 4000]], dtype=np.float32)
        sims = blk @ Em.T
        best_e[s:s + 4000] = sims.argmax(1)
        best_s[s:s + 4000] = sims.max(1)

    COVER_HI, COVER_LO = 0.30, 0.20

    probe = []
    for k, lem in enumerate(lemmas):
        cp, depth, nsenses, ndom = spec[k]
        probe.append({
            "w": lem, "e": emoji_chr[best_e[k]], "en": emoji_name[best_e[k]],
            "s": round(float(best_s[k]), 3), "d": doms[k], "id": ids[k],
            "cp": cp, "depth": depth, "ns": nsenses, "nd": ndom,
        })

    # ---- per-domain coverage ----
    from collections import defaultdict, Counter
    dom_words = defaultdict(list)
    for p in probe:
        dom_words[p["d"]].append(p)
    domains = []
    for d, ws in dom_words.items():
        ws_sorted = sorted(ws, key=lambda p: p["s"])  # least covered first
        covered = sum(1 for p in ws if p["s"] >= COVER_HI)
        uncharted = [p for p in ws if p["s"] < COVER_LO]
        nearmiss = [p for p in ws if COVER_LO <= p["s"] < COVER_HI]
        # showcase: uncovered words whose *primary* sense is concrete, are real
        # (len>=4), specific (deep in the tree), unambiguous (few senses), and
        # not generic leakage. Rank by specificity so recognizable *things* win.
        gaps = [p for p in ws
                if p["s"] < COVER_HI and p["cp"] and len(p["w"]) >= 4
                and p["depth"] >= 6 and p["ns"] <= 4 and p["nd"] and p["w"] not in GENERIC]
        gaps.sort(key=lambda p: (-p["depth"], p["id"]))
        domains.append({
            "d": d, "label": DOMAIN_LABEL.get(d, d), "concrete": d in CONCRETE,
            "n": len(ws), "covered": covered,
            "cover_pct": round(100 * covered / len(ws), 1),
            "n_uncharted": len(uncharted), "n_nearmiss": len(nearmiss),
            "n_gaps": len(gaps),
            "gaps": gaps[:24],
        })
    domains.sort(key=lambda x: (-x["concrete"], -x["n"]))

    # ---- overloaded emoji: nearest for the most *distinct* concepts ----
    owners = defaultdict(list)
    for p in probe:
        if p["s"] >= COVER_LO:            # only reasonably-owned words
            owners[p["e"]].append(p)
    overloaded = []
    for e, ws in owners.items():
        doms_here = Counter(p["d"] for p in ws)
        overloaded.append({
            "e": e, "n": len(ws), "ndom": len(doms_here),
            "en": next(emoji_name[i] for i, c in enumerate(emoji_chr) if c == e),
            "domains": [DOMAIN_LABEL.get(d, d) for d, _ in doms_here.most_common(4)],
            "sample": [p["w"] for p in sorted(ws, key=lambda x: -x["s"])[:10]],
        })
    overloaded.sort(key=lambda x: -x["n"])

    # searchable coverage table: concrete, specific, real nouns (the interesting
    # ones), covered or not, ranked by frequency.
    search = [
        {"w": p["w"], "e": p["e"], "en": p["en"], "s": p["s"], "d": p["d"]}
        for p in sorted(probe, key=lambda p: (-p["depth"], p["id"]))
        if p["cp"] and p["depth"] >= 6 and p["ns"] <= 5 and p["nd"] and len(p["w"]) >= 4
        and p["w"] not in GENERIC
    ][:3600]

    out = {
        "cover_hi": COVER_HI, "cover_lo": COVER_LO,
        "n_nouns": len(probe),
        "domains": domains,
        "overloaded": overloaded[:16],
        "search": search,
    }
    json.dump(out, open("new_emoji.json", "w"), ensure_ascii=False,
              separators=(",", ":"))

    # ---- report ----
    print(f"nouns analysed: {len(probe)}   emoji anchors: {len(emoji_ids)}")
    print(f"\n== concrete domains: coverage & sample gaps ==")
    for dm in domains:
        if not dm["concrete"] or dm["n"] < 30:
            continue
        gaps = ", ".join(p["w"] for p in dm["gaps"][:10])
        print(f"  {dm['label']:22} n={dm['n']:>4}  covered {dm['cover_pct']:>4}%"
              f"  | gaps: {gaps}")
    print(f"\n== most overloaded emoji (doing the most semantic work) ==")
    for o in overloaded[:10]:
        print(f"  {o['e']} {o['en']:22} owns {o['n']:>3} concepts across "
              f"{o['ndom']} domains: {', '.join(o['sample'][:6])}")


if __name__ == "__main__":
    main()
