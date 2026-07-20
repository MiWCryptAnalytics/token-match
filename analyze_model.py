"""Run the full atlas analysis for one model, on the shared concept set.

Emits payload_<id>.json with: census, emoji families, token->emoji groups,
featured neighbourhoods, coverage-by-domain, concrete gaps, overloaded emoji,
and a coverage search table — all comparable across models because every model
sees the same concepts, pooled into its own geometry.
"""
from __future__ import annotations

import json
import sys
import unicodedata
from collections import Counter, defaultdict

import numpy as np
import emoji as emojilib

import core

CON = json.load(open("concepts.json"))
EMO = CON["emoji"]                 # [{c,name}]
WORDS = CON["words"]               # [{w,id,d,noun,cp,depth,ns,nd,gen}]
EMO_C = [e["c"] for e in EMO]
EMO_N = [e["name"] for e in EMO]
W_TXT = [w["w"] for w in WORDS]

DOMAIN_LABEL = {"animal": "Animals", "plant": "Plants & fungi", "food": "Food & drink",
    "body": "The body", "artifact": "Tools & made things", "object": "Natural objects",
    "substance": "Materials & substances", "person": "People & roles", "location": "Places",
    "phenomenon": "Natural phenomena", "shape": "Shapes", "communication": "Signs & language",
    "cognition": "Ideas & knowledge", "act": "Acts & actions", "event": "Events",
    "process": "Processes", "state": "States", "attribute": "Qualities", "feeling": "Feelings",
    "group": "Groups", "quantity": "Quantities", "relation": "Relations", "time": "Time",
    "possession": "Possessions", "motive": "Motives"}
CONCRETE = {"animal", "plant", "food", "body", "artifact", "object", "substance",
            "shape", "phenomenon"}
NOISE = set("http https www com net org html jpg png svg api url".split())
STOP = set("""the this that these those and but for are was has had his her its our you
they them who what when with from have will your their been were would could should than
then also into over only some such very more most much many each both here there where
which while about after before because they said just like get one two out off down""".split())
FEATURED = ["❤️", "✨", "🔥", "🧠", "🎮", "⛪", "💊", "🚀", "⚽", "🌊", "☕", "💰"]
COVER_HI, COVER_LO = 0.30, 0.20


def spherical_kmeans(X, k, iters=30, seed=0):
    rng = np.random.default_rng(seed)
    cent = X[rng.choice(len(X), k, replace=False)].copy()
    assign = np.full(len(X), -1)
    for _ in range(iters):
        new = (X @ cent.T).argmax(1)
        if (new == assign).all():
            break
        assign = new
        for c in range(k):
            m = X[assign == c]
            if len(m):
                v = m.mean(0); n = np.linalg.norm(v)
                cent[c] = v / n if n else cent[c]
    return assign, cent


def dominant_script(text):
    counts = Counter()
    for ch in text:
        if not ch.isalpha():
            continue
        try:
            head = unicodedata.name(ch).split(" ")[0]
        except ValueError:
            continue
        s = {"CJK": "Han", "LATIN": "Latin", "CYRILLIC": "Cyrillic", "GREEK": "Greek",
             "ARABIC": "Arabic", "HEBREW": "Hebrew", "HIRAGANA": "Hiragana",
             "KATAKANA": "Katakana", "HANGUL": "Hangul", "DEVANAGARI": "Devanagari",
             "THAI": "Thai", "BENGALI": "Bengali", "TAMIL": "Tamil", "TELUGU": "Telugu",
             "ARMENIAN": "Armenian", "GEORGIAN": "Georgian"}.get(head, head.title())
        counts[s] += 1
    return counts.most_common(1)[0][0] if counts else None


def census(model_id):
    tok = core.tokenizer(model_id)
    vocab = tok.get_vocab()
    n = max(vocab.values()) + 1
    ids = list(range(n))
    surfaces = tok.decode_batch([[i] for i in ids])  # tokenizer-correct
    cats = Counter(); scripts = Counter(); single_emoji = 0; examples = []
    for d in surfaces:
        core_s = d.strip()
        if d == "":
            cats["special"] += 1; continue
        if "�" in d:
            cats["byte"] += 1; continue
        ec = emojilib.emoji_count(d)
        if ec > 0:
            cats["emoji"] += 1
            lst = emojilib.emoji_list(core_s)
            if len(lst) == 1 and lst[0]["emoji"] == core_s:
                single_emoji += 1
                if len(examples) < 40:
                    examples.append(core_s)
            continue
        if core_s == "":
            cats["whitespace"] += 1; continue
        if any(c.isdigit() for c in core_s) and all(c.isdigit() or c in ".,_- " for c in core_s):
            cats["number"] += 1; continue
        if all(not c.isalnum() for c in core_s):
            cats["punct"] += 1; continue
        cats["word"] += 1
        sc = dominant_script(core_s)
        if sc:
            scripts[sc] += 1
    return {"vocab": n, "categories": dict(cats.most_common()),
            "scripts": dict(scripts.most_common(16)), "single_emoji": single_emoji,
            "emoji_examples": examples, "n_scripts": len(scripts)}


def main(model_id):
    M = core.MODELS[model_id]
    print(f"[{model_id}] pooling concepts…")
    Em = core.pool(model_id, EMO_C, add_prefix_space=False)  # emoji: no word boundary
    W = core.pool(model_id, W_TXT)

    print(f"[{model_id}] census…")
    cen = census(model_id)

    # S[emoji, word] similarity
    S = Em @ W.T                                    # [1152, 40000]
    content = np.array([not w["gen"] and w["w"] not in STOP and w["w"] not in NOISE
                        for w in WORDS])
    Sc = np.where(content, S, -2.0)                 # content-only view for neighbours

    # ---- featured neighbourhoods ----
    featured = []
    idx_of = {c: i for i, c in enumerate(EMO_C)}
    ee = Em @ Em.T; np.fill_diagonal(ee, -1)
    for c in FEATURED:
        if c not in idx_of:
            continue
        j = idx_of[c]
        top = np.argsort(-Sc[j])[:7]
        near = np.argsort(-ee[j])[:5]
        featured.append({"e": c, "n": EMO_N[j],
            "nb": [[W_TXT[t], round(float(S[j, t]), 3)] for t in top],
            "ne": [EMO_C[t] for t in near]})

    # ---- families ----
    K = 20
    fam, cent = spherical_kmeans(Em, K, seed=1)
    families = []
    for c in range(K):
        members = [i for i in range(len(EMO_C)) if fam[i] == c]
        if not members:
            continue
        members.sort(key=lambda i: -float(Em[i] @ cent[c]))
        wc = Counter()
        for i in members:
            for w in EMO_N[i].split():
                if w not in ("face", "with", "and", "the"):
                    wc[w] += 1
        families.append({"label": [w for w, _ in wc.most_common(4)],
                         "emojis": [EMO_C[i] for i in members], "size": len(members)})
    families.sort(key=lambda f: -f["size"])

    # ---- token->emoji groups (English concept set) ----
    best_e = S.argmax(0)                            # per word, nearest emoji
    best_s = S.max(0)
    groups = defaultdict(list)
    matched = 0
    for wi, wmeta in enumerate(WORDS):
        if not content[wi]:
            continue
        if best_s[wi] >= COVER_LO:
            groups[int(best_e[wi])].append((W_TXT[wi], round(float(best_s[wi]), 3)))
            matched += 1
    emoji_groups = []
    for j, g in groups.items():
        g.sort(key=lambda x: -x[1])
        emoji_groups.append({"e": EMO_C[j], "n": EMO_N[j], "c": len(g),
                             "w": [w for w, _ in g[:12]]})
    emoji_groups.sort(key=lambda x: -x["c"])

    # ---- coverage by WordNet domain ----
    noun_idx = [i for i, w in enumerate(WORDS) if w["noun"]]
    dom_words = defaultdict(list)
    for i in noun_idx:
        dom_words[WORDS[i]["d"]].append(i)
    domains, gaps = [], []
    for d, idxs in dom_words.items():
        if len(idxs) < 30:
            continue
        sims = best_s[idxs]
        covered = int((sims >= COVER_HI).sum())
        concrete = d in CONCRETE
        gcards = [i for i in idxs
                  if best_s[i] < COVER_HI and WORDS[i]["cp"] and len(WORDS[i]["w"]) >= 4
                  and WORDS[i]["depth"] >= 6 and WORDS[i]["ns"] <= 4 and WORDS[i]["nd"]
                  and not WORDS[i]["gen"]]
        gcards.sort(key=lambda i: (-WORDS[i]["depth"], WORDS[i]["id"]))
        domains.append({"d": d, "label": DOMAIN_LABEL.get(d, d), "concrete": concrete,
                        "n": len(idxs), "pct": round(100 * covered / len(idxs), 1)})
        if concrete and gcards:
            gaps.append({"d": d, "label": DOMAIN_LABEL.get(d, d),
                         "pct": round(100 * covered / len(idxs), 1), "n_gaps": len(gcards),
                         "words": [{"w": WORDS[i]["w"], "e": EMO_C[int(best_e[i])],
                                    "s": round(float(best_s[i]), 3)} for i in gcards[:14]]})
    domains.sort(key=lambda x: -x["pct"])
    gaps.sort(key=lambda g: -g["n_gaps"])

    # ---- overloaded emoji ----
    owners = defaultdict(list)
    for i in noun_idx:
        if best_s[i] >= COVER_LO:
            owners[int(best_e[i])].append(i)
    overloaded = []
    for j, idxs in owners.items():
        dl = Counter(WORDS[i]["d"] for i in idxs)
        idxs.sort(key=lambda i: -best_s[i])
        overloaded.append({"e": EMO_C[j], "en": EMO_N[j], "n": len(idxs), "ndom": len(dl),
            "domains": [DOMAIN_LABEL.get(d, d) for d, _ in dl.most_common(4)],
            "sample": [WORDS[i]["w"] for i in idxs[:8]]})
    overloaded.sort(key=lambda x: -x["n"])

    # ---- coverage search table ----
    search = []
    for i in noun_idx:
        w = WORDS[i]
        if w["cp"] and w["depth"] >= 6 and w["ns"] <= 5 and w["nd"] and len(w["w"]) >= 4 and not w["gen"]:
            search.append((w["depth"], w["id"], {"w": w["w"], "e": EMO_C[int(best_e[i])],
                           "en": EMO_N[int(best_e[i])], "s": round(float(best_s[i]), 3), "d": w["d"]}))
    search.sort(key=lambda t: (-t[0], t[1]))
    search = [t[2] for t in search][:2600]

    payload = {
        "id": model_id, "name": M["name"], "maker": M["maker"], "params": M["params"],
        "tokenizer": M["tokenizer"], "release": M["release"], "hidden": M["hidden"],
        "accent": M["accent"], "cover_hi": COVER_HI, "cover_lo": COVER_LO,
        "census": cen,
        "n_emoji": len(EMO_C), "words_scanned": len(WORDS), "words_matched": matched,
        "families": families, "groups": emoji_groups[:130], "featured": featured,
        "coverage": domains, "gaps": gaps, "overloaded": overloaded[:12], "search": search,
    }
    json.dump(payload, open(f"payload_{model_id}.json", "w"),
              ensure_ascii=False, separators=(",", ":"))
    print(f"[{model_id}] vocab={cen['vocab']} single-emoji-tokens={cen['single_emoji']} "
          f"scripts={cen['n_scripts']} matched={matched} families={len(families)} "
          f"gaps={len(gaps)} search={len(search)}")


if __name__ == "__main__":
    for mid in (sys.argv[1:] or core.ORDER):
        main(mid)
