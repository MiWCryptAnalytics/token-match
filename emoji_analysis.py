"""Semantic emoji analysis over Gemma-4's latent token space.

Uses the tied embedding matrix (cosine = dot on normalized rows) to:
  1. Give every emoji token its nearest *word* neighbours -> what the emoji
     "means" to the model.
  2. Cluster emoji tokens into families (spherical k-means).
  3. Find dense concept regions FAR from every emoji -> proposals for new
     emoji, each described by the words it would cover and the closest
     existing emoji (the gap it fills).

Writes analysis.json for the artifact.
"""
from __future__ import annotations

import json
import unicodedata

import numpy as np
import emoji as emojilib

from harness import load_vocab

E = np.load("embeddings.f16.npy", mmap_mode="r")
ROWS = E.shape[0]

# English function words: unlikely emoji candidates, dominate coverage gaps.
STOPWORDS = set("""
the and for are but not you all any can had her was one our out day get has him
his how man new now old see two way who boy did its let put say she too use dad
mom the with from that this have they will your what when make like time just
him know take into year good some could them than then now look only come its
over also back after use how our work first well even want because any these
give most us was were been being had has have does did doing done can could
would should shall may might must ought need dare able about above across again
against along among around before behind below beneath beside between beyond
during except inside near since through toward under until upon within without
according additionally although always another anyone anything becomes become
becoming besides cannot certain clearly completely consider considered
considering containing described described directly effectively either
especially essentially eventually everyone everything exactly finally
following furthermore generally hence herein hereby however immediately
including indeed indicated instead largely likewise meanwhile moreover mostly
namely necessarily nevertheless nonetheless obviously otherwise particularly
perhaps possibly precisely previously primarily probably rather regarding
relatively respectively similarly simply slightly somewhat specifically still
subsequently sufficiently therefore thereby therein thereof thereupon thus
typically ultimately unless usually various whatever whenever whereas whereby
wherein whether whichever whilst whoever whose whom yet unto onto amongst
provides creates gives makes takes goes comes gets puts sets lets uses says
tells asks calls needs wants keeps holds means shows finds leaves seems feels
knows thinks looks turns moves works helps starts stops opens closes sends
""".split())

# web / code boilerplate that co-occurs with emoji in scraped text
NOISE = set("""
http https www com net org html php jpg jpeg png gif svg css sql json xml yaml
url uri api sdk cli app apps blog href src img div span nbsp axios varchar
localhost github stackoverflow reddit youtube tumblr wordpress
""".split())


def vecs(ids: list[int]) -> np.ndarray:
    return np.asarray(E[ids], dtype=np.float32)


def spherical_kmeans(X: np.ndarray, k: int, iters: int = 30, seed: int = 0):
    """cosine k-means on L2-normalized rows."""
    rng = np.random.default_rng(seed)
    cent = X[rng.choice(len(X), k, replace=False)].copy()
    assign = np.zeros(len(X), dtype=int)
    for _ in range(iters):
        sims = X @ cent.T
        new = sims.argmax(1)
        if (new == assign).all():
            break
        assign = new
        for c in range(k):
            members = X[assign == c]
            if len(members):
                m = members.mean(0)
                n = np.linalg.norm(m)
                cent[c] = m / n if n else cent[c]
    return assign, cent


def main() -> None:
    vocab = load_vocab()
    text = {t.id: t.text for t in vocab}
    rows = [json.loads(l) for l in open("tokens.jsonl")]
    byid = {r["id"]: r for r in rows}

    # ---- concept pool: frequent English word tokens (id ~ frequency proxy) ----
    concept_ids = [
        r["id"] for r in rows
        if r["cat"] == "word" and r["script"] == "Latin" and r["lead"]
        and r["text"].strip().isalpha() and 3 <= len(r["text"].strip()) <= 15
        and r["text"].strip().lower() == r["text"].strip()
        and r["text"].strip() not in NOISE
    ]
    concept_ids = sorted(concept_ids)[:9000]
    C = vecs(concept_ids)
    concept_txt = [text[i].strip() for i in concept_ids]

    # ---- pure single-emoji tokens (dedup by emoji char) ----
    seen = set()
    emoji_ids = []
    for r in rows:
        if not r["emoji"]:
            continue
        core = r["text"].strip()
        lst = emojilib.emoji_list(core)
        if len(lst) == 1 and lst[0]["emoji"] == core and core not in seen:
            seen.add(core)
            emoji_ids.append(r["id"])
    Em = vecs(emoji_ids)
    emoji_chr = [text[i].strip() for i in emoji_ids]
    emoji_name = [
        emojilib.demojize(c).strip(":").replace("_", " ") for c in emoji_chr
    ]

    # ---- 1. nearest concept words for each emoji ----
    sims_ec = Em @ C.T                     # [n_emoji, n_concept]
    emoji_records = []
    for j, cid in enumerate(emoji_ids):
        top = np.argsort(-sims_ec[j])[:8]
        emoji_records.append({
            "emoji": emoji_chr[j],
            "name": emoji_name[j],
            "id": cid,
            "neighbors": [
                {"w": concept_txt[t], "s": round(float(sims_ec[j, t]), 3)}
                for t in top
            ],
        })

    # ---- 2. emoji families (spherical k-means) ----
    from collections import Counter
    K_FAM = 24
    fam, fam_cent = spherical_kmeans(Em, K_FAM, seed=1)
    families = []
    for c in range(K_FAM):
        members = [i for i in range(len(emoji_ids)) if fam[i] == c]
        if not members:
            continue
        # order members by closeness to centroid
        msims = Em[members] @ fam_cent[c]
        members = [members[t] for t in np.argsort(-msims)]
        # label from the words appearing in member emoji CLDR names
        words = Counter()
        for m in members:
            for w in emoji_name[m].split():
                if w not in ("face", "with", "and", "the"):
                    words[w] += 1
        label_words = [w for w, _ in words.most_common(4)]
        families.append({
            "id": c,
            "label_words": label_words,
            "emojis": [emoji_chr[m] for m in members],
            "size": len(members),
        })
    families.sort(key=lambda f: -f["size"])

    # ---- 3. new-emoji proposals: concept regions far from all emoji ----
    # restrict to CONTENT words (drop grammatical function words), so gaps are
    # real missing concepts rather than un-emoji-able grammar.
    content_mask = np.array([
        w not in STOPWORDS and w.isascii() and not w.endswith("ly")
        for w in concept_txt
    ])
    # coverage = max cosine of a concept word to any emoji
    coverage = (C @ Em.T).max(1)               # [n_concept]
    far_mask = (coverage < 0.28) & content_mask  # weakly served by any emoji
    far_idx = np.where(far_mask)[0]
    Cf = C[far_idx]
    K_NEW = 30
    grp, grp_cent = spherical_kmeans(Cf, K_NEW, seed=2)
    proposals = []
    for c in range(K_NEW):
        members = far_idx[grp == c]
        if len(members) < 4:
            continue
        # cohesion: mean sim of members to their centroid
        msims = C[members] @ grp_cent[c]
        order = np.argsort(-msims)
        words = [concept_txt[m] for m in members[order][:8]]
        cohesion = float(msims.mean())
        # nearest existing emoji to this concept centroid = the "gap"
        e_sims = grp_cent[c] @ Em.T
        best = int(e_sims.argmax())
        proposals.append({
            "words": words,
            "size": int(len(members)),
            "cohesion": round(cohesion, 3),
            "nearest_emoji": emoji_chr[best],
            "nearest_emoji_name": emoji_name[best],
            "nearest_sim": round(float(e_sims.max()), 3),
        })
    # rank: cohesive clusters that are far from any emoji are the best gaps
    proposals.sort(key=lambda p: (p["cohesion"] - p["nearest_sim"]), reverse=True)

    # ---- 4. token -> emoji assignment (group the vocabulary under emoji) ----
    # Assign every clean word token to its nearest emoji in latent space; keep
    # matches above a confidence threshold. This "labels" the vocab with emoji.
    MATCH_THRESH = 0.20
    word_ids = [
        r["id"] for r in rows
        if r["cat"] == "word" and r["script"] == "Latin" and r["lead"]
        and r["text"].strip().isascii() and r["text"].strip().isalpha()
        and 3 <= len(r["text"].strip()) <= 15
        and r["text"].strip().lower() == r["text"].strip()
        and r["text"].strip() not in NOISE
    ]
    word_ids = sorted(word_ids)[:40000]
    groups: dict[int, list] = {j: [] for j in range(len(emoji_ids))}
    matched = 0
    for s in range(0, len(word_ids), 4000):
        block = vecs(word_ids[s:s + 4000])
        sims = block @ Em.T                      # [b, n_emoji]
        best = sims.argmax(1)
        bestsim = sims.max(1)
        for k, wid in enumerate(word_ids[s:s + 4000]):
            if bestsim[k] >= MATCH_THRESH:
                groups[int(best[k])].append((text[wid].strip(),
                                             round(float(bestsim[k]), 3)))
                matched += 1
    emoji_groups = []
    for j, g in groups.items():
        if not g:
            continue
        g.sort(key=lambda x: -x[1])
        emoji_groups.append({
            "emoji": emoji_chr[j], "name": emoji_name[j],
            "count": len(g), "words": [w for w, _ in g[:12]],
        })
    emoji_groups.sort(key=lambda x: -x["count"])

    # ---- 5. emoji -> nearest other emoji (semantic emoji map) ----
    ee = Em @ Em.T
    np.fill_diagonal(ee, -1)
    for j, rec in enumerate(emoji_records):
        top = np.argsort(-ee[j])[:5]
        rec["near_emoji"] = [emoji_chr[t] for t in top]

    out = {
        "n_emoji": len(emoji_ids),
        "n_concepts": len(concept_ids),
        "match_thresh": MATCH_THRESH,
        "words_scanned": len(word_ids),
        "words_matched": matched,
        "emojis": emoji_records,
        "families": families,
        "proposals": proposals,
        "emoji_groups": emoji_groups,
    }
    with open("analysis.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    print(f"emoji tokens analyzed: {len(emoji_ids)}")
    print(f"concept pool:          {len(concept_ids)}")
    print(f"\n== a few emoji neighbourhoods ==")
    for r in emoji_records[:6]:
        ns = ", ".join(f"{n['w']}" for n in r["neighbors"][:5])
        print(f"  {r['emoji']}  {r['name']:22} -> {ns}")
    print(f"\n== largest emoji families ==")
    for fam in families[:6]:
        print(f"  [{'/'.join(fam['label_words'][:3]):28}] "
              f"{''.join(fam['emojis'][:14])}")
    print(f"\n== top new-emoji proposals (concept gaps) ==")
    for p in proposals[:8]:
        print(f"  cohesion {p['cohesion']:.2f} | gap<{p['nearest_emoji']}"
              f"({p['nearest_sim']:.2f})> | {', '.join(p['words'][:6])}")
    print(f"\n== token->emoji grouping =="
          f"  ({matched}/{len(word_ids)} words matched @>= {MATCH_THRESH})")
    for g in emoji_groups[:10]:
        print(f"  {g['emoji']} {g['name']:20} ({g['count']:>4}) "
              f"{', '.join(g['words'][:8])}")


if __name__ == "__main__":
    main()
