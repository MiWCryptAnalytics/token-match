"""Prune analysis.json + summary.json + new_emoji.json into the artifact payload."""
import json

summary = json.load(open("summary.json"))
A = json.load(open("analysis.json"))
NE = json.load(open("new_emoji.json"))

# obscure words to keep out of the showcase gap cards (search table keeps them)
GAP_BLACKLIST = set("""
cero brill escolar chub kine disa rimu sugi zaman tung bize mogul washout caul
aster wart disproportion conformation shim durum kola nape goatee lather
photoelectron affirmed charger merino steed beef facial iris permanent anterior
imperial rock round feed treat stick must annual shoot sang glad everlasting
""".split())

# featured emoji neighbourhoods (curated, recognizable)
FEATURED = ["❤️", "✨", "🔥", "🧠", "🎮", "⛪", "💊", "🦠", "📸", "👶",
            "🚀", "🎵", "⚽", "🌊", "☕", "💰"]
by_chr = {e["emoji"]: e for e in A["emojis"]}
featured = [by_chr[c] for c in FEATURED if c in by_chr]

groups = [g for g in A["emoji_groups"] if g["count"] >= 4][:160]

payload = {
    "vocab_size": summary["vocab_size"],
    "model": summary["model"],
    "categories": summary["categories"],
    "scripts": dict(list(summary["scripts"].items())[:16]),
    "emoji_bearing": summary["emoji_bearing_tokens"],
    "leading_space": summary["leading_space_tokens"],
    "n_emoji": A["n_emoji"],
    "words_scanned": A["words_scanned"],
    "words_matched": A["words_matched"],
    "match_thresh": A["match_thresh"],
    "families": [
        {"label": f["label_words"], "emojis": f["emojis"], "size": f["size"]}
        for f in A["families"]
    ],
    "groups": [
        {"e": g["emoji"], "n": g["name"], "c": g["count"], "w": g["words"]}
        for g in groups
    ],
    "featured": [
        {"e": f["emoji"], "n": f["name"],
         "nb": [(x["w"], x["s"]) for x in f["neighbors"][:7]],
         "ne": f.get("near_emoji", [])[:5]}
        for f in featured
    ],
    "proposals": [
        {"w": p["words"][:8], "coh": p["cohesion"],
         "ne": p["nearest_emoji"], "nen": p["nearest_emoji_name"],
         "ns": p["nearest_sim"], "size": p["size"]}
        for p in A["proposals"][:18]
    ],
    # ---- expanded Plate V: concrete coverage ----
    "cover_hi": NE["cover_hi"], "cover_lo": NE["cover_lo"], "n_nouns": NE["n_nouns"],
    "coverage": [
        {"label": d["label"], "d": d["d"], "concrete": d["concrete"],
         "pct": d["cover_pct"], "n": d["n"]}
        for d in sorted(NE["domains"], key=lambda x: -x["cover_pct"])
        if d["n"] >= 30
    ],
    "gaps": [
        {"label": d["label"], "d": d["d"], "pct": d["cover_pct"],
         "n_gaps": d["n_gaps"],
         "words": [{"w": g["w"], "e": g["e"], "en": g["en"], "s": g["s"]}
                   for g in d["gaps"] if g["w"] not in GAP_BLACKLIST][:14]}
        for d in NE["domains"]
        if d["concrete"] and d["n"] >= 30 and d["n_gaps"] > 0
    ],
    "overloaded": [
        {"e": o["e"], "en": o["en"], "n": o["n"], "ndom": o["ndom"],
         "domains": o["domains"], "sample": o["sample"][:8]}
        for o in NE["overloaded"][:12]
    ],
    "search": NE["search"],
}
json.dump(payload, open("payload.json", "w"), ensure_ascii=False,
          separators=(",", ":"))
print("payload.json", "families", len(payload["families"]),
      "groups", len(payload["groups"]), "featured", len(payload["featured"]),
      "proposals", len(payload["proposals"]))
print("  coverage domains", len(payload["coverage"]),
      "| gap cards", len(payload["gaps"]),
      "| overloaded", len(payload["overloaded"]),
      "| search", len(payload["search"]))
import os
print("size:", os.path.getsize("payload.json"), "bytes")
