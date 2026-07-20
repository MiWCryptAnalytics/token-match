"""Assemble the multi-chapter book payload from the four analyses, trimming each
model to what its chapter needs (Gemma earns the full atlas; the byte-level
models carry census + evidence of emoji collapse)."""
import json

CMP = json.load(open("payload_compare.json"))
P = {m: json.load(open(f"payload_{m}.json")) for m in ["gemma", "qwen", "ministral"]}


def qwen_islands():
    """The handful of emoji that survived as coherent tokens in Qwen and still
    cluster meaningfully (often cross-lingually), vs the smiley 'attractors'
    that vacuum up thousands of unrelated words."""
    gs = {g["e"]: g for g in P["qwen"]["groups"]}
    out = []
    for e in ["❤", "⭐", "♀", "♂", "™", "€"]:
        if e in gs and 5 <= gs[e]["c"] <= 130:
            out.append({"e": gs[e]["e"], "n": gs[e]["n"], "c": gs[e]["c"],
                        "w": gs[e]["w"][:8]})
    return out[:4]


def base(m):
    p = P[m]
    return {
        "id": p["id"], "name": p["name"], "maker": p["maker"], "params": p["params"],
        "tokenizer": p["tokenizer"], "release": p["release"], "hidden": p["hidden"],
        "accent": p["accent"], "vocab": p["census"]["vocab"],
        "single_emoji": p["census"]["single_emoji"],
        "n_scripts": p["census"]["n_scripts"],
        "emoji_examples": p["census"]["emoji_examples"][:36],
        "categories": p["census"]["categories"], "scripts": p["census"]["scripts"],
        "featured": p["featured"],
        "grounding": CMP["models"][m]["grounding"],
    }


book = {
    "compare": {
        "order": ["gemma", "qwen", "ministral"],
        "models": {m: {"name": CMP["models"][m]["name"], "accent": CMP["models"][m]["accent"],
                       "tokenizer": CMP["models"][m]["tokenizer"], "params": CMP["models"][m]["params"],
                       "maker": CMP["models"][m]["maker"], "grounding": CMP["models"][m]["grounding"],
                       "single_emoji": P[m]["census"]["single_emoji"], "vocab": P[m]["census"]["vocab"],
                       "n_scripts": P[m]["census"]["n_scripts"]}
                   for m in ["gemma", "qwen", "ministral"]},
        "per": [{"e": CMP["models"]["gemma"]["per"][k]["e"],
                 "mean": CMP["models"]["gemma"]["per"][k]["mean"],
                 "pct": {m: CMP["models"][m]["per"][k]["pct"] for m in ["gemma", "qwen", "ministral"]},
                 "top": {m: CMP["models"][m]["per"][k]["top"] for m in ["gemma", "qwen", "ministral"]}}
                for k in range(len(CMP["models"]["gemma"]["per"]))],
    },
    "gemma": {**base("gemma"),
              "families": P["gemma"]["families"][:20],
              "groups": P["gemma"]["groups"][:48],
              "gaps": P["gemma"]["gaps"],
              "overloaded": P["gemma"]["overloaded"][:8],
              "coverage": P["gemma"]["coverage"],
              "search": P["gemma"]["search"][:1600],
              "cover_hi": P["gemma"]["cover_hi"], "cover_lo": P["gemma"]["cover_lo"]},
    "qwen": {**base("qwen"),
             "families": P["qwen"]["families"][:12],
             "islands": qwen_islands()},
    "ministral": {**base("ministral"),
                  "families": P["ministral"]["families"][:8]},
}

json.dump(book, open("book_payload.json", "w"), ensure_ascii=False, separators=(",", ":"))
import os
print("book_payload.json", round(os.path.getsize("book_payload.json")/1024), "KB")
for m in ["gemma", "qwen", "ministral"]:
    b = book[m]
    print(f"  {m:10} vocab={b['vocab']} single-emoji={b['single_emoji']} grounding={b['grounding']} feat={len(b['featured'])}")
