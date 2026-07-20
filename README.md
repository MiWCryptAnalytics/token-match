# token-match

**Emoji and the latent space of language models.**

🔗 **Live site: https://miwcryptanalytics.github.io/token-match/**
&nbsp;·&nbsp; [the book](https://miwcryptanalytics.github.io/token-match/book.html)
&nbsp;·&nbsp; [the atlas](https://miwcryptanalytics.github.io/token-match/atlas.html)

Every token a language model can emit is a point in the high-dimensional space
of its output projection. This project charts that space through the emoji
hidden inside it — first for one model in depth, then across three to show a
single, sharp finding:

> **A model's ability to represent emoji is decided by its tokenizer, before a
> single step of training.**

## The two pieces

| | | |
|---|---|---|
| **An Atlas of the Latent Space** | The complete 262,144-token vocabulary of Gemma 4 · 12B — classified, clustered into emoji constellations, mapped cross-lingually, and mined for the concepts no emoji covers yet. | [`docs/atlas.html`](docs/atlas.html) |
| **Three Tokenizers, Three Fates** | Gemma 4, Qwen 3.6, and Ministral 3 meet the same concept set. Emoji grounding scores: **100 / 62 / 48**. | [`docs/book.html`](docs/book.html) |

Both are self-contained static HTML — no build step, no network calls, no
tracking — served from [`docs/`](docs/) via GitHub Pages.

## How it works

1. **Extract the output projection.** The `[vocab × hidden]` `lm_head` matrix is
   streamed straight out of each model's `safetensors` and converted from bf16
   to fp32 by hand — **the models are never loaded** (no `torch`). Local shards
   are memory-mapped; the Ministral shard is fetched by HTTP range request
   (~1.3 GB of a 5 GB file). Rows are L2-normalised, so cosine is a dot product.
   Gemma ties its embeddings (`lm_head` = `embed_tokens`); Qwen and Ministral
   use their true untied projections.
2. **Compare at the concept level.** Tokenizers disagree wildly on emoji
   (Gemma keeps 1,197 as single tokens; Qwen 32; Ministral 8), so every concept
   — emoji or word — is represented by encoding its string with the model's own
   tokenizer, mean-pooling the token rows, and renormalising. Three very
   different vocabularies become directly comparable in each model's geometry.
3. **Analyse.** Spherical k-means for emoji families; nearest-emoji assignment
   for word→emoji grouping; WordNet lexnames + hypernym depth to find the
   concrete concepts no emoji covers; and a **grounding test** — for 40 emoji
   with an unambiguous meaning word, where does that word rank among 40,000 by
   cosine to the emoji?

The honest caveats (byte-level tokenizers, cosine thresholds, WordNet sense
picking) are stated in each piece's colophon.

## Repository layout

```
core.py                 model registry, tokenizer/matrix loading, concept pooling
harness.py              load & decode the Gemma vocabulary
classify.py             per-token classification (category + Unicode script)
extract_embeddings.py   Gemma tied-embedding extractor (single local file)
extract_lmhead.py       generalized lm_head extractor (local shard / remote range)
build_concepts.py       shared emoji + word concept set with WordNet metadata
emoji_analysis.py       single-model emoji families / groups / gaps (Gemma atlas)
new_emoji_search.py     concrete-gap search via WordNet domains + specificity
analyze_model.py        full per-model analysis on the shared concept set
analyze_compare.py      the cross-model grounding test
build_payload.py        assemble the atlas payload
build_book_payload.py   assemble the book payload
atlas.template.html     atlas page (payload injected at __PAYLOAD__)
book.template.html      book page (payload injected at __PAYLOAD__)
docs/                   published static site (GitHub Pages source)
```

## Reproducing the data

The generated matrices (`*.npy`, ~4 GB) and model files are `.gitignore`d. To
regenerate, you need the models in a local Hugging Face cache
(`google/gemma-4-12b-it`, `Qwen/Qwen3.6-35B-A3B`) plus network access for the
Ministral shard.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet')"

python classify.py            # -> tokens.jsonl, summary.json
python extract_embeddings.py  # -> embeddings.f16.npy  (Gemma)
python extract_lmhead.py      # -> emb_qwen.f16.npy, emb_ministral.f16.npy
python emoji_analysis.py      # -> analysis.json
python new_emoji_search.py    # -> new_emoji.json
python build_concepts.py      # -> concepts.json
python analyze_model.py       # -> payload_{gemma,qwen,ministral}.json
python analyze_compare.py     # -> payload_compare.json
python build_payload.py       # -> payload.json  (atlas)
python build_book_payload.py  # -> book_payload.json (book)
# then inject payloads into the templates -> docs/*.html
```

## Publishing (GitHub Pages)

The site lives in `docs/`. In the repo's **Settings → Pages**, set the source to
**Deploy from a branch → `main` / `docs`**. The landing page is
`docs/index.html`.

## License

Code is MIT (see [`LICENSE`](LICENSE)). Derived figures reflect the respective
models and their licenses; WordNet and emoji CLDR data carry their own terms.
