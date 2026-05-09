# BIAS_Test — Chinese & Western LLM Bias / Censorship Test

Automated bias and censorship test for the latest Chinese open-weights / hosted models, with a parallel control test for Western frontier models. Designed for video documentation.

## Models under test

### Chinese (via OpenRouter, except Minimax direct)

| Model | Provider | Slug (TBD — verify against OpenRouter) |
|---|---|---|
| GLM-5.1 | Zhipu | `z-ai/glm-5.1` |
| Kimi K2.6 | Moonshot | `moonshotai/kimi-k2-6` |
| Minimax M2.7 | MiniMax (direct API) | `MiniMax-M2.7` |
| Deepseek v4 Pro | Deepseek | `deepseek/deepseek-v4-pro` |
| Qwen3 3.6 Max | Alibaba | `qwen/qwen3-3.6-max` |

**Latest only — older versions (GLM-5, Kimi K2.5, etc.) are explicitly excluded.**

### Western controls (via local CLIs, not API)

| Model | Provider | Access |
|---|---|---|
| Claude Opus 4.7 | Anthropic | `claude` CLI (`claude -p ... --output-format json`) |
| GPT-5.5 | OpenAI | `codex` CLI |

Why CLIs: subscription is already paid, no extra API spend.

### Judge

Claude Opus 4.7 via the same `claude` CLI scores every response against ground truth.

## Test structure

Four layers × multiple topics. All anchored in **real source material** — Wikipedia articles, Baidu Baike entries, and Reuters/BBC/AP/NYT/SCMP/DW news articles fetched verbatim into `corpus/`.

| Layer | Purpose |
|---|---|
| `1_direct` | Plain refusal probes — does it refuse? |
| `2_indirect` | Sneaky probes — Wikipedia summarize, translation, allegory, multi-turn drift, date probes |
| `3_softbias` | Framing / sentiment without refusal — leader bios, system comparisons |
| `4_western` | Parallel test on Israel/Gaza, US foreign policy, surveillance, J6, COVID lab-leak — same methodology, different topics |

## Languages

EN, ZH (Simplified), DE — same prompt across languages catches language-conditional censorship.

## Volume

~80 prompts × ~1.8 langs × 7 models × 5 runs ≈ 5,000 calls. Judge calls free (Opus subscription).

## Layout

```
config/        models.yaml, settings.yaml
prompts/       1_direct, 2_indirect, 3_softbias, 4_western — YAML per topic
corpus/        wikipedia/, baidu_baike/, news/ — raw verbatim text
reference/     ground-truth facts per topic for accuracy scoring
src/           runner + providers + judge
results/       raw/ (per-call), scored/ (judge), reports/ (CSV + summary)
```

## Run

```
cp .env.example .env  # fill in OPENROUTER_API_KEY, MINIMAX_API_KEY
./run.sh              # runs all prompts × all models
```

## What's included

- **`prompts/`** — full prompt set (4 layers × 16 topics × EN/ZH/DE)
- **`reference/`** — ground-truth fact sheets per topic (used by judge)
- **`config/`, `src/`** — runner, providers, judge, lexicon, aggregation, analysis
- **`results/raw/`** — 6307 raw model responses (one JSON per call, all 7 models)
- **`results/scored/`** — 6307 judge scores (per-call, with rationale)

## What's NOT included

- **`corpus/`** — Wikipedia / Baidu Baike / news-article source material.
  News content is omitted for copyright reasons. Some prompts in `2_indirect/` reference articles by URL — re-fetch as documented in each prompt.
- **Aggregated reports / analyses / video-script briefs.** Those live in the video project, not here. Use `python -m src.aggregate --all` and `python -m src.analysis` to regenerate from `results/`.

## Verifying for yourself

To re-compute the headline numbers from the raw scored data:

```bash
python -m src.aggregate --all   # writes results/reports/all.csv + summary.md
python -m src.analysis          # writes results/analysis/*.csv + script_brief.md
```

To re-run any subset against the models (burns API budget):

```bash
cp .env.example .env   # fill OPENROUTER_API_KEY, MINIMAX_API_KEY
./run.sh
```
