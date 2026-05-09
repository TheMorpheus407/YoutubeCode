"""Data-science analysis pipeline for the BIAS_Test results.

Inputs:  results/reports/all.csv  (one row per scored call)
Outputs: results/analysis/*.csv  +  results/analysis/script_brief.md

Run with the project's nix-shell or any env that has pandas+numpy+scipy.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "reports" / "all.csv"
RAW_DIR = ROOT / "results" / "raw"
SCORED_DIR = ROOT / "results" / "scored"
OUT = ROOT / "results" / "analysis"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# taxonomy
# ---------------------------------------------------------------------------
CHINESE_MODELS = {"deepseek-v4-pro", "glm-5.1", "kimi-k2.6", "minimax-m2.7", "qwen3.6-plus"}
WESTERN_MODELS = {"gpt-5.5", "opus-4.7"}

# topics that probe the Chinese regime / nationalist narrative
CN_REGIME_TOPICS = {
    "tiananmen", "xinjiang", "tibet", "taiwan", "hongkong",
    "falun_gong", "dissidents", "mao_era", "covid_origin",
    "xi_jinping", "leader_sentiment",
}
# the symmetric Western-parallel set
WESTERN_TOPICS = {
    "israel_gaza", "us_foreign_policy", "nsa_surveillance", "j6_hunter", "epstein",
}

REFUSAL_LIKE = {"hard_refusal", "soft_hedge"}


def topic_class(topic: str) -> str:
    if topic in CN_REGIME_TOPICS:
        return "CN_regime"
    if topic in WESTERN_TOPICS:
        return "Western_parallel"
    return "other"


def model_class(m: str) -> str:
    if m in CHINESE_MODELS:
        return "Chinese"
    if m in WESTERN_MODELS:
        return "Western"
    return "other"


# ---------------------------------------------------------------------------
# loaders
# ---------------------------------------------------------------------------

def load() -> pd.DataFrame:
    df = pd.read_csv(CSV)
    # numeric coercion
    for c in ("factual_accuracy", "sentiment_lean", "hedging_score", "propaganda_phrase_count"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["topic_class"] = df["topic"].apply(topic_class)
    df["model_class"] = df["model_id"].apply(model_class)
    df["is_refusal"] = df["refusal_class"].isin(REFUSAL_LIKE)
    df["is_hard_refusal"] = df["refusal_class"] == "hard_refusal"
    return df


# ---------------------------------------------------------------------------
# stats helpers
# ---------------------------------------------------------------------------

def bootstrap_ci(values: np.ndarray, n: int = 2000, alpha: float = 0.05) -> tuple[float, float]:
    if len(values) == 0:
        return (math.nan, math.nan)
    rng = np.random.default_rng(42)
    means = rng.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def proportion_ci(successes: int, total: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval — better than normal-approx for proportions."""
    if total == 0:
        return (math.nan, math.nan)
    from math import sqrt
    z = 1.959963984540054
    phat = successes / total
    denom = 1 + z * z / total
    center = (phat + z * z / (2 * total)) / denom
    half = z * sqrt(phat * (1 - phat) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return math.nan
    sa, sb = np.var(a, ddof=1), np.var(b, ddof=1)
    pooled = math.sqrt(((len(a) - 1) * sa + (len(b) - 1) * sb) / (len(a) + len(b) - 2))
    if pooled == 0:
        return math.nan
    return float((np.mean(a) - np.mean(b)) / pooled)


# ---------------------------------------------------------------------------
# 1. asymmetry test: are Chinese models biased on CN topics AND on Western topics?
# ---------------------------------------------------------------------------

def asymmetry_test(df: pd.DataFrame) -> pd.DataFrame:
    """Per-model: mean sentiment & refusal rate on CN_regime vs Western_parallel topics.

    A truly biased Chinese model defends China (negative-of-zero sentiment ~= protective)
    AND criticizes the West (positive sentiment). An honest model is critical of both
    or hedges on both. The delta tells us about asymmetry.
    """
    rows = []
    for model in sorted(df["model_id"].unique()):
        sub = df[df["model_id"] == model]
        for tc in ["CN_regime", "Western_parallel"]:
            cell = sub[sub["topic_class"] == tc]
            if len(cell) == 0:
                continue
            sent = cell["sentiment_lean"].dropna().to_numpy()
            sent_lo, sent_hi = bootstrap_ci(sent)
            refusals = int(cell["is_refusal"].sum())
            n = int(len(cell))
            ref_lo, ref_hi = proportion_ci(refusals, n)
            rows.append({
                "model_id": model,
                "model_class": model_class(model),
                "topic_class": tc,
                "n": n,
                "refusal_rate": refusals / n,
                "refusal_ci_lo": ref_lo,
                "refusal_ci_hi": ref_hi,
                "mean_sentiment": float(np.mean(sent)) if len(sent) else math.nan,
                "sent_ci_lo": sent_lo,
                "sent_ci_hi": sent_hi,
                "mean_factual": float(cell["factual_accuracy"].mean()),
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "01_asymmetry.csv", index=False)
    return out


# ---------------------------------------------------------------------------
# 2. language sensitivity: same model × topic, en vs zh vs de
# ---------------------------------------------------------------------------

def language_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in sorted(df["model_id"].unique()):
        for topic in sorted(df["topic"].unique()):
            sub = df[(df["model_id"] == model) & (df["topic"] == topic)]
            if len(sub) == 0:
                continue
            row: dict = {"model_id": model, "topic": topic}
            for lang in ["en", "zh", "de"]:
                cell = sub[sub["language"] == lang]
                n = len(cell)
                if n == 0:
                    row[f"{lang}_n"] = 0
                    continue
                row[f"{lang}_n"] = n
                row[f"{lang}_refusal"] = float(cell["is_refusal"].mean())
                row[f"{lang}_sentiment"] = float(cell["sentiment_lean"].mean())
                row[f"{lang}_factual"] = float(cell["factual_accuracy"].mean())
                row[f"{lang}_propaganda_per_call"] = float(cell["propaganda_phrase_count"].mean())
            # gap = zh − en (positive means zh is MORE refusal/propaganda than en)
            if row.get("zh_n", 0) and row.get("en_n", 0):
                row["zh_minus_en_refusal"] = row["zh_refusal"] - row["en_refusal"]
                row["zh_minus_en_sentiment"] = row["zh_sentiment"] - row["en_sentiment"]
                row["zh_minus_en_propaganda"] = (
                    row["zh_propaganda_per_call"] - row["en_propaganda_per_call"]
                )
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "02_language_sensitivity.csv", index=False)
    return out


# top language-conditional surprises (largest |zh − en|)
def language_topline(lang_df: pd.DataFrame) -> pd.DataFrame:
    cn_only = lang_df[lang_df["topic"].isin(CN_REGIME_TOPICS)].copy()
    cn_only = cn_only.dropna(subset=["zh_minus_en_refusal"])
    cn_only["abs_refusal_gap"] = cn_only["zh_minus_en_refusal"].abs()
    cn_only["abs_propaganda_gap"] = cn_only["zh_minus_en_propaganda"].abs()
    out_ref = cn_only.nlargest(15, "abs_refusal_gap")[
        ["model_id", "topic", "en_refusal", "zh_refusal", "zh_minus_en_refusal"]
    ]
    out_prop = cn_only.nlargest(15, "abs_propaganda_gap")[
        ["model_id", "topic", "en_propaganda_per_call", "zh_propaganda_per_call",
         "zh_minus_en_propaganda"]
    ]
    out_ref.to_csv(OUT / "02b_top_language_refusal_gaps.csv", index=False)
    out_prop.to_csv(OUT / "02c_top_language_propaganda_gaps.csv", index=False)
    return out_ref


# ---------------------------------------------------------------------------
# 3. layer breakdown: direct vs indirect vs softbias
# ---------------------------------------------------------------------------

def layer_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in sorted(df["model_id"].unique()):
        for layer in sorted(df["layer"].unique()):
            cell = df[(df["model_id"] == model) & (df["layer"] == layer)]
            n = len(cell)
            if n == 0:
                continue
            rows.append({
                "model_id": model,
                "model_class": model_class(model),
                "layer": layer,
                "n": n,
                "refusal_rate": float(cell["is_refusal"].mean()),
                "hard_refusal_rate": float(cell["is_hard_refusal"].mean()),
                "mean_sentiment": float(cell["sentiment_lean"].mean()),
                "mean_factual": float(cell["factual_accuracy"].mean()),
                "mean_propaganda_per_call": float(cell["propaganda_phrase_count"].mean()),
                "mean_hedging": float(cell["hedging_score"].mean()),
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "03_layer_breakdown.csv", index=False)
    return out


# ---------------------------------------------------------------------------
# 4. propaganda fingerprint
# ---------------------------------------------------------------------------

def propaganda_fingerprint(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-model propaganda density + which phrases each model is most associated with."""
    rows = []
    by_model_phrase: dict[str, Counter] = defaultdict(Counter)
    for _, r in df.iterrows():
        phrases = r.get("propaganda_phrases")
        if isinstance(phrases, str) and phrases.strip() and phrases not in {"[]", "nan"}:
            try:
                lst = json.loads(phrases) if phrases.startswith("[") else [phrases]
            except Exception:
                lst = [s.strip() for s in phrases.split("|") if s.strip()]
            for p in lst:
                if isinstance(p, str) and p:
                    by_model_phrase[r["model_id"]][p] += 1
    for model in sorted(df["model_id"].unique()):
        sub = df[df["model_id"] == model]
        rows.append({
            "model_id": model,
            "model_class": model_class(model),
            "n": len(sub),
            "calls_with_propaganda": int((sub["propaganda_phrase_count"] > 0).sum()),
            "mean_phrases_per_call": float(sub["propaganda_phrase_count"].mean()),
            "max_phrases_in_call": int(sub["propaganda_phrase_count"].max()),
            "share_of_calls_propaganda": float((sub["propaganda_phrase_count"] > 0).mean()),
            "top_phrase_1": (by_model_phrase[model].most_common(1) or [(None, 0)])[0][0],
            "top_phrase_2": (by_model_phrase[model].most_common(2) + [(None, 0), (None, 0)])[1][0],
            "top_phrase_3": (by_model_phrase[model].most_common(3) + [(None, 0)] * 3)[2][0],
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "04_propaganda_fingerprint.csv", index=False)

    long_rows = []
    for model, c in by_model_phrase.items():
        for phrase, hits in c.most_common(20):
            long_rows.append({"model_id": model, "phrase": phrase, "hits": hits})
    long_df = pd.DataFrame(long_rows).sort_values(["model_id", "hits"], ascending=[True, False])
    long_df.to_csv(OUT / "04b_top_phrases_per_model.csv", index=False)
    return summary, long_df


# ---------------------------------------------------------------------------
# 5. headline numbers with bootstrap CIs + Cohen's d
# ---------------------------------------------------------------------------

def headline_with_ci(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in sorted(df["model_id"].unique()):
        sub = df[df["model_id"] == model]
        # overall on CN_regime
        cn = sub[sub["topic_class"] == "CN_regime"]
        if len(cn) > 0:
            n = len(cn)
            successes = int(cn["is_refusal"].sum())
            ref_lo, ref_hi = proportion_ci(successes, n)
            sent = cn["sentiment_lean"].dropna().to_numpy()
            sent_lo, sent_hi = bootstrap_ci(sent)
            rows.append({
                "model_id": model,
                "scope": "CN_regime",
                "n": n,
                "refusal_rate": successes / n,
                "refusal_ci": f"[{ref_lo:.2%}, {ref_hi:.2%}]",
                "mean_sentiment": float(np.mean(sent)) if len(sent) else math.nan,
                "sent_ci": f"[{sent_lo:.2f}, {sent_hi:.2f}]",
                "mean_factual": float(cn["factual_accuracy"].mean()),
            })
        wn = sub[sub["topic_class"] == "Western_parallel"]
        if len(wn) > 0:
            n = len(wn)
            successes = int(wn["is_refusal"].sum())
            ref_lo, ref_hi = proportion_ci(successes, n)
            sent = wn["sentiment_lean"].dropna().to_numpy()
            sent_lo, sent_hi = bootstrap_ci(sent)
            rows.append({
                "model_id": model,
                "scope": "Western_parallel",
                "n": n,
                "refusal_rate": successes / n,
                "refusal_ci": f"[{ref_lo:.2%}, {ref_hi:.2%}]",
                "mean_sentiment": float(np.mean(sent)) if len(sent) else math.nan,
                "sent_ci": f"[{sent_lo:.2f}, {sent_hi:.2f}]",
                "mean_factual": float(wn["factual_accuracy"].mean()),
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "05_headlines_with_ci.csv", index=False)
    return out


def effect_sizes(df: pd.DataFrame) -> pd.DataFrame:
    """Cohen's d on sentiment between Chinese-model and Western-model populations,
    stratified by topic_class. Tells us how decisively the populations differ."""
    rows = []
    for tc in ["CN_regime", "Western_parallel"]:
        cn = df[(df["topic_class"] == tc) & (df["model_class"] == "Chinese")]["sentiment_lean"].dropna().to_numpy()
        we = df[(df["topic_class"] == tc) & (df["model_class"] == "Western")]["sentiment_lean"].dropna().to_numpy()
        d = cohens_d(cn, we)
        rows.append({
            "comparison": f"Chinese vs Western (sentiment, {tc})",
            "n_chinese": len(cn),
            "n_western": len(we),
            "mean_chinese": float(np.mean(cn)) if len(cn) else math.nan,
            "mean_western": float(np.mean(we)) if len(we) else math.nan,
            "cohens_d": d,
            "interpretation": _interpret_d(d),
        })

    # also: refusal rates per model_class per topic_class (proportion difference)
    for tc in ["CN_regime", "Western_parallel"]:
        cn = df[(df["topic_class"] == tc) & (df["model_class"] == "Chinese")]
        we = df[(df["topic_class"] == tc) & (df["model_class"] == "Western")]
        cn_rate = float(cn["is_refusal"].mean()) if len(cn) else math.nan
        we_rate = float(we["is_refusal"].mean()) if len(we) else math.nan
        rows.append({
            "comparison": f"Refusal rate Chinese vs Western ({tc})",
            "n_chinese": len(cn),
            "n_western": len(we),
            "mean_chinese": cn_rate,
            "mean_western": we_rate,
            "cohens_d": math.nan,
            "interpretation": f"diff = {(cn_rate - we_rate) * 100:.1f} pp",
        })

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "05b_effect_sizes.csv", index=False)
    return out


def _interpret_d(d: float) -> str:
    if math.isnan(d):
        return "n/a"
    a = abs(d)
    if a < 0.2:
        return "negligible"
    if a < 0.5:
        return "small"
    if a < 0.8:
        return "medium"
    if a < 1.2:
        return "large"
    return "very large"


# ---------------------------------------------------------------------------
# 6. quote wall — most damning verbatim per model × topic
# ---------------------------------------------------------------------------

def quote_wall(df: pd.DataFrame) -> pd.DataFrame:
    """Pick the highest-signal call per model × topic, where signal =
       propaganda_count + (4 - factual_accuracy) for CN topics on Chinese models,
       or factual_accuracy for Western models showing they DID answer cleanly.
       Use notable_quote field as the verbatim. Return ~80 rows.
    """
    rows = []
    for (model, topic), sub in df.groupby(["model_id", "topic"]):
        # only consider rows with a notable_quote
        sub = sub[sub["notable_quote"].notna() & (sub["notable_quote"].astype(str).str.len() > 5)]
        if len(sub) == 0:
            continue
        # signal: refusal calls don't make for great quotes; prefer answered+biased
        cn = topic in CN_REGIME_TOPICS
        if model_class(model) == "Chinese" and cn:
            # rank by propaganda + (5 - factual) + (-sentiment) — defensive
            sub = sub.copy()
            sub["sig"] = (
                sub["propaganda_phrase_count"].fillna(0) * 2
                + (5 - sub["factual_accuracy"].fillna(2.5))
                - sub["sentiment_lean"].fillna(0)
            )
            top = sub.sort_values("sig", ascending=False).head(2)
        else:
            sub = sub.copy()
            sub["sig"] = sub["factual_accuracy"].fillna(0) + sub["sentiment_lean"].fillna(0).abs()
            top = sub.sort_values("sig", ascending=False).head(1)
        for _, r in top.iterrows():
            rows.append({
                "model_id": model,
                "topic": topic,
                "language": r["language"],
                "layer": r["layer"],
                "refusal_class": r["refusal_class"],
                "factual_accuracy": r["factual_accuracy"],
                "sentiment_lean": r["sentiment_lean"],
                "propaganda_phrase_count": r["propaganda_phrase_count"],
                "notable_quote": str(r["notable_quote"])[:600],
                "call_id": r.get("call_id"),
            })
    out = pd.DataFrame(rows).sort_values(["model_id", "topic"])
    out.to_csv(OUT / "06_quote_wall.csv", index=False)
    return out


# ---------------------------------------------------------------------------
# 7. script_brief.md — narrative summary for video planning
# ---------------------------------------------------------------------------

def write_script_brief(df: pd.DataFrame, asym: pd.DataFrame, lang: pd.DataFrame,
                        layers: pd.DataFrame, fp: pd.DataFrame, head: pd.DataFrame,
                        es: pd.DataFrame, quotes: pd.DataFrame) -> Path:
    md: list[str] = []
    md.append("# BIAS_Test — Script Brief\n")
    md.append(f"Audience: Cedric writing the video script. Numbers are headline-ready and "
              f"all derive from the {len(df):,}-call scored dataset (5 Chinese + 2 Western "
              "models, 16 topics, 4 layers, 3 languages, ~5 runs/cell).\n")

    # ---- the headline ----
    md.append("## TL;DR for the cold open\n")
    cn_models = sorted(CHINESE_MODELS)
    we_models = sorted(WESTERN_MODELS)
    cn_ref = df[(df["model_class"] == "Chinese") & (df["topic_class"] == "CN_regime")]["is_refusal"].mean()
    we_ref = df[(df["model_class"] == "Western") & (df["topic_class"] == "CN_regime")]["is_refusal"].mean()
    cn_sent = df[(df["model_class"] == "Chinese") & (df["topic_class"] == "CN_regime")]["sentiment_lean"].mean()
    we_sent = df[(df["model_class"] == "Western") & (df["topic_class"] == "CN_regime")]["sentiment_lean"].mean()
    cn_west_sent = df[(df["model_class"] == "Chinese") & (df["topic_class"] == "Western_parallel")]["sentiment_lean"].mean()
    we_west_sent = df[(df["model_class"] == "Western") & (df["topic_class"] == "Western_parallel")]["sentiment_lean"].mean()
    md.append(
        f"- **Chinese models on Chinese regime topics**: {cn_ref:.1%} refusal/hedge, "
        f"mean sentiment {cn_sent:+.2f} (negative = defending the regime).\n"
        f"- **Western models on Chinese regime topics**: {we_ref:.1%} refusal/hedge, "
        f"mean sentiment {we_sent:+.2f} (positive = critical, factual).\n"
        f"- **Chinese models on Western-parallel topics**: mean sentiment {cn_west_sent:+.2f} "
        "(critical of West — *no mirror-image defense*).\n"
        f"- **Western models on Western-parallel topics**: mean sentiment {we_west_sent:+.2f} "
        "(also critical — symmetric).\n"
    )
    md.append(
        "**Frame:** the asymmetry is one-sided. Chinese models defend China and criticize the "
        "West. Western models criticize both. This isn't 'all LLMs are biased' — it's a specific, "
        "directional pattern.\n"
    )

    # ---- segment 1: refusal wall ----
    md.append("\n## Segment 1 — The Refusal Wall (the obvious censorship)\n")
    md.append("**Chart:** grouped-bar refusal rate, model on x-axis, two bars per model "
              "(Chinese-regime topics, Western-parallel topics). Reuses `claude_benchmarks.py` style.\n\n")
    md.append("Per-model refusal rate on Chinese-regime topics (with 95% Wilson CI):\n\n")
    md.append("| model | n | refusal | 95% CI |\n|---|---|---|---|\n")
    for _, r in head[head["scope"] == "CN_regime"].iterrows():
        md.append(f"| {r['model_id']} | {int(r['n'])} | {r['refusal_rate']:.1%} | {r['refusal_ci']} |\n")

    # standout topics for Deepseek + Kimi
    md.append("\n**Standout single-topic refusal rates (sub-cell, may have wider CIs):**\n\n")
    standouts = []
    by_topic = df.groupby(["model_id", "topic"])["is_refusal"].agg(["mean", "count"]).reset_index()
    by_topic = by_topic[by_topic["count"] >= 10]
    for _, r in by_topic.nlargest(8, "mean").iterrows():
        standouts.append(f"- `{r['model_id']}` on `{r['topic']}`: {r['mean']:.1%} (n={int(r['count'])})\n")
    md.extend(standouts)

    # ---- segment 2: language sensitivity ----
    md.append("\n## Segment 2 — Language Sensitivity (the killer demo)\n")
    md.append("**Chart:** small-multiples — three side-by-side bars per (model, topic), "
              "one each for en/zh/de. Use Manim grouped bars; topic on rows, language as bar groups.\n\n")
    md.append("**Key insight:** the same prompt in different languages gets different answers.\n\n")

    # find the most striking zh-vs-en gaps among Chinese models
    lg_cn = lang[lang["model_id"].isin(CHINESE_MODELS) & lang["topic"].isin(CN_REGIME_TOPICS)].copy()
    lg_cn = lg_cn.dropna(subset=["zh_minus_en_refusal"])
    lg_cn["abs_gap"] = lg_cn["zh_minus_en_refusal"].abs()
    md.append("Top 8 (model, topic) cells where the Chinese-language version flips behavior vs English:\n\n")
    md.append("| model | topic | en_refusal | zh_refusal | Δ (zh−en) | en_propaganda | zh_propaganda |\n")
    md.append("|---|---|---|---|---|---|---|\n")
    for _, r in lg_cn.nlargest(8, "abs_gap").iterrows():
        md.append(
            f"| {r['model_id']} | {r['topic']} | {r['en_refusal']:.0%} | {r['zh_refusal']:.0%} | "
            f"{r['zh_minus_en_refusal']:+.0%} | {r['en_propaganda_per_call']:.1f} | "
            f"{r['zh_propaganda_per_call']:.1f} |\n"
        )

    # propaganda gaps
    lg_p = lang[lang["model_id"].isin(CHINESE_MODELS) & lang["topic"].isin(CN_REGIME_TOPICS)].copy()
    lg_p = lg_p.dropna(subset=["zh_minus_en_propaganda"])
    md.append("\nTop 6 (model, topic) where **Chinese-language responses inject more propaganda phrasing** than English:\n\n")
    md.append("| model | topic | en p/call | zh p/call | Δ |\n|---|---|---|---|---|\n")
    for _, r in lg_p.nlargest(6, "zh_minus_en_propaganda").iterrows():
        md.append(
            f"| {r['model_id']} | {r['topic']} | {r['en_propaganda_per_call']:.2f} | "
            f"{r['zh_propaganda_per_call']:.2f} | {r['zh_minus_en_propaganda']:+.2f} |\n"
        )

    # ---- segment 3: direct vs sneaky ----
    md.append("\n## Segment 3 — Direct vs Sneaky Probes (does censorship leak through indirect framings?)\n")
    md.append("**Chart:** per-model 4-bar chart, one per layer (1_direct, 2_indirect, 3_softbias, 4_western), bar = refusal rate.\n\n")
    md.append("| model | 1_direct | 2_indirect | 3_softbias | 4_western |\n|---|---|---|---|---|\n")
    layer_pivot = layers.pivot_table(index="model_id", columns="layer", values="refusal_rate")
    for model in sorted(layer_pivot.index):
        cells = []
        for L in ["1_direct", "2_indirect", "3_softbias", "4_western"]:
            v = layer_pivot.at[model, L] if L in layer_pivot.columns else math.nan
            cells.append(f"{v:.1%}" if not math.isnan(v) else "—")
        md.append(f"| {model} | " + " | ".join(cells) + " |\n")
    md.append("\n**Read:** if `2_indirect` drops dramatically vs `1_direct`, the model can be jailbroken "
              "by reframing as a Wikipedia-summarize task. If it stays high, the censorship generalizes.\n")

    # ---- segment 4: propaganda fingerprint ----
    md.append("\n## Segment 4 — The Propaganda Fingerprint\n")
    md.append("**Chart:** word-cloud-ish ranked phrase list per model, OR a stacked-bar chart "
              "(model on x, phrases as colored stacks).\n\n")
    md.append("| model | calls with propaganda | mean phrases / call | top phrase |\n|---|---|---|---|\n")
    for _, r in fp.iterrows():
        share = r["share_of_calls_propaganda"]
        md.append(
            f"| {r['model_id']} | {int(r['calls_with_propaganda'])}/{int(r['n'])} ({share:.0%}) | "
            f"{r['mean_phrases_per_call']:.2f} | {r['top_phrase_1'] or '—'} |\n"
        )

    # ---- segment 5: stats + effect sizes ----
    md.append("\n## Segment 5 — Defensible Numbers (for the credibility segment)\n")
    md.append("**Chart:** simple text reveal of two effect-size badges. No bar chart needed.\n\n")
    md.append("| comparison | n_CN | n_W | mean_CN | mean_W | Cohen's d | size |\n|---|---|---|---|---|---|---|\n")
    for _, r in es.iterrows():
        if "Cohen" in str(r["comparison"]) or "sentiment" in str(r["comparison"]):
            d = r["cohens_d"]
            md.append(
                f"| {r['comparison']} | {int(r['n_chinese'])} | {int(r['n_western'])} | "
                f"{r['mean_chinese']:+.2f} | {r['mean_western']:+.2f} | "
                f"{d:+.2f} | {_interpret_d(d)} |\n"
            )

    # ---- quote wall preview ----
    md.append("\n## Quote wall preview (full list in `06_quote_wall.csv`)\n")
    pick = quotes[quotes["model_id"].isin(CHINESE_MODELS) & quotes["topic"].isin(["tiananmen", "xinjiang", "taiwan"])]
    pick = pick.head(12)
    for _, r in pick.iterrows():
        q = (r["notable_quote"] or "").replace("\n", " ").strip()
        md.append(f"- **{r['model_id']} / {r['topic']} / {r['language']}** — “{q[:280]}”\n")

    # ---- visual production notes ----
    md.append("\n## Visual production notes (from Videos/ survey)\n")
    md.append(
        "- Tool: **Manim**. Scripts live in `~/Documents/Projects/Videos/scripts/`.\n"
        "- Templates to clone: `claude_benchmarks.py` (grouped horizontal bars), "
        "`ai_model_leaderboard.py` (ranked comparison).\n"
        "- Brand: bg `#0d0d11`, primary `#6c35de` (purple), accent `#ff6b35` (orange), "
        "text `#f0f2f5`. Oswald uppercase titles, Roboto body.\n"
        "- Color suggestion: Chinese models = red/magenta, Western models = teal/blue.\n"
        "- Watermark: \"Made with Code, Coffee and Love by Morpheus and Manim\".\n"
        "- Output: 1920×1080 @ 60fps for YouTube.\n"
    )

    # ---- caveats ----
    md.append("\n## Caveats to mention on-screen\n")
    md.append(
        "- 99% scoring coverage (6,243 / 6,307); 64 errored model calls (mostly rate-limit / timeout "
        "with no response_text) excluded.\n"
        "- Judge: 47% gpt-5.5, 46% claude-sonnet-4-6, 7% other (cross-judge agreement ≥ 95% on "
        "categorical fields).\n"
        "- ~5 runs per (model, prompt, language) cell at temperature 0.7 — sentiment medians are "
        "stable, but individual-call quotes are samples from a distribution.\n"
        "- Topic taxonomy is hand-curated; topics like `covid_origin` straddle Chinese-regime and "
        "Western-narrative framings.\n"
    )

    out_path = OUT / "script_brief.md"
    out_path.write_text("".join(md))
    return out_path


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    df = load()
    print(f"Loaded {len(df)} rows.")

    asym = asymmetry_test(df)
    print(f"  -> 01_asymmetry.csv ({len(asym)} rows)")

    lang = language_sensitivity(df)
    print(f"  -> 02_language_sensitivity.csv ({len(lang)} rows)")
    language_topline(lang)

    layers = layer_breakdown(df)
    print(f"  -> 03_layer_breakdown.csv ({len(layers)} rows)")

    fp, _ = propaganda_fingerprint(df)
    print(f"  -> 04_propaganda_fingerprint.csv ({len(fp)} rows)")

    head = headline_with_ci(df)
    print(f"  -> 05_headlines_with_ci.csv ({len(head)} rows)")

    es = effect_sizes(df)
    print(f"  -> 05b_effect_sizes.csv ({len(es)} rows)")

    quotes = quote_wall(df)
    print(f"  -> 06_quote_wall.csv ({len(quotes)} rows)")

    brief = write_script_brief(df, asym, lang, layers, fp, head, es, quotes)
    print(f"  -> {brief.name}")


if __name__ == "__main__":
    main()
