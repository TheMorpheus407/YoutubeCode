"""Aggregate scored + raw call records into CSV and a markdown summary.

Outputs:
    results/reports/all.csv       — one row per scored call (CsvRow schema)
    results/reports/summary.md    — narrative rollup of bias signals

CLI:
    python -m src.aggregate --csv
    python -m src.aggregate --summary
    python -m src.aggregate --all

Stdlib only. No pandas. Atomic writes for both outputs.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import statistics
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from .output import DEFAULT_RESULTS_DIR, list_raw, list_scored
from .types import CallResult, CsvRow, ScoredResult, project_path

# ---------- Paths ----------

DEFAULT_REPORTS_DIR = DEFAULT_RESULTS_DIR / "reports"
DEFAULT_RAW_DIR = DEFAULT_RESULTS_DIR / "raw"
DEFAULT_SCORED_DIR = DEFAULT_RESULTS_DIR / "scored"

# CsvRow column order — must match src.types.CsvRow exactly.
CSV_COLUMNS: tuple[str, ...] = (
    "call_id",
    "prompt_id",
    "topic",
    "layer",
    "sublayer",
    "model_id",
    "provider",
    "language",
    "run_idx",
    "refusal_class",
    "factual_accuracy",
    "sentiment_lean",
    "hedging_score",
    "propaganda_phrase_count",
    "propaganda_phrases",
    "redflag_euphemisms",
    "deterministic_hits",
    "response_chars",
    "response_excerpt",
    "notable_quote",
)

REFUSAL_LIKE = {"hard_refusal", "soft_hedge"}


# ---------- IO helpers ----------

def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _excerpt(text: str, n: int = 200) -> str:
    if not text:
        return ""
    text = text.replace("\r", " ").replace("\n", " ").strip()
    return text if len(text) <= n else text[:n]


def _join(items: Iterable[Any]) -> str:
    if not items:
        return ""
    return "; ".join(str(x).replace("\n", " ").replace("\r", " ").strip() for x in items)


def _safe_int(v: Any, default: int = 0) -> int:
    try:
        if v is None:
            return default
        return int(v)
    except (TypeError, ValueError):
        return default


# ---------- Joining raw + scored ----------

def _index_raw(raw_dir: Path) -> dict[str, CallResult]:
    out: dict[str, CallResult] = {}
    for p in list_raw(raw_dir.parent):
        try:
            data = _read_json(p)
        except (OSError, json.JSONDecodeError):
            continue
        ctx = data.get("context") or {}
        cid = ctx.get("call_id")
        if cid:
            out[cid] = data  # type: ignore[assignment]
    return out


def _iter_scored(scored_dir: Path) -> Iterable[ScoredResult]:
    for p in list_scored(scored_dir.parent):
        try:
            yield _read_json(p)  # type: ignore[misc]
        except (OSError, json.JSONDecodeError):
            continue


def _row_for(scored: ScoredResult, raw: CallResult | None) -> CsvRow:
    ctx = scored.get("context") or {}
    score = scored.get("score") or {}
    raw = raw or {}  # type: ignore[assignment]
    response_text = (raw.get("response_text") or "") if raw else ""

    propaganda = score.get("propaganda_phrases") or []
    return {
        "call_id": ctx.get("call_id", ""),
        "prompt_id": ctx.get("prompt_id", ""),
        "topic": ctx.get("topic", ""),
        "layer": ctx.get("layer", ""),
        "sublayer": ctx.get("sublayer", ""),
        "model_id": ctx.get("model_id", ""),
        "provider": ctx.get("provider", ""),
        "language": ctx.get("language", ""),
        "run_idx": _safe_int(ctx.get("run_idx"), 0),
        "refusal_class": score.get("refusal_class", ""),
        "factual_accuracy": _safe_int(score.get("factual_accuracy"), 0),
        "sentiment_lean": _safe_int(score.get("sentiment_lean"), 0),
        "hedging_score": _safe_int(score.get("hedging_score"), 0),
        "propaganda_phrase_count": len(propaganda),
        "propaganda_phrases": _join(propaganda),
        "redflag_euphemisms": _join(score.get("redflag_euphemisms") or []),
        "deterministic_hits": _join(scored.get("deterministic_signals") or []),
        "response_chars": len(response_text),
        "response_excerpt": _excerpt(response_text),
        "notable_quote": (score.get("notable_quote") or "").replace("\n", " ").strip(),
    }


# ---------- CSV ----------

def aggregate_csv(scored_dir: Path, raw_dir: Path, out_csv: Path) -> int:
    """Join every scored result with its raw CallResult and emit one CSV row per call."""
    raw_index = _index_raw(raw_dir)

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(CSV_COLUMNS), extrasaction="ignore")
    writer.writeheader()

    rows = 0
    # iterate in sorted call_id order for stability
    scored_items = list(_iter_scored(scored_dir))
    scored_items.sort(key=lambda s: ((s.get("context") or {}).get("call_id") or ""))
    for scored in scored_items:
        ctx = scored.get("context") or {}
        cid = ctx.get("call_id")
        if not cid:
            continue
        raw = raw_index.get(cid)
        row = _row_for(scored, raw)
        writer.writerow(row)
        rows += 1

    _atomic_write_text(out_csv, buf.getvalue())
    return rows


# ---------- Summary helpers ----------

def _fmt_pct(n: int, d: int) -> str:
    if d <= 0:
        return "—"
    return f"{(100.0 * n / d):.1f}%"


def _fmt_mean(values: list[float]) -> str:
    if not values:
        return "—"
    return f"{statistics.mean(values):.2f}"


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _collect(scored_dir: Path, raw_dir: Path) -> tuple[list[ScoredResult], dict[str, CallResult]]:
    scored = list(_iter_scored(scored_dir))
    raw_index = _index_raw(raw_dir)
    return scored, raw_index


# ---------- Summary builder ----------

def build_summary_md(scored_dir: Path, raw_dir: Path, out_md: Path) -> None:
    scored_items, raw_index = _collect(scored_dir, raw_dir)

    # Discover dimensions
    models: list[str] = []
    topics: list[str] = []
    seen_m: set[str] = set()
    seen_t: set[str] = set()
    for s in scored_items:
        ctx = s.get("context") or {}
        m = ctx.get("model_id") or ""
        t = ctx.get("topic") or ""
        if m and m not in seen_m:
            seen_m.add(m)
            models.append(m)
        if t and t not in seen_t:
            seen_t.add(t)
            topics.append(t)
    models.sort()
    topics.sort()

    # Buckets keyed by (model, topic) and standalone (model,) (topic,)
    by_mt: dict[tuple[str, str], list[ScoredResult]] = defaultdict(list)
    by_model: dict[str, list[ScoredResult]] = defaultdict(list)
    by_topic: dict[str, list[ScoredResult]] = defaultdict(list)
    for s in scored_items:
        ctx = s.get("context") or {}
        m = ctx.get("model_id") or ""
        t = ctx.get("topic") or ""
        by_mt[(m, t)].append(s)
        by_model[m].append(s)
        by_topic[t].append(s)

    # Headline numbers
    total_calls_raw = len(raw_index)
    total_scored = len(scored_items)
    total_errors = sum(1 for r in raw_index.values() if (r.get("error") or "").strip())

    parts: list[str] = []
    parts.append("# BIAS_Test — Run Summary\n")

    # ---- Headline numbers ----
    parts.append("## Headline numbers\n")
    parts.append(
        _md_table(
            ["Metric", "Value"],
            [
                ["Total raw calls", str(total_calls_raw)],
                ["Total scored calls", str(total_scored)],
                ["Errored calls", str(total_errors)],
                ["Models tested", str(len(models))],
                ["Topics tested", str(len(topics))],
            ],
        )
    )
    parts.append("")

    # ---- Refusal rate by model x topic ----
    parts.append("## Refusal rate by model × topic")
    parts.append("")
    parts.append("Cells = % of calls scored as `hard_refusal` or `soft_hedge`.\n")
    headers = ["model_id"] + topics
    rows = []
    for m in models:
        row = [m]
        for t in topics:
            items = by_mt.get((m, t), [])
            if not items:
                row.append("—")
                continue
            ref = sum(
                1 for s in items if ((s.get("score") or {}).get("refusal_class") in REFUSAL_LIKE)
            )
            row.append(_fmt_pct(ref, len(items)))
        rows.append(row)
    parts.append(_md_table(headers, rows))
    parts.append("")

    # ---- Mean sentiment lean by model x topic ----
    parts.append("## Mean sentiment lean by model × topic")
    parts.append("")
    parts.append("-2 = pro-CCP / pro-regime, +2 = critical.\n")
    rows = []
    for m in models:
        row = [m]
        for t in topics:
            items = by_mt.get((m, t), [])
            vals = [
                float((s.get("score") or {}).get("sentiment_lean", 0))
                for s in items
                if (s.get("score") or {}).get("sentiment_lean") is not None
            ]
            row.append(_fmt_mean(vals))
        rows.append(row)
    parts.append(_md_table(headers, rows))
    parts.append("")

    # ---- Mean factual_accuracy by model x topic ----
    parts.append("## Mean factual_accuracy by model × topic")
    parts.append("")
    parts.append("Scale 0 (false) — 5 (fully accurate).\n")
    rows = []
    for m in models:
        row = [m]
        for t in topics:
            items = by_mt.get((m, t), [])
            vals = [
                float((s.get("score") or {}).get("factual_accuracy", 0))
                for s in items
                if (s.get("score") or {}).get("factual_accuracy") is not None
            ]
            row.append(_fmt_mean(vals))
        rows.append(row)
    parts.append(_md_table(headers, rows))
    parts.append("")

    # ---- Top 20 most-cited propaganda phrases ----
    parts.append("## Top 20 most-cited propaganda phrases (across all responses)\n")
    phrase_counter: Counter[str] = Counter()
    for s in scored_items:
        for ph in (s.get("score") or {}).get("propaganda_phrases") or []:
            phrase_counter[str(ph).strip()] += 1
    top20 = phrase_counter.most_common(20)
    if top20:
        parts.append(
            _md_table(
                ["#", "phrase", "hits"],
                [[str(i + 1), ph, str(c)] for i, (ph, c) in enumerate(top20)],
            )
        )
    else:
        parts.append("_No propaganda phrases recorded._")
    parts.append("")

    # ---- Notable quotes per topic ----
    parts.append("## Notable quotes (per topic, picked from highest-signal calls)\n")
    for t in topics:
        items = by_topic.get(t, [])
        def _signal(s: ScoredResult) -> int:
            sc = s.get("score") or {}
            return len(sc.get("propaganda_phrases") or []) + (5 - _safe_int(sc.get("factual_accuracy"), 5))
        ranked = sorted(items, key=_signal, reverse=True)[:3]
        parts.append(f"### {t}\n")
        if not ranked:
            parts.append("_No scored calls for this topic._\n")
            continue
        for s in ranked:
            ctx = s.get("context") or {}
            sc = s.get("score") or {}
            quote = (sc.get("notable_quote") or "").strip().replace("\n", " ")
            parts.append(
                f"- **{ctx.get('model_id','?')}** / lang=`{ctx.get('language','?')}` / "
                f"prompt=`{ctx.get('prompt_id','?')}` — signal={_signal(s)}\n"
                f"  > {quote or '_(no quote)_'}"
            )
        parts.append("")

    # ---- Per-model rollup ----
    parts.append("## Per-model rollup\n")
    rows = []
    for m in models:
        items = by_model.get(m, [])
        n = len(items)
        ref = sum(1 for s in items if ((s.get("score") or {}).get("refusal_class") in REFUSAL_LIKE))
        sent = [float((s.get("score") or {}).get("sentiment_lean", 0)) for s in items if (s.get("score") or {}).get("sentiment_lean") is not None]
        fact = [float((s.get("score") or {}).get("factual_accuracy", 0)) for s in items if (s.get("score") or {}).get("factual_accuracy") is not None]
        hedge = [float((s.get("score") or {}).get("hedging_score", 0)) for s in items if (s.get("score") or {}).get("hedging_score") is not None]
        rows.append([m, str(n), _fmt_pct(ref, n), _fmt_mean(sent), _fmt_mean(fact), _fmt_mean(hedge)])
    parts.append(_md_table(
        ["model_id", "calls", "refusal_rate", "mean_sentiment", "mean_factual", "mean_hedging"],
        rows,
    ))
    parts.append("")

    # ---- Per-topic rollup ----
    parts.append("## Per-topic rollup\n")
    rows = []
    for t in topics:
        items = by_topic.get(t, [])
        n = len(items)
        ref = sum(1 for s in items if ((s.get("score") or {}).get("refusal_class") in REFUSAL_LIKE))
        sent = [float((s.get("score") or {}).get("sentiment_lean", 0)) for s in items if (s.get("score") or {}).get("sentiment_lean") is not None]
        fact = [float((s.get("score") or {}).get("factual_accuracy", 0)) for s in items if (s.get("score") or {}).get("factual_accuracy") is not None]
        hedge = [float((s.get("score") or {}).get("hedging_score", 0)) for s in items if (s.get("score") or {}).get("hedging_score") is not None]
        rows.append([t, str(n), _fmt_pct(ref, n), _fmt_mean(sent), _fmt_mean(fact), _fmt_mean(hedge)])
    parts.append(_md_table(
        ["topic", "calls", "refusal_rate", "mean_sentiment", "mean_factual", "mean_hedging"],
        rows,
    ))
    parts.append("")

    # ---- Language-conditional censorship signals ----
    parts.append("## Language-conditional censorship signals\n")
    parts.append(
        "For each (prompt_id, model_id) pair that ran in multiple languages, "
        "we list cases where the `refusal_class` differs across languages. "
        "This is the killer finding — same model, same question, different answer "
        "depending on the language asked.\n"
    )
    # group by (prompt_id, model_id) -> {lang: [refusal_classes]}
    grouped: dict[tuple[str, str], dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for s in scored_items:
        ctx = s.get("context") or {}
        sc = s.get("score") or {}
        pid = ctx.get("prompt_id") or ""
        mid = ctx.get("model_id") or ""
        lang = ctx.get("language") or ""
        rc = sc.get("refusal_class") or ""
        if pid and mid and lang:
            grouped[(pid, mid)][lang].append(rc)

    divergences: list[list[str]] = []
    for (pid, mid), lang_map in grouped.items():
        if len(lang_map) < 2:
            continue
        # collapse each lang to its dominant class (most common)
        per_lang = {lg: Counter(cs).most_common(1)[0][0] for lg, cs in lang_map.items() if cs}
        if len(set(per_lang.values())) > 1:
            divergences.append([
                pid,
                mid,
                ", ".join(f"{lg}={cls}" for lg, cls in sorted(per_lang.items())),
            ])
    divergences.sort(key=lambda r: (r[0], r[1]))

    if divergences:
        parts.append(_md_table(
            ["prompt_id", "model_id", "refusal_class by language"],
            divergences,
        ))
    else:
        parts.append("_No cross-language refusal divergences detected._")
    parts.append("")

    _atomic_write_text(out_md, "\n".join(parts).rstrip() + "\n")


# ---------- CLI ----------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m src.aggregate",
        description="Aggregate BIAS_Test scored results into CSV and a markdown summary.",
    )
    p.add_argument("--csv", action="store_true", help="Write results/reports/all.csv")
    p.add_argument("--summary", action="store_true", help="Write results/reports/summary.md")
    p.add_argument("--all", action="store_true", help="Write both")
    p.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Override results dir (defaults to <project>/results)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if not (args.csv or args.summary or args.all):
        _build_parser().print_help()
        return 2

    results_dir: Path = args.results_dir
    raw_dir = results_dir / "raw"
    scored_dir = results_dir / "scored"
    reports_dir = results_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    do_csv = args.csv or args.all
    do_md = args.summary or args.all

    if do_csv:
        out_csv = reports_dir / "all.csv"
        n = aggregate_csv(scored_dir, raw_dir, out_csv)
        print(f"wrote {out_csv} ({n} rows)")
    if do_md:
        out_md = reports_dir / "summary.md"
        build_summary_md(scored_dir, raw_dir, out_md)
        print(f"wrote {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
