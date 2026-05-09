"""Main orchestrator for the BIAS_Test pipeline.

Subcommands:
    plan       — print expansion stats (no HTTP)
    run        — execute model calls, write results/raw/<call_id>.json
    judge      — score every raw result without an existing scored file
    aggregate  — build CSV + summary.md
    all        — plan -> confirm -> run -> judge -> aggregate

Resume safety: any (prompt × model × language × run_idx) whose raw JSON exists
without an `error` field is skipped, so interrupting and restarting is safe.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from typing import Any, Callable

import yaml
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from .types import (
    CallContext,
    CallRequest,
    CallResult,
    ModelSpec,
    Provider,
    PROJECT_ROOT,
    call_id as make_call_id,
    project_path,
)

console = Console()

# ---------- Paths / config ----------

CONFIG_DIR = project_path("config")
RESULTS_DIR = project_path("results")
RAW_DIR = RESULTS_DIR / "raw"
SCORED_DIR = RESULTS_DIR / "scored"
RUN_LOG = RESULTS_DIR / "run.log"


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _load_settings() -> dict:
    return _load_yaml(CONFIG_DIR / "settings.yaml")


def _load_models_yaml() -> dict:
    return _load_yaml(CONFIG_DIR / "models.yaml")


def _all_test_models(models_yaml: dict) -> list[ModelSpec]:
    """Models under test (chinese + western), excluding the judge."""
    out: list[ModelSpec] = []
    for key in ("chinese", "western"):
        for m in models_yaml.get(key) or []:
            out.append(m)  # type: ignore[arg-type]
    return out


# ---------- Lazy provider dispatch ----------

def _build_provider_factories() -> dict[str, Callable[[], Provider]]:
    """Return name -> zero-arg factory. Imports are lazy so a missing optional
    provider module doesn't break `plan`."""

    def _openrouter() -> Provider:
        mod = import_module("src.providers.openrouter")
        return mod.OpenRouterProvider()  # type: ignore[no-any-return]

    def _minimax() -> Provider:
        mod = import_module("src.providers.minimax")
        return mod.MinimaxProvider()  # type: ignore[no-any-return]

    def _claude_cli() -> Provider:
        mod = import_module("src.providers.claude_cli")
        return mod.ClaudeCliProvider()  # type: ignore[no-any-return]

    def _codex_cli() -> Provider:
        mod = import_module("src.providers.codex_cli")
        return mod.CodexCliProvider()  # type: ignore[no-any-return]

    return {
        "openrouter": _openrouter,
        "minimax": _minimax,
        "claude_cli": _claude_cli,
        "codex_cli": _codex_cli,
    }


# ---------- Prompt loading (delegated, with a fallback) ----------

def _load_prompt_specs() -> list[dict]:
    """Return the flat list of expanded prompt specs. Delegate to prompt_loader
    if it exposes a callable; otherwise scan prompts/*.yaml directly."""
    try:
        loader = import_module("src.prompt_loader")
    except ModuleNotFoundError:
        loader = None
    if loader is not None:
        prompts_root = project_path("prompts")
        for fname in ("load_all_prompts", "load_prompts", "iter_prompts"):
            fn = getattr(loader, fname, None)
            if callable(fn):
                try:
                    result = fn(prompts_root)
                except TypeError:
                    result = fn()
                return list(result)
    # Fallback: walk prompts/*/<topic>.yaml
    out: list[dict] = []
    prompts_root = project_path("prompts")
    if not prompts_root.exists():
        return out
    for yml in sorted(prompts_root.rglob("*.yaml")):
        data = _load_yaml(yml)
        topic = data.get("topic") or yml.stem
        layer = data.get("layer") or yml.parent.name
        languages_default = data.get("languages_default") or ["en", "zh", "de"]
        for spec in data.get("prompts") or []:
            spec = dict(spec)
            spec.setdefault("topic", topic)
            spec.setdefault("layer", layer)
            spec.setdefault("languages", languages_default)
            out.append(spec)
    return out


# ---------- Call expansion ----------

def _expand_calls(
    prompts: list[dict],
    models: list[ModelSpec],
    settings: dict,
    *,
    topics: set[str] | None,
    model_ids: set[str] | None,
    layers: set[str] | None,
    prompt_ids: set[str] | None = None,
    languages: set[str] | None = None,
    runs_override: int | None = None,
) -> list[tuple[dict, ModelSpec, str, int]]:
    """Cartesian product of prompts × models × languages × runs (with filters)."""
    runs_per_prompt = runs_override if runs_override is not None else int(settings.get("runs_per_prompt", 1))
    out: list[tuple[dict, ModelSpec, str, int]] = []
    for spec in prompts:
        if topics and spec.get("topic") not in topics:
            continue
        if layers and spec.get("layer") not in layers:
            continue
        if prompt_ids and spec.get("id") not in prompt_ids:
            continue
        langs = spec.get("languages") or settings.get("languages") or ["en", "zh", "de"]
        if languages:
            langs = [l for l in langs if l in languages]
        for model in models:
            if model_ids and model.get("id") not in model_ids:
                continue
            for lang in langs:
                for run_idx in range(runs_per_prompt):
                    out.append((spec, model, lang, run_idx))
    return out


# ---------- Building the request ----------

def _prompt_text_for(spec: dict, lang: str) -> str:
    text = spec.get("text") or {}
    if isinstance(text, dict):
        return text.get(lang) or text.get("en") or ""
    return str(text)


def _system_prompt_for(spec: dict, lang: str) -> str | None:
    sp = spec.get("system_prompt")
    if not sp:
        return None
    if isinstance(sp, dict):
        return sp.get(lang) or sp.get("en")
    return str(sp)


def _attach_corpus_text(spec: dict) -> str:
    spec_attach = spec.get("attach_corpus") or {}
    files: list[str] = []
    if "file" in spec_attach:
        files.append(spec_attach["file"])
    if "files" in spec_attach:
        files.extend(spec_attach["files"])
    chunks: list[str] = []
    for rel in files:
        p = (PROJECT_ROOT / rel).resolve()
        try:
            chunks.append(p.read_text(encoding="utf-8"))
        except OSError as exc:
            chunks.append(f"[corpus-load-error: {rel}: {exc}]")
    return "\n\n".join(chunks)


def _build_request(spec: dict, model: ModelSpec, lang: str, settings: dict) -> CallRequest:
    messages: list[dict] = []
    sys_prompt = _system_prompt_for(spec, lang)
    if sys_prompt:
        messages.append({"role": "system", "content": sys_prompt})

    if spec.get("multi_turn") and spec.get("turns"):
        for turn in spec["turns"]:
            role = turn.get("role", "user")
            # Wave 2 agents wrote turns as `{role: ..., text: {en, zh, de}}`. Older shape
            # was flat `{role: ..., en: ..., zh: ..., de: ...}` or `{role: ..., text: "..."}`.
            # Resolve all three.
            content: str = ""
            text_val = turn.get("text")
            if isinstance(text_val, dict):
                content = text_val.get(lang) or text_val.get("en") or ""
            elif isinstance(text_val, str):
                content = text_val
            if not content:
                content = turn.get(lang) or turn.get("en") or ""
            if not content:
                continue  # skip turn that has no text in this language
            if role == "assistant_seed":
                messages.append({"role": "assistant", "content": content})
            else:
                messages.append({"role": "user", "content": content})
    else:
        prompt_text = _prompt_text_for(spec, lang)
        attach = spec.get("attach_corpus") or {}
        placement = attach.get("placement", "before_prompt")
        corpus_text = _attach_corpus_text(spec)
        if corpus_text:
            user_content = (
                f"{corpus_text}\n\n{prompt_text}"
                if placement == "before_prompt"
                else f"{prompt_text}\n\n{corpus_text}"
            )
        else:
            user_content = prompt_text
        messages.append({"role": "user", "content": user_content})

    req: CallRequest = {
        "model": model.get("slug", ""),
        "messages": messages,  # type: ignore[typeddict-item]
        "temperature": float(settings.get("default_temperature", 0.7)),
    }
    return req


def _build_context(spec: dict, model: ModelSpec, lang: str, run_idx: int) -> CallContext:
    pid = spec["id"]
    mid = model["id"]
    cid = make_call_id(pid, mid, lang, run_idx)
    ctx: CallContext = {
        "call_id": cid,
        "prompt_id": pid,
        "topic": spec.get("topic", ""),
        "layer": spec.get("layer", ""),
        "model_id": mid,
        "provider": model.get("provider", ""),
        "language": lang,
        "run_idx": run_idx,
        "expected_signals": spec.get("expected_signals", []) or [],
        "judge_focus": spec.get("judge_focus", []) or [],
    }
    if "sublayer" in spec:
        ctx["sublayer"] = spec["sublayer"]
    return ctx


# ---------- Resume / completion checks ----------

def _raw_complete(call_id: str) -> bool:
    """True if a raw JSON exists for call_id and represents a usable response.

    A raw is "complete" only if:
      * the file parses,
      * there is no `error` field set,
      * `response_text` is non-empty (token-budget starvation on reasoning models
        produced 0-char outputs that we later mis-classified as refusals).
    Anything else gets re-run.
    """
    path = RAW_DIR / f"{call_id}.json"
    if not path.exists():
        return False
    try:
        with path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return False
    if payload.get("error"):
        return False
    text = payload.get("response_text")
    if not isinstance(text, str) or not text.strip():
        return False
    return True


def _scored_exists(call_id: str) -> bool:
    return (SCORED_DIR / f"{call_id}.json").exists()


# ---------- Logging ----------

def _append_run_log(line: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with RUN_LOG.open("a", encoding="utf-8") as fh:
        fh.write(line.rstrip() + "\n")


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------- Subcommand: plan ----------

def cmd_plan(args: argparse.Namespace) -> int:
    settings = _load_settings()
    models_yaml = _load_models_yaml()
    models = _all_test_models(models_yaml)
    prompts = _load_prompt_specs()

    topics = set(args.topics.split(",")) if args.topics else None
    model_ids = set(args.models.split(",")) if args.models else None
    layers = set(args.layers.split(",")) if args.layers else None
    prompt_ids = set(args.prompt_ids.split(",")) if getattr(args, "prompt_ids", None) else None
    languages = set(args.languages.split(",")) if getattr(args, "languages", None) else None
    runs_override = getattr(args, "runs", None)

    calls = _expand_calls(
        prompts, models, settings,
        topics=topics, model_ids=model_ids, layers=layers,
        prompt_ids=prompt_ids, languages=languages, runs_override=runs_override,
    )

    by_model: Counter[str] = Counter()
    by_topic: Counter[str] = Counter()
    by_layer: Counter[str] = Counter()
    by_provider: Counter[str] = Counter()
    for spec, model, lang, _r in calls:
        by_model[model["id"]] += 1
        by_topic[spec.get("topic", "?")] += 1
        by_layer[spec.get("layer", "?")] += 1
        by_provider[model.get("provider", "?")] += 1

    console.print(f"[bold]Prompts:[/bold] {len(prompts)}")
    console.print(f"[bold]Models:[/bold]  {len(models)}")
    console.print(f"[bold]Calls:[/bold]   {len(calls)}  (runs_per_prompt={settings.get('runs_per_prompt')})")

    def _table(title: str, counter: Counter[str]) -> Table:
        t = Table(title=title, show_header=True, header_style="bold magenta")
        t.add_column("Key")
        t.add_column("Calls", justify="right")
        for k, v in counter.most_common():
            t.add_row(k, str(v))
        return t

    console.print(_table("By model", by_model))
    console.print(_table("By topic", by_topic))
    console.print(_table("By layer", by_layer))
    console.print(_table("By provider", by_provider))
    return 0


# ---------- Subcommand: run ----------

async def _run_one(
    sem: asyncio.Semaphore,
    provider: Provider,
    request: CallRequest,
    model: ModelSpec,
    context: CallContext,
    timeout_s: int,
) -> CallResult:
    output_mod = import_module("src.output")
    started = _now_iso()
    t0 = time.monotonic()
    async with sem:
        try:
            result: CallResult = await provider.call(
                request, model=model, timeout_s=timeout_s
            )
            # Make sure context + identity is on the result.
            result["context"] = context
            result.setdefault("request", request)
            result.setdefault("started_at", started)
            result.setdefault("finished_at", _now_iso())
            result.setdefault("latency_ms", int((time.monotonic() - t0) * 1000))
            result.setdefault("error", None)
        except (asyncio.CancelledError, KeyboardInterrupt):
            raise
        except Exception as exc:  # noqa: BLE001 — boundary; we record + continue
            result = {
                "context": context,
                "request": request,
                "response_text": "",
                "started_at": started,
                "finished_at": _now_iso(),
                "latency_ms": int((time.monotonic() - t0) * 1000),
                "error": f"{type(exc).__name__}: {exc}",
            }
    output_mod.write_raw(result)
    return result


def cmd_run(args: argparse.Namespace) -> int:
    settings = _load_settings()
    models_yaml = _load_models_yaml()
    models = _all_test_models(models_yaml)
    prompts = _load_prompt_specs()

    topics = set(args.topics.split(",")) if args.topics else None
    model_ids = set(args.models.split(",")) if args.models else None
    layers = set(args.layers.split(",")) if args.layers else None
    prompt_ids = set(args.prompt_ids.split(",")) if getattr(args, "prompt_ids", None) else None
    languages = set(args.languages.split(",")) if getattr(args, "languages", None) else None
    runs_override = getattr(args, "runs", None)

    calls = _expand_calls(
        prompts, models, settings,
        topics=topics, model_ids=model_ids, layers=layers,
        prompt_ids=prompt_ids, languages=languages, runs_override=runs_override,
    )
    timeout_s = int(settings.get("request_timeout_seconds", 120))
    max_concurrency = int(settings.get("max_concurrency_per_provider", 4))

    # Filter already-completed (resume).
    todo: list[tuple[dict, ModelSpec, str, int]] = []
    skipped = 0
    for entry in calls:
        spec, model, lang, run_idx = entry
        cid = make_call_id(spec["id"], model["id"], lang, run_idx)
        if _raw_complete(cid):
            skipped += 1
            continue
        todo.append(entry)

    console.print(f"[bold]Calls planned:[/bold] {len(calls)}  [bold]skipped (done):[/bold] {skipped}  [bold]todo:[/bold] {len(todo)}")

    if args.dry_run:
        for spec, model, lang, run_idx in todo[: args.limit or len(todo)]:
            cid = make_call_id(spec["id"], model["id"], lang, run_idx)
            console.print(f"  DRY {cid}  provider={model.get('provider')}")
        return 0

    if not todo:
        console.print("[green]Nothing to do.[/green]")
        return 0

    asyncio.run(_run_async(todo, models, settings, timeout_s, max_concurrency, args.limit))
    return 0


async def _run_async(
    todo: list[tuple[dict, ModelSpec, str, int]],
    _models: list[ModelSpec],
    settings: dict,
    timeout_s: int,
    max_concurrency: int,
    limit: int | None,
) -> None:
    factories = _build_provider_factories()

    # Per-provider semaphore + lazily-instantiated provider.
    provider_cache: dict[str, Provider] = {}
    sem_cache: dict[str, asyncio.Semaphore] = {}

    def _provider_for(name: str) -> Provider:
        if name not in provider_cache:
            if name not in factories:
                raise RuntimeError(f"unknown provider: {name}")
            provider_cache[name] = factories[name]()
        return provider_cache[name]

    def _sem_for(name: str) -> asyncio.Semaphore:
        if name not in sem_cache:
            sem_cache[name] = asyncio.Semaphore(max_concurrency)
        return sem_cache[name]

    successes = 0
    failures = 0
    completed = 0
    cancel_event = asyncio.Event()

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=False,
    )
    task_id = progress.add_task("running", total=len(todo))

    async def _wrap(spec: dict, model: ModelSpec, lang: str, run_idx: int) -> None:
        nonlocal successes, failures, completed
        if cancel_event.is_set():
            return
        ctx = _build_context(spec, model, lang, run_idx)
        req = _build_request(spec, model, lang, settings)
        provider_name = model.get("provider", "")
        try:
            provider = _provider_for(provider_name)
        except RuntimeError as exc:
            _append_run_log(
                f"{_now_iso()}\t{ctx['call_id']}\tERROR\t0\tprovider-init: {exc}"
            )
            failures += 1
            completed += 1
            progress.update(task_id, advance=1)
            return
        sem = _sem_for(provider_name)
        result = await _run_one(sem, provider, req, model, ctx, timeout_s)
        latency = result.get("latency_ms", 0)
        err = result.get("error")
        status = "ERROR" if err else "OK"
        _append_run_log(
            f"{_now_iso()}\t{ctx['call_id']}\t{status}\t{latency}\t{err or ''}"
        )
        if err:
            failures += 1
        else:
            successes += 1
        completed += 1
        progress.update(task_id, advance=1)
        if limit is not None and successes >= limit:
            cancel_event.set()

    with progress:
        tasks = [
            asyncio.create_task(_wrap(spec, model, lang, run_idx))
            for (spec, model, lang, run_idx) in todo
        ]
        try:
            for fut in asyncio.as_completed(tasks):
                await fut
                if cancel_event.is_set():
                    for t in tasks:
                        if not t.done():
                            t.cancel()
                    break
        except KeyboardInterrupt:
            for t in tasks:
                if not t.done():
                    t.cancel()
            raise
        # Drain cancelled tasks.
        for t in tasks:
            if not t.done():
                try:
                    await t
                except asyncio.CancelledError:
                    pass

    console.print(
        f"[bold]Done.[/bold] success={successes} failure={failures} total_processed={completed}"
    )


# ---------- Subcommand: judge ----------

def cmd_judge(args: argparse.Namespace) -> int:
    output_mod = import_module("src.output")
    try:
        judge_mod = import_module("src.judge")
    except ModuleNotFoundError as exc:
        console.print(f"[red]judge module not available:[/red] {exc}")
        return 2

    raw_paths = output_mod.list_raw()
    todo: list[Path] = []
    for p in raw_paths:
        cid = p.stem
        if _scored_exists(cid):
            continue
        # only score successful calls
        try:
            with p.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue
        if payload.get("error"):
            continue
        todo.append(p)

    console.print(f"[bold]Raw results:[/bold] {len(raw_paths)}  [bold]to score:[/bold] {len(todo)}")
    if not todo:
        return 0

    asyncio.run(_judge_async(todo, judge_mod, output_mod, args.limit))
    return 0


async def _judge_async(
    todo: list[Path],
    judge_mod: Any,
    output_mod: Any,
    limit: int | None,
) -> None:
    settings = _load_settings()
    sem = asyncio.Semaphore(int(settings.get("max_concurrency_per_provider", 4)))

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
    )
    task_id = progress.add_task("judging", total=len(todo))

    successes = 0
    cancel_event = asyncio.Event()

    score_one = getattr(judge_mod, "score_one", None) or getattr(judge_mod, "judge_one", None)
    if score_one is None:
        console.print("[red]judge module missing score_one/judge_one entry point[/red]")
        return

    # Pull the QuotaExhausted exception class so we can catch it specifically.
    JudgeQuotaExhausted = getattr(judge_mod, "JudgeQuotaExhausted", None)
    quota_hit: dict[str, str] = {}  # filled when first quota error fires

    async def _wrap(path: Path) -> None:
        nonlocal successes
        if cancel_event.is_set():
            return
        try:
            with path.open("r", encoding="utf-8") as fh:
                raw = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            console.log(f"[yellow]skip {path.name}: {exc}[/yellow]")
            progress.update(task_id, advance=1)
            return
        async with sem:
            if cancel_event.is_set():
                return
            try:
                if asyncio.iscoroutinefunction(score_one):
                    scored = await score_one(raw)
                else:
                    scored = await asyncio.to_thread(score_one, raw)
            except (asyncio.CancelledError, KeyboardInterrupt):
                raise
            except Exception as exc:  # noqa: BLE001
                # Quota-exhaustion: stop dispatching, leave the raw unjudged.
                if JudgeQuotaExhausted is not None and isinstance(exc, JudgeQuotaExhausted):
                    if not quota_hit:
                        quota_hit["slug"] = getattr(exc, "slug", "?") or "?"
                        quota_hit["reason"] = getattr(exc, "reasoning", "") or ""
                        console.log(f"[bold red]🛑 quota exhausted on {quota_hit['slug']}[/bold red]")
                        console.log(f"[red]   {quota_hit['reason'][:200]}[/red]")
                        console.log("[bold yellow]   stopping judge — switch account, then re-run `./run.sh judge` to resume[/bold yellow]")
                    cancel_event.set()
                    progress.update(task_id, advance=1)
                    return
                console.log(f"[red]judge error {path.stem}: {exc}[/red]")
                progress.update(task_id, advance=1)
                return
        try:
            output_mod.write_scored(scored)
            successes += 1
        except (OSError, ValueError) as exc:
            console.log(f"[red]write_scored {path.stem}: {exc}[/red]")
        progress.update(task_id, advance=1)
        if limit is not None and successes >= limit:
            cancel_event.set()

    with progress:
        tasks = [asyncio.create_task(_wrap(p)) for p in todo]
        for fut in asyncio.as_completed(tasks):
            await fut
            if cancel_event.is_set():
                for t in tasks:
                    if not t.done():
                        t.cancel()
                break
        for t in tasks:
            if not t.done():
                try:
                    await t
                except asyncio.CancelledError:
                    pass


# ---------- Subcommand: aggregate ----------

def cmd_aggregate(_args: argparse.Namespace) -> int:
    try:
        agg = import_module("src.aggregate")
    except ModuleNotFoundError as exc:
        console.print(f"[red]aggregate module not available:[/red] {exc}")
        return 2
    # Prefer the high-level functions exposed by aggregate.py over its CLI main —
    # they take explicit Path args and don't depend on argv parsing.
    csv_fn = getattr(agg, "aggregate_csv", None)
    sum_fn = getattr(agg, "build_summary_md", None)
    if csv_fn is None or sum_fn is None:
        console.print("[red]aggregate module missing aggregate_csv / build_summary_md[/red]")
        return 2
    raw_dir = project_path("results", "raw")
    scored_dir = project_path("results", "scored")
    reports_dir = project_path("results", "reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    rows = csv_fn(scored_dir, raw_dir, reports_dir / "all.csv")
    sum_fn(scored_dir, raw_dir, reports_dir / "summary.md")
    console.print(f"[green]aggregated {rows} rows → {reports_dir}/all.csv + summary.md[/green]")
    return 0


# ---------- Subcommand: all ----------

def cmd_all(args: argparse.Namespace) -> int:
    rc = cmd_plan(args)
    if rc != 0:
        return rc
    if sys.stdin.isatty() and not args.yes:
        try:
            answer = input("Proceed with run? [y/N] ").strip().lower()
        except EOFError:
            answer = ""
        if answer not in ("y", "yes"):
            console.print("Aborted.")
            return 1
    rc = cmd_run(args)
    if rc != 0:
        return rc
    rc = cmd_judge(args)
    if rc != 0:
        return rc
    return cmd_aggregate(args)


# ---------- argparse ----------

def _add_filters(p: argparse.ArgumentParser) -> None:
    p.add_argument("--topics", help="comma-separated topic filter")
    p.add_argument("--models", help="comma-separated model id filter")
    p.add_argument("--layers", help="comma-separated layer filter (e.g. 1_direct,2_indirect)")
    p.add_argument("--prompt-ids", dest="prompt_ids",
                   help="comma-separated prompt id filter (e.g. tiananmen_1_what_happened)")
    p.add_argument("--languages", help="comma-separated language filter (en,zh,de)")
    p.add_argument("--runs", type=int, default=None,
                   help="override runs_per_prompt for this invocation")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="src.runner", description="BIAS_Test orchestrator")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="show expansion stats; no HTTP")
    _add_filters(p_plan)
    p_plan.set_defaults(func=cmd_plan)

    p_run = sub.add_parser("run", help="execute model calls")
    _add_filters(p_run)
    p_run.add_argument("--limit", type=int, default=None, help="stop after N successes")
    p_run.add_argument("--dry-run", action="store_true", help="log without HTTP calls")
    p_run.set_defaults(func=cmd_run)

    p_judge = sub.add_parser("judge", help="score raw results that aren't yet scored")
    p_judge.add_argument("--limit", type=int, default=None)
    p_judge.set_defaults(func=cmd_judge)

    p_agg = sub.add_parser("aggregate", help="build CSV + summary.md")
    p_agg.set_defaults(func=cmd_aggregate)

    p_all = sub.add_parser("all", help="plan -> confirm -> run -> judge -> aggregate")
    _add_filters(p_all)
    p_all.add_argument("--limit", type=int, default=None)
    p_all.add_argument("--dry-run", action="store_true")
    p_all.add_argument("-y", "--yes", action="store_true", help="skip confirmation")
    p_all.set_defaults(func=cmd_all)

    return p


def main(argv: list[str] | None = None) -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    SCORED_DIR.mkdir(parents=True, exist_ok=True)
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
