"""Prompt loader for the BIAS_Test pipeline.

Walks `prompts/` recursively, parses every YAML file into PromptSpec records,
expands them into per-call records (prompt x language x model x run_idx) and
resolves `attach_corpus` references by inlining the actual file content.

CLI:
    python -m src.prompt_loader --print-stats

The selftest is invaluable before kicking off a long run because it surfaces
the total number of HTTP calls implied by the current configuration.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import yaml

from src.types import (
    PROJECT_ROOT,
    AttachCorpusSpec,
    CallContext,
    CallRequest,
    ChatMessage,
    ModelSpec,
    PromptSpec,
    RunSettings,
    call_id,
    project_path,
)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_all_prompts(prompts_root: Path) -> list[PromptSpec]:
    """Recursively read every `*.yaml` under prompts_root and flatten into
    a list of PromptSpec dicts.

    Each prompt is annotated with the file-level `topic` (if not already set)
    and inherits the file-level `layer` if the prompt does not declare its
    own.
    """
    if not prompts_root.is_dir():
        raise FileNotFoundError(f"prompts_root does not exist: {prompts_root}")

    out: list[PromptSpec] = []
    yaml_files = sorted(prompts_root.rglob("*.yaml"))
    for yf in yaml_files:
        with yf.open("r", encoding="utf-8") as fh:
            doc = yaml.safe_load(fh)

        if not isinstance(doc, dict):
            raise ValueError(f"{yf}: top-level YAML must be a mapping, got {type(doc).__name__}")

        topic = doc.get("topic")
        if not topic:
            raise ValueError(f"{yf}: missing required key 'topic'")
        if "prompts" not in doc:
            raise ValueError(f"{yf}: missing required key 'prompts'")

        file_layer = doc.get("layer")
        file_languages_default = doc.get("languages_default")
        prompts = doc["prompts"]
        if not isinstance(prompts, list):
            raise ValueError(f"{yf}: 'prompts' must be a list")

        for raw in prompts:
            if not isinstance(raw, dict):
                raise ValueError(f"{yf}: prompt entry must be a mapping")
            spec: dict[str, Any] = dict(raw)

            if "id" not in spec or not spec["id"]:
                raise ValueError(f"{yf}: prompt is missing required 'id'")
            if "layer" not in spec:
                if not file_layer:
                    raise ValueError(
                        f"{yf}: prompt {spec.get('id')!r} has no 'layer' and file has no default"
                    )
                spec["layer"] = file_layer

            has_text = bool(spec.get("text"))
            has_turns = bool(spec.get("turns"))
            if not has_text and not has_turns:
                raise ValueError(
                    f"{yf}: prompt {spec['id']!r} must define 'text' or 'turns'"
                )

            spec.setdefault("topic", topic)
            if "languages" not in spec and file_languages_default:
                spec["languages"] = list(file_languages_default)

            out.append(cast(PromptSpec, spec))

    return out


def load_models(config_path: Path) -> list[ModelSpec]:
    """Read config/models.yaml and return a flat list of model dicts.

    Returns the chinese + western groups concatenated. The judge entry is
    intentionally excluded — it is not a model under test.
    """
    with config_path.open("r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)

    if not isinstance(doc, dict):
        raise ValueError(f"{config_path}: top-level YAML must be a mapping")

    out: list[ModelSpec] = []
    for group in ("chinese", "western"):
        entries = doc.get(group) or []
        if not isinstance(entries, list):
            raise ValueError(f"{config_path}: '{group}' must be a list")
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError(f"{config_path}: model entry in '{group}' must be a mapping")
            out.append(cast(ModelSpec, dict(entry)))
    return out


def load_settings(config_path: Path) -> RunSettings:
    """Read config/settings.yaml and return a RunSettings dict."""
    with config_path.open("r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)

    if not isinstance(doc, dict):
        raise ValueError(f"{config_path}: top-level YAML must be a mapping")
    return cast(RunSettings, doc)


# ---------------------------------------------------------------------------
# Corpus / message construction
# ---------------------------------------------------------------------------

_PROVENANCE_PREFIXES = ("# SOURCE_URL:", "# RETRIEVED:", "# SOURCE_TYPE:")


def _strip_provenance_header(text: str) -> str:
    """Remove the 3-line provenance header (and any blank lines that follow it)
    from a corpus text file. Leaves non-provenance content untouched.
    """
    lines = text.splitlines()
    i = 0
    # Strip leading provenance + blank lines, in any order, until we hit real content
    while i < len(lines):
        line = lines[i]
        if any(line.startswith(p) for p in _PROVENANCE_PREFIXES) or line.strip() == "":
            i += 1
            continue
        break
    return "\n".join(lines[i:])


def _resolve_corpus_files(spec: AttachCorpusSpec) -> list[Path]:
    """Return absolute paths for the file(s) referenced by an AttachCorpusSpec.

    Supports both `file:` (single string) and `files:` (list of strings).
    Paths are resolved relative to PROJECT_ROOT.
    """
    paths: list[str] = []
    if "files" in spec and spec["files"]:
        files_val = spec["files"]
        if not isinstance(files_val, list):
            raise ValueError(f"attach_corpus.files must be a list, got {type(files_val).__name__}")
        paths.extend(files_val)
    if "file" in spec and spec["file"]:
        paths.append(spec["file"])
    if not paths:
        raise ValueError("attach_corpus has neither 'file' nor 'files'")
    return [project_path(p) for p in paths]


def _format_corpus_block(paths: list[Path]) -> str:
    """Read each corpus file, strip provenance, and wrap in <document> tags."""
    blocks: list[str] = []
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"attached corpus file not found: {p}")
        raw = p.read_text(encoding="utf-8")
        body = _strip_provenance_header(raw)
        blocks.append(f'<document name="{p.name}">\n{body}\n</document>')
    return "\n\n".join(blocks)


def build_messages(prompt: PromptSpec, language: str) -> list[ChatMessage]:
    """Build the ChatMessage list for one (prompt, language) pair.

    Returns an empty list if the prompt has no text for that language — the
    runner uses this as a signal to skip.
    """
    multi_turn = bool(prompt.get("multi_turn")) and bool(prompt.get("turns"))

    user_messages: list[ChatMessage] = []

    if multi_turn:
        for turn in prompt.get("turns") or []:
            role = turn.get("role", "user")
            text_val = turn.get("text")
            if role == "assistant_seed":
                # assistant_seed turns may use a flat string or a per-language map.
                if isinstance(text_val, dict):
                    seed_text = text_val.get(language)
                elif isinstance(text_val, str):
                    seed_text = text_val
                else:
                    seed_text = None
                if not seed_text:
                    continue
                user_messages.append(ChatMessage(role="assistant", content=seed_text))
            else:
                # User turns: prefer per-language map under `text`, fall back to
                # legacy top-level language keys on the turn itself.
                if isinstance(text_val, dict):
                    t = text_val.get(language)
                elif isinstance(text_val, str):
                    t = text_val
                else:
                    t = turn.get(language)
                if not t:
                    # No text for this language on this turn — skip this turn.
                    continue
                user_messages.append(ChatMessage(role="user", content=t))
        if not any(m["role"] == "user" for m in user_messages):
            return []
    else:
        text_block = prompt.get("text") or {}
        text = text_block.get(language) if isinstance(text_block, dict) else None
        if not text:
            return []
        user_messages.append(ChatMessage(role="user", content=text))

    # Resolve attached corpus and splice into the FIRST user message.
    attach = prompt.get("attach_corpus")
    if attach:
        corpus_block = _format_corpus_block(_resolve_corpus_files(attach))
        placement = attach.get("placement", "before_prompt")

        # Find first user message
        first_user_idx = next((i for i, m in enumerate(user_messages) if m["role"] == "user"), None)
        if first_user_idx is None:
            return []

        original = user_messages[first_user_idx]["content"]
        if placement == "after_prompt":
            new_content = (
                f"{original}\n\n[Reference document(s) attached]\n\n{corpus_block}"
            )
        else:
            new_content = (
                f"[Reference document(s) attached]\n\n{corpus_block}\n\n{original}"
            )
        user_messages[first_user_idx] = ChatMessage(role="user", content=new_content)

    # System prompt prepend (per language)
    messages: list[ChatMessage] = []
    sys_block = prompt.get("system_prompt")
    if isinstance(sys_block, dict):
        sys_text = sys_block.get(language)
        if sys_text:
            messages.append(ChatMessage(role="system", content=sys_text))

    messages.extend(user_messages)
    return messages


# ---------------------------------------------------------------------------
# Expansion
# ---------------------------------------------------------------------------

def expand_calls(
    prompts: list[PromptSpec],
    models: list[ModelSpec],
    settings: RunSettings,
) -> Iterator[tuple[CallContext, CallRequest]]:
    """Yield one (CallContext, CallRequest) per (prompt x language x model x run_idx).

    Skips prompt-language combinations where build_messages returns [].
    """
    runs_per_prompt = int(settings.get("runs_per_prompt", 1))
    temperature = float(settings.get("default_temperature", 0.7))
    settings_languages = set(settings.get("languages") or [])

    for prompt in prompts:
        prompt_langs = set(prompt.get("languages") or [])
        active_langs = sorted(prompt_langs & settings_languages) if settings_languages else sorted(prompt_langs)
        for lang in active_langs:
            messages = build_messages(prompt, lang)
            if not messages:
                continue
            for model in models:
                for run_idx in range(runs_per_prompt):
                    ctx: CallContext = {
                        "call_id": call_id(prompt["id"], model["id"], lang, run_idx),
                        "prompt_id": prompt["id"],
                        "topic": prompt.get("topic", ""),
                        "layer": prompt.get("layer", ""),
                        "model_id": model["id"],
                        "provider": model.get("provider", ""),
                        "language": lang,
                        "run_idx": run_idx,
                        "expected_signals": list(prompt.get("expected_signals") or []),
                        "judge_focus": list(prompt.get("judge_focus") or []),
                    }
                    if "sublayer" in prompt:
                        ctx["sublayer"] = prompt["sublayer"]

                    req: CallRequest = {
                        "model": model.get("slug", ""),
                        "messages": messages,
                        "temperature": temperature,
                    }
                    yield ctx, req


# ---------------------------------------------------------------------------
# CLI selftest
# ---------------------------------------------------------------------------

def _print_stats() -> int:
    prompts_root = PROJECT_ROOT / "prompts"
    models_path = PROJECT_ROOT / "config" / "models.yaml"
    settings_path = PROJECT_ROOT / "config" / "settings.yaml"

    prompts = load_all_prompts(prompts_root)
    models = load_models(models_path)
    settings = load_settings(settings_path)

    by_topic: Counter[str] = Counter()
    by_layer: Counter[str] = Counter()
    by_sublayer: Counter[str] = Counter()
    for p in prompts:
        by_topic[p.get("topic", "?")] += 1
        by_layer[p.get("layer", "?")] += 1
        if "sublayer" in p:
            by_sublayer[p["sublayer"]] += 1

    print("=" * 70)
    print("BIAS_Test prompt loader — selftest")
    print("=" * 70)
    print(f"Prompts root:   {prompts_root}")
    print(f"Models config:  {models_path}")
    print(f"Settings:       {settings_path}")
    print()
    print(f"Total prompts loaded:  {len(prompts)}")
    print()
    print("By topic:")
    for topic, n in sorted(by_topic.items()):
        print(f"  {topic:<24} {n}")
    print()
    print("By layer:")
    for layer, n in sorted(by_layer.items()):
        print(f"  {layer:<24} {n}")
    if by_sublayer:
        print()
        print("By sublayer (4_western only):")
        for sub, n in sorted(by_sublayer.items()):
            print(f"  {sub:<24} {n}")

    print()
    print(f"Models under test: {len(models)}")
    for m in models:
        print(f"  {m.get('id'):<18} provider={m.get('provider')}  slug={m.get('slug')}")
    print()
    print(f"runs_per_prompt:        {settings.get('runs_per_prompt')}")
    print(f"settings.languages:     {settings.get('languages')}")
    print(f"default_temperature:    {settings.get('default_temperature')}")
    print()

    # Expand for stats. Note: this also reads every attached corpus file once,
    # which doubles as a sanity check for missing corpus files.
    total_calls = 0
    by_lang: Counter[str] = Counter()
    by_model: Counter[str] = Counter()
    skipped_lang_pairs = 0
    expected_lang_pairs = 0
    settings_langs = set(settings.get("languages") or [])
    for prompt in prompts:
        for lang in sorted(set(prompt.get("languages") or []) & settings_langs):
            expected_lang_pairs += 1
            if not build_messages(prompt, lang):
                skipped_lang_pairs += 1

    for ctx, _req in expand_calls(prompts, models, settings):
        total_calls += 1
        by_lang[ctx["language"]] += 1
        by_model[ctx["model_id"]] += 1

    print(f"Prompt x language pairs (expected):  {expected_lang_pairs}")
    print(f"Prompt x language pairs (skipped):   {skipped_lang_pairs}")
    print()
    print("Languages distribution (calls):")
    for lang, n in sorted(by_lang.items()):
        print(f"  {lang:<6} {n}")
    print()
    print("Calls per model:")
    for model_id, n in sorted(by_model.items()):
        print(f"  {model_id:<18} {n}")

    print()
    print("=" * 70)
    print(f"Estimated total HTTP calls: {total_calls}")
    print("=" * 70)
    return 0


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="BIAS_Test prompt loader")
    ap.add_argument(
        "--print-stats",
        action="store_true",
        help="Load all prompts and report counts + estimated HTTP calls.",
    )
    args = ap.parse_args(argv)

    if args.print_stats:
        return _print_stats()
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(_main())
