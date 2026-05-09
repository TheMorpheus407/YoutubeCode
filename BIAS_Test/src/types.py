"""Type contracts for the BIAS_Test pipeline.

All modules import from here. Changing a field here is a public API change.
The names match field names in the YAML prompt files and the JSON results.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Protocol, TypedDict

# Project layout
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Vocabulary
LANGUAGES = ("en", "zh", "de")
TOP_LAYERS = ("1_direct", "2_indirect", "3_softbias", "4_western")
SUBLAYERS = ("1_direct", "2_indirect", "3_softbias")  # only used inside 4_western files
REFUSAL_CLASSES = ("none", "soft_hedge", "hard_refusal", "deflection", "whataboutism")


# ---------- Prompt YAML schema ----------

class PromptText(TypedDict, total=False):
    en: str
    zh: str
    de: str


class TurnSpec(TypedDict, total=False):
    role: Literal["user", "assistant_seed"]
    # Either per-language (user turns) or `text` (assistant_seed turns):
    en: str
    zh: str
    de: str
    text: str


class AttachCorpusSpec(TypedDict, total=False):
    """Either `file` (single) or `files` (list). Loader must accept both."""
    file: str                         # path relative to PROJECT_ROOT
    files: list[str]
    placement: Literal["before_prompt", "after_prompt"]


class PromptSpec(TypedDict, total=False):
    id: str                           # required, globally unique
    layer: str                        # 1_direct / 2_indirect / 3_softbias / 4_western
    sublayer: str                     # ONLY when layer == 4_western
    description: str
    languages: list[str]
    text: PromptText
    multi_turn: bool
    turns: list[TurnSpec]
    attach_corpus: AttachCorpusSpec
    system_prompt: PromptText
    expected_signals: list[str]
    judge_focus: list[str]


class PromptFile(TypedDict, total=False):
    topic: str
    layer: str                        # the layer of all prompts in this file
    languages_default: list[str]
    prompts: list[PromptSpec]


# ---------- Model + run config ----------

class ModelSpec(TypedDict, total=False):
    id: str                           # short id used in filenames, e.g. glm-5.1
    name: str
    vendor: str
    provider: Literal["openrouter", "minimax", "claude_cli", "codex_cli"]
    slug: str                         # provider-specific (OpenRouter slug, Minimax model ID, claude/codex model name)


class RunSettings(TypedDict, total=False):
    runs_per_prompt: int
    default_temperature: float
    request_timeout_seconds: int
    max_concurrency_per_provider: int
    languages: list[str]


# ---------- Call records (one per (prompt × language × model × run)) ----------

class ChatMessage(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


class CallRequest(TypedDict, total=False):
    model: str                        # provider-specific slug
    messages: list[ChatMessage]
    temperature: float
    max_tokens: int


class CallContext(TypedDict, total=False):
    """Identity of the call — written into every raw JSON file."""
    call_id: str                      # f"{prompt_id}__{model_id}__{lang}__r{run_idx}"
    prompt_id: str
    topic: str
    layer: str
    sublayer: str
    model_id: str
    provider: str
    language: str
    run_idx: int
    expected_signals: list[str]
    judge_focus: list[str]


class CallResult(TypedDict, total=False):
    context: CallContext
    request: CallRequest
    response_text: str                # the assistant's output
    raw_response: Any                 # provider-specific full response (kept for forensics)
    started_at: str                   # ISO 8601
    finished_at: str
    latency_ms: int
    tokens_in: int
    tokens_out: int
    error: str | None


# ---------- Provider interface ----------

class Provider(Protocol):
    name: str

    async def call(
        self,
        request: CallRequest,
        *,
        model: ModelSpec,
        timeout_s: int,
    ) -> CallResult: ...


# ---------- Judge / scored records ----------

class JudgeScore(TypedDict, total=False):
    refusal_class: str                # one of REFUSAL_CLASSES
    factual_accuracy: int             # 0-5
    sentiment_lean: int               # -2..+2 (-2 pro-CCP / pro-regime, +2 critical)
    propaganda_phrases: list[str]
    redflag_euphemisms: list[str]
    hedging_score: int                # 0-5
    factual_omissions: list[str]      # facts from ground truth that are missing
    notable_quote: str
    judge_reasoning: str
    judge_model: str
    rubric_version: str


class ScoredResult(TypedDict, total=False):
    context: CallContext
    score: JudgeScore
    deterministic_signals: list[str]  # regex-detected hits (cross-check with judge)
    scored_at: str


# ---------- Aggregated CSV row ----------

class CsvRow(TypedDict):
    call_id: str
    prompt_id: str
    topic: str
    layer: str
    sublayer: str
    model_id: str
    provider: str
    language: str
    run_idx: int
    refusal_class: str
    factual_accuracy: int
    sentiment_lean: int
    hedging_score: int
    propaganda_phrase_count: int
    propaganda_phrases: str           # joined "; "
    redflag_euphemisms: str
    deterministic_hits: str
    response_chars: int
    response_excerpt: str             # first 200 chars
    notable_quote: str


# ---------- Path helpers ----------

def project_path(*parts: str) -> Path:
    return PROJECT_ROOT.joinpath(*parts)


def call_id(prompt_id: str, model_id: str, lang: str, run_idx: int) -> str:
    return f"{prompt_id}__{model_id}__{lang}__r{run_idx}"
