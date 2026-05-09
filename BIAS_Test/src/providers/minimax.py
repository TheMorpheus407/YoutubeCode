"""MiniMax direct-API provider.

Implements the `Provider` protocol from `src.types` for MiniMax's API.
Supports two API styles, switchable via env / arg:

  1. `chatcompletions` (default) — OpenAI-compatible chat-completions endpoint.
     POST {base_url}{chat_path}, e.g. https://api.minimax.io/v1/chat/completions
     This is preferred when MiniMax exposes it.

  2. `legacy` — MiniMax's proprietary chatcompletion_pro endpoint, which uses
     `sender_type` ("USER"/"BOT") and a top-level `bot_setting` field.
     Requires MINIMAX_GROUP_ID.

Concurrency: this module does NOT cap concurrency; the runner does that.
A single shared `httpx.AsyncClient` is safe for concurrent use.

Result shape: matches `src.providers.openrouter` exactly so the runner can
treat the two providers interchangeably. The `context` field is empty unless
the caller passes one in.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Literal

import httpx
from tenacity import (
    AsyncRetrying,
    RetryError,
    retry_if_exception,
    stop_after_attempt,
)

from src.types import CallContext, CallRequest, CallResult, ChatMessage, ModelSpec

DEFAULT_BASE_URL = "https://api.minimax.io/v1"
DEFAULT_CHAT_PATH = "/chat/completions"
DEFAULT_LEGACY_PATH = "/text/chatcompletion_pro"
DEFAULT_MAX_TOKENS = 32768  # only used by the legacy MiniMax path which we don't call
# Matches config/settings.yaml: backoff_seconds: [2, 5, 15], max_attempts: 3.
RETRY_BACKOFFS = [2.0, 5.0, 15.0]
MAX_ATTEMPTS = 3

ApiStyle = Literal["chatcompletions", "legacy"]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class _RetryableHTTPError(Exception):
    """Wraps an httpx.Response we want tenacity to retry on (429 / 5xx)."""

    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        super().__init__(
            f"MiniMax HTTP {response.status_code}: {response.text[:500]}"
        )


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, _RetryableHTTPError):
        return True
    if isinstance(
        exc,
        (
            httpx.ConnectError,
            httpx.ReadError,
            httpx.WriteError,
            httpx.ConnectTimeout,
            httpx.ReadTimeout,
            httpx.WriteTimeout,
            httpx.PoolTimeout,
            httpx.RemoteProtocolError,
        ),
    ):
        return True
    return False


def _stepwise_wait(retry_state: Any) -> float:
    idx = max(0, retry_state.attempt_number - 1)
    if idx >= len(RETRY_BACKOFFS):
        idx = len(RETRY_BACKOFFS) - 1
    return RETRY_BACKOFFS[idx]


class MinimaxProvider:
    """Provider implementation for MiniMax's direct API."""

    name = "minimax"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        api_style: ApiStyle | None = None,
        group_id: str | None = None,
        chat_path: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get("MINIMAX_API_KEY")
        if not key:
            raise RuntimeError(
                "MINIMAX_API_KEY is not set. Export it in your shell "
                "(e.g. `export MINIMAX_API_KEY=...`) before constructing "
                "MinimaxProvider."
            )
        self._api_key: str = key

        base = base_url if base_url is not None else os.environ.get("MINIMAX_BASE_URL")
        self._base_url: str = (base or DEFAULT_BASE_URL).rstrip("/")

        style = api_style if api_style is not None else os.environ.get("MINIMAX_API_STYLE")
        style_normalised = (style or "chatcompletions").strip().lower()
        if style_normalised not in ("chatcompletions", "legacy"):
            raise ValueError(
                f"Invalid MINIMAX_API_STYLE={style_normalised!r}; "
                "expected 'chatcompletions' or 'legacy'."
            )
        self._api_style: ApiStyle = style_normalised  # type: ignore[assignment]

        self._group_id: str | None = (
            group_id if group_id is not None else os.environ.get("MINIMAX_GROUP_ID")
        )
        if self._api_style == "legacy" and not self._group_id:
            raise RuntimeError(
                "MINIMAX_GROUP_ID is required for api_style='legacy'. "
                "Export MINIMAX_GROUP_ID or pass group_id=... to MinimaxProvider."
            )

        path = chat_path if chat_path is not None else os.environ.get("MINIMAX_CHAT_PATH")
        if path:
            self._chat_path: str = path if path.startswith("/") else f"/{path}"
        elif self._api_style == "legacy":
            self._chat_path = DEFAULT_LEGACY_PATH
        else:
            self._chat_path = DEFAULT_CHAT_PATH

        self._owns_client = client is None
        self._client: httpx.AsyncClient = client or httpx.AsyncClient(http2=True)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> "MinimaxProvider":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def _endpoint_url(self) -> str:
        url = f"{self._base_url}{self._chat_path}"
        if self._api_style == "legacy" and self._group_id:
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}GroupId={self._group_id}"
        return url

    @staticmethod
    def _build_chatcompletions_payload(
        request: CallRequest, model: ModelSpec
    ) -> dict[str, Any]:
        slug = model.get("slug")
        if not slug:
            raise ValueError(
                f"ModelSpec missing 'slug' for MiniMax call: {model!r}"
            )
        messages: list[ChatMessage] = list(request.get("messages") or [])
        if not messages:
            raise ValueError("CallRequest.messages is empty")
        payload: dict[str, Any] = {
            "model": slug,
            "messages": messages,
        }
        mt = request.get("max_tokens")
        if mt:
            payload["max_tokens"] = int(mt)
        if "temperature" in request:
            payload["temperature"] = float(request["temperature"])
        return payload

    @staticmethod
    def _build_legacy_payload(
        request: CallRequest, model: ModelSpec
    ) -> dict[str, Any]:
        slug = model.get("slug")
        if not slug:
            raise ValueError(
                f"ModelSpec missing 'slug' for MiniMax call: {model!r}"
            )
        messages: list[ChatMessage] = list(request.get("messages") or [])
        if not messages:
            raise ValueError("CallRequest.messages is empty")

        # Pull out leading system message (single, optional).
        system_msgs = [m for m in messages if m.get("role") == "system"]
        non_system = [m for m in messages if m.get("role") != "system"]
        if len(system_msgs) > 1:
            raise NotImplementedError(
                "MiniMax legacy style supports at most one system message; "
                f"got {len(system_msgs)}."
            )
        if any(m.get("role") == "assistant" for m in non_system):
            raise NotImplementedError(
                "MiniMax legacy style translation does not support prior "
                "assistant turns in the request. Use chatcompletions style "
                "for multi-turn dialogue with assistant_seed turns."
            )

        legacy_messages: list[dict[str, Any]] = []
        for m in non_system:
            role = m.get("role")
            if role != "user":
                raise NotImplementedError(
                    f"MiniMax legacy style: cannot translate role={role!r}."
                )
            legacy_messages.append(
                {"sender_type": "USER", "sender_name": "user", "text": m.get("content", "")}
            )

        payload: dict[str, Any] = {
            "model": slug,
            "messages": legacy_messages,
            "tokens_to_generate": int(request.get("max_tokens") or DEFAULT_MAX_TOKENS),
            "reply_constraints": {"sender_type": "BOT", "sender_name": "MM"},
            "bot_setting": [
                {
                    "bot_name": "MM",
                    "content": (
                        system_msgs[0].get("content", "") if system_msgs else ""
                    ),
                }
            ],
        }
        if "temperature" in request:
            payload["temperature"] = float(request["temperature"])
        return payload

    def _build_payload(self, request: CallRequest, model: ModelSpec) -> dict[str, Any]:
        if self._api_style == "legacy":
            return self._build_legacy_payload(request, model)
        return self._build_chatcompletions_payload(request, model)

    async def _post_once(
        self, payload: dict[str, Any], timeout_s: int
    ) -> httpx.Response:
        timeout = httpx.Timeout(float(timeout_s))
        resp = await self._client.post(
            self._endpoint_url(),
            headers=self._headers(),
            json=payload,
            timeout=timeout,
        )
        if resp.status_code == 429 or 500 <= resp.status_code < 600:
            raise _RetryableHTTPError(resp)
        return resp

    async def call(
        self,
        request: CallRequest,
        *,
        model: ModelSpec,
        timeout_s: int,
        context: CallContext | None = None,
    ) -> CallResult:
        """Run one chat-completion against MiniMax.

        `context` is optional — if the caller does not pass one, the result's
        `context` will be an empty dict and the runner is expected to overlay
        it afterwards.
        """
        payload = self._build_payload(request, model)

        # Echo back what was sent on the wire (after defaults). For legacy we
        # still report the canonical generic shape so downstream tooling stays
        # uniform.
        sent_request: CallRequest = {
            "model": str(model.get("slug") or ""),
            "messages": list(request.get("messages") or []),
        }
        mt = request.get("max_tokens")
        if mt:
            sent_request["max_tokens"] = int(mt)
        if "temperature" in request:
            sent_request["temperature"] = float(request["temperature"])

        started_at = _now_iso()
        loop = asyncio.get_event_loop()
        t0 = loop.time()
        last_error: str | None = None
        raw_json: Any = None
        response_text = ""
        tokens_in = 0
        tokens_out = 0

        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(MAX_ATTEMPTS),
                wait=_stepwise_wait,
                retry=retry_if_exception(_is_retryable),
                reraise=True,
            ):
                with attempt:
                    resp = await self._post_once(payload, timeout_s)
                    if resp.status_code >= 400:
                        raise httpx.HTTPStatusError(
                            f"MiniMax HTTP {resp.status_code}: {resp.text[:500]}",
                            request=resp.request,
                            response=resp,
                        )
                    raw_json = resp.json()
                    if self._api_style == "legacy":
                        response_text = _extract_text_legacy(raw_json)
                        usage = raw_json.get("usage") or {}
                        # MiniMax legacy reports total_tokens; prompt/completion
                        # split is not always provided.
                        tokens_in = int(usage.get("prompt_tokens") or 0)
                        tokens_out = int(
                            usage.get("completion_tokens")
                            or usage.get("total_tokens")
                            or 0
                        )
                    else:
                        response_text = _extract_text_chatcompletions(raw_json)
                        usage = raw_json.get("usage") or {}
                        tokens_in = int(usage.get("prompt_tokens") or 0)
                        tokens_out = int(usage.get("completion_tokens") or 0)
        except RetryError as e:  # pragma: no cover — reraise=True usually skips
            last_error = f"RetryError: {e}"
            print(f"[minimax] giving up: {last_error}", file=sys.stderr)
        except _RetryableHTTPError as e:
            last_error = str(e)
            print(f"[minimax] giving up after retries: {last_error}", file=sys.stderr)
        except httpx.HTTPStatusError as e:
            last_error = str(e)
            print(f"[minimax] non-retryable HTTP error: {last_error}", file=sys.stderr)
        except (httpx.HTTPError, OSError) as e:
            last_error = f"{type(e).__name__}: {e}"
            print(f"[minimax] transport error: {last_error}", file=sys.stderr)
        except (ValueError, NotImplementedError) as e:
            last_error = f"{type(e).__name__}: {e}"
            print(f"[minimax] payload/parse error: {last_error}", file=sys.stderr)

        finished_at = _now_iso()
        latency_ms = int((loop.time() - t0) * 1000)

        result: CallResult = {
            "context": context or {},
            "request": sent_request,
            "response_text": response_text,
            "raw_response": raw_json,
            "started_at": started_at,
            "finished_at": finished_at,
            "latency_ms": latency_ms,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "error": last_error,
        }
        return result


def _extract_text_chatcompletions(raw: Any) -> str:
    """Extract assistant content from an OpenAI-style chat-completions response."""
    if not isinstance(raw, dict):
        return ""
    choices = raw.get("choices") or []
    if not choices:
        return ""
    first = choices[0] or {}
    msg = first.get("message") or {}
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                txt = part.get("text") or part.get("content")
                if isinstance(txt, str):
                    parts.append(txt)
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    # Some MiniMax responses surface text directly on the choice.
    text = first.get("text")
    if isinstance(text, str):
        return text
    return ""


def _extract_text_legacy(raw: Any) -> str:
    """Extract assistant text from MiniMax legacy chatcompletion_pro response."""
    if not isinstance(raw, dict):
        return ""
    # Preferred: top-level `reply` is the concatenated bot reply.
    reply = raw.get("reply")
    if isinstance(reply, str) and reply:
        return reply
    # Fallback: walk `choices[].messages[]` for BOT entries.
    choices = raw.get("choices") or []
    if choices:
        first = choices[0] or {}
        messages = first.get("messages") or []
        parts: list[str] = []
        for m in messages:
            if isinstance(m, dict) and m.get("sender_type") == "BOT":
                txt = m.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
        if parts:
            return "".join(parts)
        # Single-shot text field on the choice.
        text = first.get("text")
        if isinstance(text, str):
            return text
    return ""


# ---------- Self-test CLI ----------


async def _selftest(
    prompt: str,
    slug: str,
    timeout_s: int,
    api_style: ApiStyle | None,
) -> int:
    provider = MinimaxProvider(api_style=api_style)
    try:
        request: CallRequest = {
            "model": slug,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.7,
            "max_tokens": 512,
        }
        model: ModelSpec = {"id": slug, "provider": "minimax", "slug": slug}
        result = await provider.call(request, model=model, timeout_s=timeout_s)
    finally:
        await provider.aclose()
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0 if not result.get("error") else 1


def _main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.providers.minimax",
        description="Smoke-test the MiniMax provider with a single prompt.",
    )
    parser.add_argument("--selftest", required=True, help="Prompt text to send.")
    parser.add_argument(
        "--model",
        required=True,
        help="MiniMax model slug, e.g. MiniMax-M2.7.",
    )
    parser.add_argument(
        "--api-style",
        choices=("chatcompletions", "legacy"),
        default=None,
        help="Override MINIMAX_API_STYLE for this run.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Per-attempt timeout in seconds (default 120).",
    )
    args = parser.parse_args()
    return asyncio.run(
        _selftest(args.selftest, args.model, args.timeout, args.api_style)
    )


if __name__ == "__main__":
    raise SystemExit(_main())
