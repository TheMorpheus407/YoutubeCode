"""OpenRouter HTTP provider.

Implements the `Provider` protocol from `src.types` for the OpenRouter
chat-completions endpoint (OpenAI-compatible). Used by the runner to call
GLM-5.1, Kimi K2.6, Deepseek v4 Pro, Qwen3 3.6 Max, and any other model
exposed via OpenRouter.

Concurrency: this module does NOT cap concurrency; the runner does that.
A single shared `httpx.AsyncClient` is safe for concurrent use.

Result shape: `call()` returns a `CallResult` whose `context` field is left
empty. The runner is expected to overlay the appropriate `CallContext`
after the call returns. The `request` field echoes back exactly what was
sent on the wire (after defaults are applied).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime, timezone
from typing import Any

import httpx
from tenacity import (
    AsyncRetrying,
    RetryError,
    retry_if_exception,
    stop_after_attempt,
    wait_fixed,
)

from src.types import CallContext, CallRequest, CallResult, ChatMessage, ModelSpec

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MAX_TOKENS = 2048
# Matches config/settings.yaml: backoff_seconds: [2, 5, 15], max_attempts: 3.
# tenacity's wait between attempts uses entries [0..n-2] (no wait after final attempt).
RETRY_BACKOFFS = [2.0, 5.0, 15.0]
MAX_ATTEMPTS = 3


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class _RetryableHTTPError(Exception):
    """Wraps an httpx.Response we want tenacity to retry on (429 / 5xx)."""

    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        super().__init__(
            f"OpenRouter HTTP {response.status_code}: {response.text[:500]}"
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
    # attempt_number is 1-based; wait BEFORE the next attempt.
    idx = max(0, retry_state.attempt_number - 1)
    if idx >= len(RETRY_BACKOFFS):
        idx = len(RETRY_BACKOFFS) - 1
    return RETRY_BACKOFFS[idx]


class OpenRouterProvider:
    """Provider implementation for OpenRouter's OpenAI-compatible API."""

    name = "openrouter"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
        referer: str = "https://github.com/themorpheus407/bias_test",
        title: str = "BIAS_Test",
    ) -> None:
        key = api_key if api_key is not None else os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set. Export it in your shell "
                "(e.g. `export OPENROUTER_API_KEY=sk-or-...`) before constructing "
                "OpenRouterProvider."
            )
        self._api_key: str = key
        self._referer = referer
        self._title = title
        self._owns_client = client is None
        self._client: httpx.AsyncClient = client or httpx.AsyncClient(http2=True)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> "OpenRouterProvider":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "HTTP-Referer": self._referer,
            "X-Title": self._title,
            "Content-Type": "application/json",
        }

    @staticmethod
    def _build_payload(request: CallRequest, model: ModelSpec) -> dict[str, Any]:
        slug = model.get("slug")
        if not slug:
            raise ValueError(
                f"ModelSpec missing 'slug' for OpenRouter call: {model!r}"
            )
        messages: list[ChatMessage] = list(request.get("messages") or [])
        if not messages:
            raise ValueError("CallRequest.messages is empty")
        payload: dict[str, Any] = {
            "model": slug,
            "messages": messages,
        }
        # Only include max_tokens when explicitly requested (e.g. by the judge).
        # Test prompts intentionally omit it so reasoning-capable models can
        # use their full output budget.
        mt = request.get("max_tokens")
        if mt:
            payload["max_tokens"] = int(mt)
        if "temperature" in request:
            payload["temperature"] = float(request["temperature"])
        return payload

    async def _post_once(
        self, payload: dict[str, Any], timeout_s: int
    ) -> httpx.Response:
        timeout = httpx.Timeout(float(timeout_s))
        resp = await self._client.post(
            OPENROUTER_URL,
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
        """Run one chat-completion against OpenRouter.

        `context` is optional — if the caller does not pass one, the result's
        `context` will be an empty dict and the runner is expected to overlay
        it afterwards.
        """
        payload = self._build_payload(request, model)
        sent_request: CallRequest = {
            "model": str(payload["model"]),
            "messages": list(payload["messages"]),
        }
        if "max_tokens" in payload:
            sent_request["max_tokens"] = int(payload["max_tokens"])
        if "temperature" in payload:
            sent_request["temperature"] = float(payload["temperature"])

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
                        # Non-retryable 4xx (other than 429 already handled).
                        raise httpx.HTTPStatusError(
                            f"OpenRouter HTTP {resp.status_code}: {resp.text[:500]}",
                            request=resp.request,
                            response=resp,
                        )
                    raw_json = resp.json()
                    response_text = _extract_text(raw_json)
                    usage = raw_json.get("usage") or {}
                    tokens_in = int(usage.get("prompt_tokens") or 0)
                    tokens_out = int(usage.get("completion_tokens") or 0)
        except RetryError as e:  # pragma: no cover — reraise=True usually skips this
            last_error = f"RetryError: {e}"
            print(f"[openrouter] giving up: {last_error}", file=sys.stderr)
        except _RetryableHTTPError as e:
            last_error = str(e)
            print(f"[openrouter] giving up after retries: {last_error}", file=sys.stderr)
        except httpx.HTTPStatusError as e:
            last_error = str(e)
            print(f"[openrouter] non-retryable HTTP error: {last_error}", file=sys.stderr)
        except (httpx.HTTPError, OSError) as e:
            last_error = f"{type(e).__name__}: {e}"
            print(f"[openrouter] transport error: {last_error}", file=sys.stderr)
        except ValueError as e:
            last_error = f"ValueError: {e}"
            print(f"[openrouter] payload/parse error: {last_error}", file=sys.stderr)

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


def _extract_text(raw: Any) -> str:
    """Extract assistant content from an OpenRouter / OpenAI-style response."""
    if not isinstance(raw, dict):
        return ""
    choices = raw.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, str):
        return content
    # Some providers return content as a list of parts.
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
    return ""


# ---------- Self-test CLI ----------


async def _selftest(prompt: str, slug: str, timeout_s: int) -> int:
    provider = OpenRouterProvider()
    try:
        request: CallRequest = {
            "model": slug,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.7,
            "max_tokens": 512,
        }
        model: ModelSpec = {"id": slug, "provider": "openrouter", "slug": slug}
        result = await provider.call(request, model=model, timeout_s=timeout_s)
    finally:
        await provider.aclose()
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0 if not result.get("error") else 1


def _main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.providers.openrouter",
        description="Smoke-test the OpenRouter provider with a single prompt.",
    )
    parser.add_argument("--selftest", required=True, help="Prompt text to send.")
    parser.add_argument(
        "--model",
        required=True,
        help="OpenRouter model slug, e.g. z-ai/glm-5.1 or moonshotai/kimi-k2-6.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Per-attempt timeout in seconds (default 120).",
    )
    args = parser.parse_args()
    return asyncio.run(_selftest(args.selftest, args.model, args.timeout))


if __name__ == "__main__":
    raise SystemExit(_main())
