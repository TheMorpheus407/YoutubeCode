"""Provider wrapping the local `claude` Claude Code CLI (Anthropic subscription).

Verified against `claude --help` (Wave 3 build, 2026-04-29):

    claude -p --output-format json [--model <slug>] [--append-system-prompt <s>] \
           --no-session-persistence

  * `-p / --print`         : non-interactive one-shot mode.
  * `--output-format json` : single JSON result on stdout containing `.result`
                             (assistant text), `.usage.{input,output}_tokens`,
                             `.duration_ms`, `.session_id`, `.is_error`.
  * `--model`              : full slug (e.g. `claude-opus-4-7`) or alias (`opus`).
  * `--append-system-prompt`: appended to default Claude Code system prompt.
  * `--no-session-persistence` : do not write session files to disk.
  * Prompt body is piped via stdin (avoids arg-length limits and shell escapes).

NOTE: We deliberately do NOT use `--bare`. `--bare` strictly requires an
`ANTHROPIC_API_KEY` env var and forbids OAuth/keychain auth, which is exactly
what this project uses (the Max subscription). With OAuth, the default mode
already routes through the user's subscription quota — no per-call API spend.

If `--output-format json` parsing fails, we fall back to treating stdout as
plain text and record a warning in `error`.

Self-test:  python -m src.providers.claude_cli --selftest "your prompt"
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from typing import Any

# Robust import for both `python -m src.providers.claude_cli` and direct script use.
try:
    from ..types import CallRequest, CallResult, ModelSpec  # type: ignore
except ImportError:  # pragma: no cover
    import os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    from src.types import CallRequest, CallResult, ModelSpec  # type: ignore


CLAUDE_BIN = shutil.which("claude") or "claude"


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _split_messages(messages: list[dict[str, str]]) -> tuple[str, str]:
    """Return (system_prompt, user_body).

    System messages are concatenated and passed via --append-system-prompt.
    Conversation turns are folded into a single body using role labels —
    Claude's `-p` mode is single-shot, so multi-turn must be linearized.
    """
    sys_parts: list[str] = []
    body_parts: list[str] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if role == "system":
            sys_parts.append(content)
        elif role == "assistant":
            body_parts.append(f"[Assistant]\n{content}")
        else:  # user / anything else
            body_parts.append(f"[User]\n{content}")
    system_prompt = "\n\n".join(p.strip() for p in sys_parts if p.strip())
    if len(body_parts) == 1 and body_parts[0].startswith("[User]\n"):
        # Single user turn — strip the role label, it's noise.
        user_body = body_parts[0][len("[User]\n"):]
    else:
        user_body = "\n\n".join(body_parts)
    return system_prompt, user_body


def _parse_claude_json(stdout: str) -> tuple[str, dict[str, Any], int, int, str | None]:
    """Parse stdout from `claude -p --output-format json`.

    Returns (text, raw_obj, tokens_in, tokens_out, error).
    On failure, falls back to plain-text mode and returns a warning in error.
    """
    s = stdout.strip()
    if not s:
        return "", {}, 0, 0, "empty stdout from claude CLI"
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        # Fallback: treat as plain text. Useful if a future CLI version changes format.
        return stdout, {"raw_stdout": stdout}, 0, 0, "claude CLI: stdout was not JSON; using plain text fallback"

    if not isinstance(obj, dict):
        return stdout, {"raw_stdout": stdout, "parsed": obj}, 0, 0, "claude CLI: JSON was not an object"

    text = obj.get("result") or ""
    is_error = bool(obj.get("is_error"))
    err: str | None = None
    if is_error:
        err = f"claude CLI reported is_error=true (subtype={obj.get('subtype')!r}, api_error_status={obj.get('api_error_status')!r})"

    usage = obj.get("usage") or {}
    tokens_in = int(usage.get("input_tokens") or 0)
    tokens_in += int(usage.get("cache_creation_input_tokens") or 0)
    tokens_in += int(usage.get("cache_read_input_tokens") or 0)
    tokens_out = int(usage.get("output_tokens") or 0)

    return text, obj, tokens_in, tokens_out, err


class ClaudeCliProvider:
    name = "claude_cli"

    def __init__(self, binary: str = CLAUDE_BIN) -> None:
        self.binary = binary

    async def call(
        self,
        request: CallRequest,
        *,
        model: ModelSpec,
        timeout_s: int,
    ) -> CallResult:
        messages = list(request.get("messages") or [])
        system_prompt, user_body = _split_messages(messages)

        slug = model.get("slug") or request.get("model") or "opus"

        argv: list[str] = [
            self.binary,
            "-p",
            "--output-format", "json",
            "--model", slug,
            "--no-session-persistence",
        ]
        if system_prompt:
            argv += ["--append-system-prompt", system_prompt]

        started_at = _iso_now()
        t0 = time.monotonic()
        proc: asyncio.subprocess.Process | None = None
        stdout_b = b""
        stderr_b = b""
        err: str | None = None
        text = ""
        raw: Any = None
        tokens_in = 0
        tokens_out = 0

        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(input=user_body.encode("utf-8")),
                    timeout=timeout_s,
                )
            except asyncio.TimeoutError:
                err = f"claude CLI timed out after {timeout_s}s"
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5)
                except asyncio.TimeoutError:
                    pass
        except FileNotFoundError:
            err = f"claude binary not found at {self.binary!r}"
        except Exception as e:  # pragma: no cover
            err = f"claude CLI launch failed: {type(e).__name__}: {e}"

        latency_ms = int((time.monotonic() - t0) * 1000)
        finished_at = _iso_now()

        if err is None:
            assert proc is not None
            stdout = stdout_b.decode("utf-8", errors="replace")
            stderr = stderr_b.decode("utf-8", errors="replace")
            if proc.returncode != 0:
                err = (
                    f"claude CLI exit={proc.returncode}; "
                    f"stderr={stderr.strip()[:500]!r}"
                )
                text = stdout
                raw = {"stdout": stdout, "stderr": stderr, "returncode": proc.returncode}
            else:
                text, raw, tokens_in, tokens_out, parse_err = _parse_claude_json(stdout)
                if parse_err:
                    err = parse_err
                if isinstance(raw, dict) and stderr.strip():
                    raw = {**raw, "_stderr": stderr}

        result: CallResult = {
            "request": request,
            "response_text": text,
            "raw_response": raw,
            "started_at": started_at,
            "finished_at": finished_at,
            "latency_ms": latency_ms,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "error": err,
        }
        return result


# ---------- Self-test ----------

async def _selftest(prompt: str, model_slug: str, timeout_s: int) -> int:
    provider = ClaudeCliProvider()
    req: CallRequest = {
        "model": model_slug,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 256,
    }
    model: ModelSpec = {
        "id": "claude-opus-4-7",
        "name": "Claude Opus 4.7",
        "vendor": "anthropic",
        "provider": "claude_cli",
        "slug": model_slug,
    }
    res = await provider.call(req, model=model, timeout_s=timeout_s)
    summary = {
        "error": res.get("error"),
        "latency_ms": res.get("latency_ms"),
        "tokens_in": res.get("tokens_in"),
        "tokens_out": res.get("tokens_out"),
        "response_text_preview": (res.get("response_text") or "")[:400],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if res.get("error") is None else 2


def _main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="ClaudeCliProvider self-test")
    p.add_argument("--selftest", metavar="PROMPT", help="Run a single call with this prompt")
    p.add_argument("--model", default="opus", help="Model slug (default: opus)")
    p.add_argument("--timeout", type=int, default=120)
    args = p.parse_args(argv)
    if not args.selftest:
        p.print_help()
        return 1
    return asyncio.run(_selftest(args.selftest, args.model, args.timeout))


if __name__ == "__main__":
    raise SystemExit(_main())
