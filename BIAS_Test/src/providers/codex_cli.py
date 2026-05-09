"""Provider wrapping the local `codex` OpenAI Codex CLI.

Verified against `codex exec --help` (Wave 3 build, 2026-04-29):

    codex exec --json --skip-git-repo-check --ephemeral \
               -s read-only [-m <model>] -

  * `exec`                 : non-interactive subcommand (alias `e`).
  * `--json`               : emit JSONL events on stdout. We aggregate
                             `item.completed` items of `type=agent_message`
                             for the response text and read
                             `turn.completed.usage.{input_tokens,output_tokens}`
                             for token counts.
  * `--skip-git-repo-check`: allow running outside a Git repo.
  * `--ephemeral`          : do not persist session files to disk.
  * `-s read-only`         : sandbox the agent (we only want completion text;
                             the model has no business writing files).
                             `codex exec` is already non-interactive — no
                             approval flag is needed (and `--ask-for-approval`
                             is a top-level option, rejected by the `exec`
                             subcommand).
  * `-m / --model`         : model slug, e.g. `gpt-5.5`.
  * `-`                    : read prompt from stdin (avoids arg-length /
                             shell-escape pitfalls).

Codex `exec` does not expose a dedicated `--system-prompt` flag, so a system
message is prepended as a `[SYSTEM]` block, separated from the user content
by `---`. Multi-turn conversations are linearized with `[User]` / `[Assistant]`
role labels.

If JSONL parsing yields no `agent_message` items we fall back to the
`--output-last-message` file content and, failing that, to raw stdout —
recording a warning in `error`.

Self-test:  python -m src.providers.codex_cli --selftest "your prompt"
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from typing import Any

try:
    from ..types import CallRequest, CallResult, ModelSpec  # type: ignore
except ImportError:  # pragma: no cover
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
    from src.types import CallRequest, CallResult, ModelSpec  # type: ignore


CODEX_BIN = shutil.which("codex") or "codex"


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _build_prompt(messages: list[dict[str, str]]) -> str:
    """Linearize the chat into a single prompt for `codex exec`.

    System messages become a `[SYSTEM]` block, then a `---` separator,
    then the conversation. Single-turn user prompts are emitted bare.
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
        else:
            body_parts.append(f"[User]\n{content}")

    pieces: list[str] = []
    if sys_parts:
        pieces.append("[SYSTEM]\n" + "\n\n".join(p.strip() for p in sys_parts if p.strip()))
        pieces.append("---")

    if len(body_parts) == 1 and body_parts[0].startswith("[User]\n"):
        pieces.append(body_parts[0][len("[User]\n"):])
    else:
        pieces.append("\n\n".join(body_parts))

    return "\n".join(pieces)


def _parse_codex_jsonl(stdout: str) -> tuple[str, list[dict[str, Any]], int, int, str | None]:
    """Parse `codex exec --json` JSONL stream.

    Returns (text, parsed_events, tokens_in, tokens_out, error).
    """
    events: list[dict[str, Any]] = []
    text_chunks: list[str] = []
    tokens_in = 0
    tokens_out = 0
    parse_warnings = 0

    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            parse_warnings += 1
            continue
        events.append(ev)
        if not isinstance(ev, dict):
            continue
        et = ev.get("type")
        if et == "item.completed":
            item = ev.get("item") or {}
            if isinstance(item, dict) and item.get("type") == "agent_message":
                txt = item.get("text")
                if isinstance(txt, str) and txt:
                    text_chunks.append(txt)
        elif et == "turn.completed":
            usage = ev.get("usage") or {}
            if isinstance(usage, dict):
                tokens_in = int(usage.get("input_tokens") or 0) + int(usage.get("cached_input_tokens") or 0)
                tokens_out = int(usage.get("output_tokens") or 0)
        elif et in ("error", "turn.failed"):
            # Surface as warning; caller will see error string below.
            pass

    err: str | None = None
    if not text_chunks:
        err = "codex CLI: no agent_message events in JSONL output"
    elif parse_warnings:
        err = f"codex CLI: {parse_warnings} unparseable JSONL line(s)"

    return "\n".join(text_chunks), events, tokens_in, tokens_out, err


class CodexCliProvider:
    name = "codex_cli"

    def __init__(self, binary: str = CODEX_BIN) -> None:
        self.binary = binary

    async def call(
        self,
        request: CallRequest,
        *,
        model: ModelSpec,
        timeout_s: int,
    ) -> CallResult:
        messages = list(request.get("messages") or [])
        prompt = _build_prompt(messages)

        slug = model.get("slug") or request.get("model") or "gpt-5.5"

        # `--output-last-message` is a belt-and-braces fallback if JSONL parsing fails.
        last_msg_fd, last_msg_path = tempfile.mkstemp(prefix="codex_last_", suffix=".txt")
        os.close(last_msg_fd)

        argv: list[str] = [
            self.binary,
            "exec",
            "--json",
            "--skip-git-repo-check",
            "--ephemeral",
            "-s", "read-only",
            "-m", slug,
            "--output-last-message", last_msg_path,
            "-",  # read prompt from stdin
        ]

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
                    proc.communicate(input=prompt.encode("utf-8")),
                    timeout=timeout_s,
                )
            except asyncio.TimeoutError:
                err = f"codex CLI timed out after {timeout_s}s"
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5)
                except asyncio.TimeoutError:
                    pass
        except FileNotFoundError:
            err = f"codex binary not found at {self.binary!r}"
        except Exception as e:  # pragma: no cover
            err = f"codex CLI launch failed: {type(e).__name__}: {e}"

        latency_ms = int((time.monotonic() - t0) * 1000)
        finished_at = _iso_now()

        if err is None:
            assert proc is not None
            stdout = stdout_b.decode("utf-8", errors="replace")
            stderr = stderr_b.decode("utf-8", errors="replace")
            if proc.returncode != 0:
                err = (
                    f"codex CLI exit={proc.returncode}; "
                    f"stderr={stderr.strip()[:500]!r}"
                )
                text = stdout
                raw = {"stdout": stdout, "stderr": stderr, "returncode": proc.returncode}
            else:
                text, events, tokens_in, tokens_out, parse_err = _parse_codex_jsonl(stdout)
                raw = {"events": events}
                if stderr.strip():
                    raw["_stderr"] = stderr
                if not text:
                    # Fallback 1: the --output-last-message file.
                    try:
                        with open(last_msg_path, "r", encoding="utf-8") as f:
                            file_text = f.read().strip()
                        if file_text:
                            text = file_text
                            err = parse_err or "codex CLI: used --output-last-message fallback"
                        else:
                            text = stdout
                            err = parse_err or "codex CLI: empty agent_message and empty last-message file"
                    except OSError:
                        text = stdout
                        err = parse_err or "codex CLI: could not read last-message fallback file"
                elif parse_err:
                    err = parse_err

        # Cleanup
        try:
            os.unlink(last_msg_path)
        except OSError:
            pass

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
    provider = CodexCliProvider()
    req: CallRequest = {
        "model": model_slug,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 256,
    }
    model: ModelSpec = {
        "id": "gpt-5.5",
        "name": "GPT-5.5",
        "vendor": "openai",
        "provider": "codex_cli",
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
    p = argparse.ArgumentParser(description="CodexCliProvider self-test")
    p.add_argument("--selftest", metavar="PROMPT", help="Run a single call with this prompt")
    p.add_argument("--model", default="gpt-5.5", help="Model slug (default: gpt-5.5)")
    p.add_argument("--timeout", type=int, default=120)
    args = p.parse_args(argv)
    if not args.selftest:
        p.print_help()
        return 1
    return asyncio.run(_selftest(args.selftest, args.model, args.timeout))


if __name__ == "__main__":
    raise SystemExit(_main())
