"""
Iteratively generate a short story with an Ollama-served model until it outputs <THE END>.

Usage:
  python run_story_generator.py --model "ministral-3:14b" --seed "Once upon a time..."

By default this uses the local Ollama at http://localhost:11434 (override with OLLAMA_HOST).
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

try:
    import requests
    from requests import RequestException
except ImportError:
    sys.exit("Missing dependency: requests. Install with `pip install requests` and rerun.")


def ensure_model_available(model: str, host: str, timeout: int) -> None:
    """Assert the requested model is present in Ollama; exit with a clear message otherwise."""
    url = host.rstrip("/") + "/api/tags"
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    tags = resp.json().get("models", [])
    available = {m.get("name") for m in tags}
    if model not in available:
        msg = (
            f"Model '{model}' not found on Ollama server at {host}. "
            f"Available models: {sorted(available) if available else 'none'}"
        )
        sys.exit(msg)


def call_ollama(
    model: str,
    prompt: str,
    host: str,
    timeout: int,
    temperature: float,
    num_predict: Optional[int],
) -> str:
    """Call Ollama's /generate API and return the raw text response."""
    url = host.rstrip("/") + "/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "temperature": temperature,
    }
    if num_predict is not None:
        payload["num_predict"] = num_predict

    response = requests.post(url, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    return data.get("response", "")


def build_prompt(system_prompt: str, story: str) -> str:
    """Combine system guidance with current story context."""
    return f"{system_prompt}\n\nCurrent story:\n{story}\n\nWrite the next paragraph:"


def trim_context(text: str, limit: int) -> str:
    """Keep only the most recent characters to avoid overfilling context."""
    if len(text) <= limit:
        return text
    return text[-limit:]


def save_story(story: str, path: str) -> None:
    """Persist the current story to disk."""
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(story + "\n")
    except OSError as e:
        print(f"\nFailed to save story to {path}: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a short story iteratively with Ollama.")
    parser.add_argument("--model", default="ministral-3:14b", help="Ollama model name.")
    parser.add_argument("--seed", default="On a quiet evening, an unexpected visitor knocked on the door.",
                        help="Initial seed paragraph.")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Optional maximum number of paragraphs; omit for unlimited until <THE END>.")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature.")
    parser.add_argument("--num-predict", type=int, default=None, help="Optional cap on tokens per call.")
    parser.add_argument("--max-context-chars", type=int, default=12000,
                        help="Trim story context to this many characters to stay within context limits.")
    parser.add_argument("--timeout", type=int, default=120, help="Per-request timeout (seconds).")
    parser.add_argument("--output", default="story.txt", help="File path to save the final story.")
    args = parser.parse_args()

    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    ensure_model_available(args.model, host, args.timeout)

    system_prompt = (
        "You are an imaginative, concise storyteller. Write the story one paragraph at a time, "
        "keeping paragraphs to 1-4 sentences. Continue from the existing text without repeating it. "
        "Maintain coherence and avoid restating earlier details. Aim to finish the story within the "
        "next few paragraphs and always end with the token <THE END> at the end of the final paragraph. "
        "If the story feels long enough, conclude immediately in the next paragraph. Do not add code "
        "fences or JSON; respond with plain text only."
    )

    story = args.seed.strip()
    print(f"Seed: {story}\n")

    step = 0
    while True:
        step += 1
        prompt = build_prompt(system_prompt, story)
        try:
            raw = call_ollama(
                model=args.model,
                prompt=prompt,
                host=host,
                timeout=args.timeout,
                temperature=args.temperature,
                num_predict=args.num_predict,
            )
        except RequestException as e:
            sys.exit(f"Request error while contacting Ollama: {e}")

        addition = raw.strip()
        print(f"Paragraph {step}: {addition}\n")

        story = f"{story}\n\n{addition}".strip()
        save_story(story, args.output)
        if "<THE END>" in addition:
            break

        story = trim_context(story, args.max_context_chars)
        if args.max_steps is not None and step >= args.max_steps:
            print("Reached max steps without receiving <THE END>.")
            break

    print("\n=== Final Story ===\n")
    print(story)

    try:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(story + "\n")
        print(f"\nStory saved to {args.output}")
    except OSError as e:
        print(f"\nFailed to save story to {args.output}: {e}")


if __name__ == "__main__":
    main()
