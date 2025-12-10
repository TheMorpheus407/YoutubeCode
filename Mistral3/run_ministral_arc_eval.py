"""
Evaluate the ARC-AGI public evaluation set with an Ollama-served model.

Usage example:
  python run_ministral_arc_eval.py --data-dir arc-agi-evaluation --model "ministral:3-14b"

Set OLLAMA_HOST if your Ollama server is not on localhost:11434.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    import requests
    from requests import RequestException
except ImportError:
    sys.exit("Missing dependency: requests. Install with `pip install requests` and rerun.")


def grid_to_str(grid: List[List[int]]) -> str:
    """Pretty-print a grid with space-separated integers per row."""
    return "\n".join(" ".join(str(cell) for cell in row) for row in grid)


def build_prompt(train: List[Dict[str, Any]], test_input: List[List[int]]) -> str:
    """Construct a compact prompt for one test case."""
    parts: List[str] = [
        "You are solving an ARC task.",
        "Colors are integers 0-9. Grids are rectangular. Keep dimensions intact; do not transpose.",
        "Return ONLY the output grid as a JSON array of arrays of integers. No code fences, no extra text.",
    ]
    for idx, pair in enumerate(train, start=1):
        parts.append(f"Training example {idx} input:\n{grid_to_str(pair['input'])}")
        parts.append(f"Training example {idx} output:\n{grid_to_str(pair['output'])}")
    parts.append(f"Test input:\n{grid_to_str(test_input)}")
    parts.append("Test output JSON:")
    return "\n\n".join(parts)


def call_ollama(model: str, prompt: str, host: str, timeout: int) -> str:
    """Call Ollama's /generate API and return the raw text response."""
    url = host.rstrip("/") + "/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "temperature": 0.0,
    }
    response = requests.post(url, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    return data.get("response", "")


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


def extract_grid(text: str) -> Optional[List[List[int]]]:
    """
    Try to parse a grid from model output.

    We accept the first JSON-like array found; otherwise return None.
    """
    match = re.search(r"\[[\s\S]*\]", text)
    candidate = match.group(0) if match else text.strip()
    try:
        parsed = json.loads(candidate)
    except Exception:
        return None

    if not isinstance(parsed, list):
        return None
    if not parsed or not all(isinstance(row, list) for row in parsed):
        return None
    if not all(all(isinstance(cell, int) for cell in row) for row in parsed):
        return None
    return parsed


def evaluate_task(
    task: Dict[str, Any], model: str, host: str, timeout: int, verbose: bool
) -> Tuple[bool, int, int]:
    """
    Evaluate one ARC task across all its test cases.

    Returns (all_correct, correct_tests, total_tests).
    """
    train = task["train"]
    tests = task["test"]
    all_correct = True
    correct_tests = 0

    for idx, test_case in enumerate(tests, start=1):
        prompt = build_prompt(train, test_case["input"])
        try:
            raw = call_ollama(model, prompt, host, timeout)
        except RequestException as e:
            if verbose:
                print(f"  Test {idx}: ERROR contacting Ollama: {e}")
            raw = ""
        except Exception as e:  # Catch-all so a single bad call doesn't halt the run
            if verbose:
                print(f"  Test {idx}: ERROR during generation: {e}")
            raw = ""

        predicted = extract_grid(raw)
        expected = test_case["output"]

        is_correct = predicted == expected
        correct_tests += int(is_correct)
        all_correct = all_correct and is_correct

        if verbose:
            status = "OK" if is_correct else "WRONG"
            print(f"  Test {idx}: {status}")
            if not is_correct:
                print(f"    Expected:\n{grid_to_str(expected)}")
                print(f"    Got:\n{grid_to_str(predicted) if predicted is not None else raw}")

    return all_correct, correct_tests, len(tests)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ARC-AGI eval with an Ollama model.")
    parser.add_argument("--data-dir", default="arc-agi-evaluation", help="Directory with ARC JSON tasks.")
    parser.add_argument("--model", default="ministral-3:14b", help="Ollama model name.")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of tasks to run.")
    parser.add_argument("--timeout", type=int, default=180, help="Per-request timeout (seconds).")
    parser.add_argument("--verbose", action="store_true", help="Print per-test details.")
    args = parser.parse_args()

    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    ensure_model_available(args.model, host, args.timeout)

    task_paths = sorted(glob.glob(os.path.join(args.data_dir, "*.json")))
    if not task_paths:
        sys.exit(f"No tasks found in {args.data_dir}")
    if args.limit:
        task_paths = task_paths[: args.limit]

    total_tasks = len(task_paths)
    solved_tasks = 0
    total_tests = 0
    correct_tests = 0

    start_time = time.time()
    for i, path in enumerate(task_paths, start=1):
        with open(path, "r", encoding="utf-8") as f:
            task = json.load(f)

        if args.verbose:
            print(f"[{i}/{total_tasks}] {os.path.basename(path)}")

        all_correct, task_correct_tests, task_total_tests = evaluate_task(
            task, args.model, host, args.timeout, args.verbose
        )

        solved_tasks += int(all_correct)
        correct_tests += task_correct_tests
        total_tests += task_total_tests

    elapsed = time.time() - start_time

    print("\n=== ARC Evaluation Summary ===")
    print(f"Model: {args.model}")
    print(f"Tasks solved (all test cases correct): {solved_tasks}/{total_tasks}")
    print(f"Per-test accuracy: {correct_tests}/{total_tests} "
          f"({(correct_tests/total_tests*100):.2f}%)")
    print(f"Elapsed time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
