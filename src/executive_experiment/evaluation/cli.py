from __future__ import annotations
import argparse
import json
import re
import time
from pathlib import Path
from typing import Any
import requests

def extract_tool_ids(content: str) -> list[str]:
    text = content.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if match:
        text = match.group(1)
    value: Any = json.loads(text)
    if not isinstance(value, dict) or not isinstance(value.get("tool_ids"), list):
        raise ValueError("response must be a JSON object with a tool_ids array")
    if not all(isinstance(item, str) for item in value["tool_ids"]):
        raise ValueError("tool_ids must contain strings")
    return value["tool_ids"]

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="local-executive")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    tasks = [json.loads(line) for line in args.tasks.read_text(encoding="utf-8").splitlines() if line.strip()]
    results: list[dict[str, Any]] = []
    for task in tasks:
        prompt = ('Select appropriate tool IDs. Return only JSON: {"tool_ids":["id"]}.\nTask: ' + task["prompt"])
        started = time.perf_counter()
        try:
            response = requests.post(
                args.endpoint.rstrip("/") + "/chat/completions",
                json={"model": args.model, "messages": [{"role": "user", "content": prompt}],
                      "temperature": 0, "max_tokens": args.max_tokens},
                timeout=args.timeout)
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            predicted = extract_tool_ids(content)
            valid, error = True, None
        except (requests.RequestException, KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
            content, predicted, valid, error = "", [], False, str(exc)
        expected = task["expected"]["tool_ids"]
        results.append({
            "task_id": task["task_id"], "split": task["split"],
            "expected_tool_ids": expected, "predicted_tool_ids": predicted,
            "valid_output": valid, "exact_match": valid and predicted == expected,
            "top_k_hit": valid and bool(set(predicted) & set(expected)),
            "latency_seconds": time.perf_counter() - started,
            "raw_output": content, "error": error
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row) + "\n" for row in results), encoding="utf-8")
    total = len(results)
    summary = {
        "tasks": total,
        "valid_outputs": sum(bool(row["valid_output"]) for row in results),
        "exact_matches": sum(bool(row["exact_match"]) for row in results),
        "valid_output_rate": sum(bool(row["valid_output"]) for row in results) / total if total else 0,
        "exact_match_rate": sum(bool(row["exact_match"]) for row in results) / total if total else 0,
        "mean_latency_seconds": sum(row["latency_seconds"] for row in results) / total if total else 0
    }
    print(json.dumps(summary, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
