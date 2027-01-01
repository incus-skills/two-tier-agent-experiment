from __future__ import annotations

import argparse
import json
from pathlib import Path

from jsonschema import Draft202012Validator


def validate_file(path: Path, schema_path: Path) -> list[str]:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    errors: list[str] = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"{path}:{line_number}: invalid JSON: {exc}")
            continue
        for error in validator.iter_errors(item):
            location = ".".join(str(part) for part in error.absolute_path)
            errors.append(f"{path}:{line_number}:{location}: {error.message}")
        if isinstance(item, dict) and isinstance(item.get("task_id"), str):
            task_id = item["task_id"]
            if task_id in seen:
                errors.append(f"{path}:{line_number}: duplicate task_id {task_id!r}")
            seen.add(task_id)
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument(
        "--schema", type=Path, default=Path("data/schemas/router-task.schema.json")
    )
    args = parser.parse_args()
    errors = [error for path in args.paths for error in validate_file(path, args.schema)]
    if errors:
        print("\\n".join(errors))
        return 1
    print(f"Validated {len(args.paths)} file(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
