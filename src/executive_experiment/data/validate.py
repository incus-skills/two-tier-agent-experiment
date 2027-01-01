from __future__ import annotations
import argparse
import json
from pathlib import Path
from jsonschema import Draft202012Validator

def validate_file(path: Path, schema_path: Path) -> list[str]:
    validator = Draft202012Validator(json.loads(schema_path.read_text(encoding="utf-8")))
    errors: list[str] = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"{path}:{number}: invalid JSON: {exc}")
            continue
        for error in validator.iter_errors(item):
            loc = ".".join(str(part) for part in error.absolute_path)
            errors.append(f"{path}:{number}:{loc}: {error.message}")
        if isinstance(item, dict) and isinstance(item.get("task_id"), str):
            task_id = item["task_id"]
            if task_id in seen:
                errors.append(f"{path}:{number}: duplicate task_id {task_id!r}")
            seen.add(task_id)
    return errors

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--schema", type=Path, default=Path("data/schemas/router-task.schema.json"))
    args = parser.parse_args()
    errors = [err for path in args.paths for err in validate_file(path, args.schema)]
    if errors:
        print("\n".join(errors))
        return 1
    print(f"Validated {len(args.paths)} file(s).")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
