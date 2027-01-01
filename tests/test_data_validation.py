import json
from pathlib import Path

from executive_experiment.data.validate import validate_file


def test_valid_router_example(tmp_path: Path) -> None:
    task = {
        "task_id": "t1",
        "split": "heldout",
        "prompt": "Find weather",
        "expected": {"tool_ids": ["weather.forecast"]},
    }
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps(task) + "\\n", encoding="utf-8")
    schema = Path("data/schemas/router-task.schema.json")
    assert validate_file(path, schema) == []


def test_duplicate_ids_rejected(tmp_path: Path) -> None:
    task = {
        "task_id": "same",
        "split": "train",
        "prompt": "Task",
        "expected": {"tool_ids": ["tool.one"]},
    }
    path = tmp_path / "tasks.jsonl"
    path.write_text(
        json.dumps(task) + "\\n" + json.dumps(task) + "\\n", encoding="utf-8"
    )
    schema = Path("data/schemas/router-task.schema.json")
    errors = validate_file(path, schema)
    assert any("duplicate task_id" in error for error in errors)
