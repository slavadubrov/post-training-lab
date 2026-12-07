"""Read and write examples: one JSON object per line.

Every row has an `id` and a `group`. `group` names the unit that must be new in production
(a customer, a document, a supplier), and no group may be in two splits.

A training row holds `messages` in the Hugging Face chat format, ending with the assistant
answer you want, and optional `tools`. An evaluation row holds either the same `messages`
(the model then writes the last answer) or the fields its task needs, such as `turns`.
"""

import hashlib
import json
from pathlib import Path


def read_rows(path: str | Path) -> list[dict]:
    rows = [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]
    if not rows:
        raise SystemExit(f"{path} has no examples")
    for number, row in enumerate(rows, 1):
        row.setdefault("id", f"{Path(path).stem}-{number}")
        row.setdefault("group", row["id"])
    if len({row["id"] for row in rows}) != len(rows):
        raise SystemExit(f"{path} repeats an id")
    return rows


def write_rows(path: str | Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    )


def require_answers(rows: list[dict], path: str | Path) -> None:
    """Training needs the answer the model should write as the last message."""
    for row in rows:
        messages = row.get("messages") or [{}]
        if messages[-1].get("role") != "assistant":
            raise SystemExit(
                f"{path}, {row['id']}: the last message must be from the assistant"
            )


def shared_groups(first: list[dict], second: list[dict]) -> set[str]:
    return {row["group"] for row in first} & {row["group"] for row in second}


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path: str | Path, value: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
