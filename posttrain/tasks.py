"""A task says how to start a conversation, run its tools and grade the result.

A task is a Python module, named as `tasks.order_support` or as a path to a file.
Every function is optional:

    TOOLS = [...]                                  tool definitions shown to the model
    def start(row, variant) -> list[dict]          messages before the row's first user turn
    def call_tool(row, name, arguments) -> dict    run one tool call for this row
    def grade(row, turns) -> bool | dict           judge the finished conversation

`turns` is a list with one entry per user turn: `{"user", "calls", "reply", "error"}`.
`grade` returns True or False, or a dict with `passed` and optional `reasons`,
`critical` (reasons that must never happen) and `reward` (a number for reward-based training).
Without a task, a row passes when the model's reply equals the row's reference answer.
"""

import importlib
import importlib.util
from pathlib import Path


class Task:
    def __init__(self, module=None):
        self.module = module

    def tools(self, row: dict) -> list[dict] | None:
        return row.get("tools") or getattr(self.module, "TOOLS", None)

    def start(self, row: dict, variant: str | None) -> list[dict]:
        start = getattr(self.module, "start", None)
        if start is None:
            if variant:
                raise SystemExit("This task has no prompt variants")
            return []
        return list(start(row, variant) if variant else start(row))

    def call_tool(self, row: dict, name: str, arguments: object) -> dict:
        call = getattr(self.module, "call_tool", None)
        if call is None:
            return {"ok": False, "error": "This task cannot run tools."}
        return call(row, name, arguments)

    def grade(self, row: dict, turns: list[dict]) -> dict:
        grade = getattr(self.module, "grade", None)
        verdict = grade(row, turns) if grade else exact_match(row, turns)
        if not isinstance(verdict, dict):
            verdict = {"passed": bool(verdict)}
        verdict.setdefault("reasons", [])
        verdict.setdefault("critical", [])
        verdict.setdefault("reward", 1.0 if verdict["passed"] else 0.0)
        return verdict


def exact_match(row: dict, turns: list[dict]) -> bool:
    reference = (row.get("messages") or [{}])[-1]
    if reference.get("role") != "assistant":
        raise SystemExit(
            f"{row['id']} has no reference answer. Give a task with a grade function."
        )
    reply = turns[-1]["reply"] if turns else ""
    return reply.strip() == (reference.get("content") or "").strip()


def load_task(spec: str | None) -> Task:
    if not spec:
        return Task()
    if spec.endswith(".py"):
        located = importlib.util.spec_from_file_location(Path(spec).stem, spec)
        if located is None or located.loader is None:
            raise SystemExit(f"Cannot load the task file {spec}")
        module = importlib.util.module_from_spec(located)
        located.loader.exec_module(module)
        return Task(module)
    return Task(importlib.import_module(spec))
