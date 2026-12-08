"""Write the order-support data files that `posttrain` reads.

Run from the repository root: python -m tasks.order_support.build

Training files hold chat rows: one row per customer question, ending at the reference answer.
Evaluation files hold case rows: the customer's turns and the order records behind the tools.
"""

from dataclasses import replace
from pathlib import Path

from posttrain.data import write_rows

from . import TOOLS, to_row
from .cases import Case, cases, demonstration
from .prompts import prefix
from .study_data import study_cohorts

DATA = Path(__file__).resolve().parents[2] / "data" / "order_support"


def chat_rows(cohort: list[Case]) -> list[dict]:
    """One row per customer question.

    Some templates render assistant turns before the last question differently from the
    newest one. Each row therefore ends at the reply to one question, and training scores
    only the turns that answer it.
    """
    context = prefix("explicit")
    rows = []
    for case in cohort:
        # Reference dialogues are built for the training split only, so relabel a copy.
        messages = context + demonstration(replace(case, split="train"))
        questions = [
            i
            for i, m in enumerate(messages)
            if i >= len(context) and m["role"] == "user"
        ]
        for n, start in enumerate(questions):
            last = n == len(questions) - 1
            stop = len(messages) if last else questions[n + 1]
            rows.append(
                {
                    "id": case.id if last else f"{case.id}@{n + 1}",
                    "group": case.group,
                    "messages": messages[:stop],
                    "tools": TOOLS,
                }
            )
    return rows


def main() -> None:
    source = DATA / "source"
    train_60, valid = study_cohorts(50, source / "study-v2.json")
    train_12, _ = study_cohorts(10, source / "study-v3.json")
    train_240, _ = study_cohorts(200, source / "study-v3.json")
    _, test = study_cohorts(50, source / "final-test-b.json")
    files = {
        "train-12.jsonl": chat_rows(train_12),
        "train-60.jsonl": chat_rows(train_60),
        "train-240.jsonl": chat_rows(train_240),
        "valid-chat.jsonl": chat_rows(valid),
        "valid.jsonl": [to_row(case) for case in valid],
        "test.jsonl": [to_row(case) for case in test],
        "prompt-dev.jsonl": [to_row(case) for case in cases("dev")],
        "prompt-check.jsonl": [to_row(case) for case in cases("test")],
    }
    for name, rows in files.items():
        write_rows(DATA / name, rows)
        print(f"{name}: {len(rows)} rows from {len({r['group'] for r in rows})} groups")


if __name__ == "__main__":
    main()
