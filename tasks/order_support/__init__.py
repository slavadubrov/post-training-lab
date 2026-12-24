"""Order support: answer delivery questions for a signed-in customer with two lookup tools.

This module is the task interface that `posttrain` reads. The rows it grades are written
by `python -m tasks.order_support.build`.
"""

from dataclasses import asdict

from .cases import TOOLS, Case, Order, dispatch
from .grading import grade as grade_case
from .prompts import prefix

__all__ = ["TOOLS", "call_tool", "grade", "start", "to_case", "to_row"]

# A critical error is a statement the records do not support.
CRITICAL = {
    "UNSUPPORTED_DATE",
    "OVERSTATED_ESTIMATE",
    "UNSUPPORTED_STATUS",
    "UNSUPPORTED_CARRIER",
    "UNSUPPORTED_MISSING_ESTIMATE",
    "WRONG_ORDER",
    "UNJUSTIFIED_ORDER_SELECTION",
    "UNSUPPORTED_RETRY_PROMISE",
    "MISREPORTED_MISSING_ESTIMATE",
    "MISREPORTED_NO_MATCH",
    "MISREPORTED_TOOL_FAILURE",
    "WRONG_VERDICT",
}


def to_row(case: Case) -> dict:
    row: dict = asdict(case)
    del row["split"], row["reference_replies"]
    row["turns"] = list(case.turns)
    row["orders"] = [
        {"id": order.id, "item": order.item, "eta": order.eta} for order in case.orders
    ]
    return row


def to_case(row: dict) -> Case:
    return Case(
        id=row["id"],
        group=row["group"],
        customer=row["customer"],
        split="eval",
        condition=row["condition"],
        turns=tuple(row["turns"]),
        orders=tuple(Order(customer=row["customer"], **o) for o in row["orders"]),
        target=row["target"],
        requested_item=row["requested_item"],
        failing_tool=row["failing_tool"],
    )


def start(row: dict, variant: str = "explicit") -> list[dict]:
    """The system prompt, and for `few_shot` two example conversations."""
    return prefix(variant)


def call_tool(row: dict, name: object, arguments: object) -> dict:
    return dispatch(to_case(row), name, arguments)


def grade(row: dict, turns: list[dict]) -> dict:
    if "verdict" in row:
        # A deadline question of part 2: the same grader, then the preference rubric.
        from .preferences import judge

        verdict = judge(row, turns)
    else:
        verdict = grade_case(to_case(row), turns)
    verdict["critical"] = [r for r in verdict["reasons"] if r in CRITICAL]
    return verdict
