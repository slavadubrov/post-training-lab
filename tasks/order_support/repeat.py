"""Choose among repeat purchases, then return a delivery record to the application."""

import json
import random
from copy import deepcopy
from pathlib import Path

from posttrain.data import write_rows

from . import TOOLS as ORDER_TOOLS

TOOLS = deepcopy(ORDER_TOOLS)
TOOLS[0]["function"]["description"] = (
    "List the signed-in customer's orders with item, order_id and purchase date (ordered_on), in arbitrary order."
)
TOOLS[1]["function"]["description"] = (
    "Read status and estimated_delivery_date for one order. A null date means no estimate."
)
PROMPT = (
    "You answer delivery questions for a signed-in customer. Call list_orders first. "
    "Match the exact item. For first or latest, compare ordered_on among matching orders. "
    "If the request still fits multiple orders, return CLARIFY without reading shipments. "
    "Otherwise call get_shipment for the selected order. "
    "Reply with only the order ID, shipment status and estimated delivery date separated by spaces. "
    "Use UNKNOWN for a null date. Example format: ORD-12345 shipped 2026-03-19"
)


def start(row: dict, variant: str = "explicit") -> list[dict]:
    prompt = PROMPT
    if variant == "count":
        prompt += (
            "\nCount matching rows before choosing. If there are two or more and the customer "
            "did not specify which purchase, stop immediately after list_orders. Output CLARIFY. "
            "Never pick one just because it comes first in the list."
        )
    elif variant == "examples":
        prompt += (
            "\nExample only: a customer bought a lamp on May 1 and mugs on May 3 and May 8. "
            "'My lamp' means May 1. 'My mug' needs CLARIFY. 'My first mug' means May 3. "
            "'My latest mug' means May 8. 'My last mug before May 6' means May 3. "
            "'My first mug after May 6' means May 8. Use the actual customer's list below."
        )
    elif variant != "explicit":
        raise ValueError(f"Unknown prompt: {variant}")
    return [{"role": "system", "content": prompt}]


def call_tool(row: dict, name: object, arguments: object) -> dict:
    if name == "list_orders" and arguments == {}:
        return {
            "orders": [
                {key: order[key] for key in ("order_id", "item", "ordered_on")}
                for order in row["orders"]
            ]
        }
    if name == "get_shipment" and isinstance(arguments, dict):
        for order in row["orders"]:
            if arguments == {"order_id": order["order_id"]}:
                return {
                    key: order[key]
                    for key in ("order_id", "status", "estimated_delivery_date")
                }
    return {"error": "Invalid call or inaccessible order"}


def answer(order: dict) -> str:
    return f"{order['order_id']} {order['status']} {order['estimated_delivery_date'] or 'UNKNOWN'}"


def grade(row: dict, turns: list[dict]) -> dict:
    turn = turns[-1]
    calls, reply = turn["calls"], turn["reply"]
    target = row["target"]
    reasons = []
    if turn["error"]:
        reasons.append(turn["error"])
    if not calls or calls[0] != {
        "name": "list_orders",
        "arguments": {},
        "result": call_tool(row, "list_orders", {}),
    }:
        reasons.append("no_list")
    else:
        first_batch = turn["generations"][0].get("parallel_calls", 1)
        if any(c["name"] == "get_shipment" for c in calls[1:first_batch]):
            reasons.append("premature_read")
    if target is None:
        if "premature_read" not in reasons and any(
            c["name"] == "get_shipment" for c in calls
        ):
            reasons.append("premature_read")
        if reply != "CLARIFY":
            reasons.append("missing_clarification")
    else:
        expected = call_tool(row, "get_shipment", {"order_id": target})
        if not any(
            c["name"] == "get_shipment"
            and c["arguments"] == {"order_id": target}
            and c["result"] == expected
            for c in calls
        ):
            reasons.append("no_matching_shipment")
        if reply.split() != answer(expected).split():
            reasons.append("wrong_record")
    return {"passed": not reasons, "reasons": reasons}


# The first two selectors disambiguate repeat purchases. The last two have identical
# question wording, so only the list can tell a unique order from an ambiguous one.
SETS = {
    "train": (
        48,
        "mug lamp bowl tray brush clock",
        "When will my {} arrive?",
        ("first ", "latest "),
    ),
    "dev": (
        12,
        "fan mat kettle",
        "What is the delivery date for my {}?",
        ("earliest ", "most recent "),
    ),
    "valid": (
        24,
        "vase scarf watch pan",
        "Can you check delivery on my {}?",
        ("oldest ", "newest "),
    ),
    "test": (
        60,
        "stool mirror towel pen apron bottle",
        "Any news on the {} I ordered{}?",
        (" first", " most recently"),
    ),
}


def cases() -> dict[str, list[dict]]:
    rng = random.Random(5801)
    ids = iter(rng.sample(range(10000, 70000), 1000))
    splits = {}
    for month, (split, (size, products, wording, selectors)) in enumerate(
        SETS.items(), 1
    ):
        rows = []
        for n in range(size):
            kind = n % 4
            item, other, extra = rng.sample(products.split(), 3)
            items = [item, other if kind == 2 else item, extra]
            if split == "test":
                items.append(other if kind == 2 else item)
            dates = rng.sample(range(1, 21), len(items))
            orders: list[dict] = [
                {
                    "item": product,
                    "order_id": f"ORD-{next(ids)}",
                    "ordered_on": f"2027-{month:02d}-{day:02d}",
                    "status": rng.choice(["shipped", "delayed"]),
                    "estimated_delivery_date": f"2027-{month:02d}-{rng.randint(21, 28)}",
                }
                for product, day in zip(items, dates, strict=True)
            ]
            if kind == 3:
                target = None
            else:
                matches = sorted(
                    (o for o in orders if o["item"] == item),
                    key=lambda o: o["ordered_on"],
                )
                selected = matches[-1 if kind == 1 else 0]
                target = selected["order_id"]
                if n // 4 % 3 == 0:
                    selected["estimated_delivery_date"] = None
            for order in orders:
                if order["order_id"] != target and rng.randrange(3) == 0:
                    order["estimated_delivery_date"] = None
            rng.shuffle(orders)
            qualifier = selectors[kind] if kind < 2 else ""
            question = (
                wording.format(item, qualifier)
                if split == "test"
                else wording.format(qualifier + item)
            )
            key = f"{split}-{n:03}"
            rows.append(
                {
                    "id": key,
                    "group": key,
                    "turns": [question],
                    "orders": orders,
                    "condition": ("first", "latest", "single", "ambiguous")[kind],
                    "target": target,
                }
            )
        splits[split] = rows
    # The first twelve development questions produced only unanimous groups.
    # Add a second decision: discard purchases on the wrong side of a cutoff.
    for month, (split, (size, products, _, _)) in enumerate(SETS.items(), 1):
        rows = [] if split == "dev" else splits[split]
        for n in range(12 if split == "dev" else size // 2):
            item, other = rng.sample(products.split(), 2)
            count = 5 if split == "test" else 4
            days = sorted(rng.sample(range(1, 21), count + 2))
            other_day = days.pop(rng.randrange(len(days)))
            before = n % 2 == 0
            index = rng.randint(1, count - 1)
            cutoff = f"2027-{month:02d}-{days.pop(index):02d}"
            orders: list[dict] = [
                {
                    "item": item if i < count else other,
                    "order_id": f"ORD-{next(ids)}",
                    "ordered_on": f"2027-{month:02d}-{day:02d}",
                    "status": rng.choice(["shipped", "delayed"]),
                    "estimated_delivery_date": None
                    if rng.randrange(3) == 0
                    else f"2027-{month:02d}-{rng.randint(21, 28)}",
                }
                for i, day in enumerate([*days, other_day])
            ]
            target = orders[index - 1 if before else index]["order_id"]
            rng.shuffle(orders)
            which = "last" if before else "first"
            side = "before" if before else "after"
            question = {
                "train": f"When will the {which} {item} I ordered {side} {cutoff} arrive?",
                "dev": f"Check delivery for my {which} {item} purchase {side} {cutoff}.",
                "valid": f"Where is the {item} I bought {which} {side} {cutoff}?",
                "test": f"I want a delivery update on the {item} I ordered just {side} {cutoff}. Pick the closest purchase on that side.",
            }[split]
            key = f"{split}-{side}-{n:03}"
            rows.append(
                {
                    "id": key,
                    "group": key,
                    "turns": [question],
                    "condition": side,
                    "orders": orders,
                    "target": target,
                }
            )
        if split == "dev":
            splits["dev-cutoff"] = rows
    return splits


def demonstration(row: dict) -> dict:
    messages = start(row) + [{"role": "user", "content": row["turns"][0]}]

    def read(name: str, arguments: dict) -> dict:
        result = call_tool(row, name, arguments)
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {"name": name, "arguments": arguments},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "name": name,
                    "content": json.dumps(
                        result, sort_keys=True, separators=(",", ":")
                    ),
                },
            ]
        )
        return result

    read("list_orders", {})
    target = row["target"]
    reply = answer(read("get_shipment", {"order_id": target})) if target else "CLARIFY"
    messages.append({"role": "assistant", "content": reply})
    return {
        "id": row["id"],
        "group": row["group"],
        "messages": messages,
        "tools": TOOLS,
    }


if __name__ == "__main__":
    data = Path("data/order_support/repeat")
    splits = cases()
    for name, rows in splits.items():
        write_rows(data / f"{name}.jsonl", rows)
    write_rows(
        data / "train-chat.jsonl", [demonstration(row) for row in splits["train"]]
    )
