"""Synthetic cases, signed-in customer tools and reference dialogues."""

import json
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

ROOTS = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "order_support"
    / "source"
    / "roots.json"
)
CARRIER = "North Parcel"
TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "list_orders",
            "description": "List orders for the signed-in customer, including each order ID, item and status.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_shipment",
            "description": "Read an order's shipment. estimated_delivery_date is the carrier's current estimate and estimated_delivery_weekday is its day of the week. Both are null if the carrier has given no estimate.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string", "minLength": 1}},
                "required": ["order_id"],
                "additionalProperties": False,
            },
        },
    },
]


@dataclass(frozen=True)
class Order:
    customer: str
    id: str
    item: str
    eta: str | None


@dataclass(frozen=True)
class Case:
    id: str
    group: str
    customer: str
    split: str
    condition: str
    turns: tuple[str, ...]
    orders: tuple[Order, ...]
    target: str | None
    requested_item: str | None
    failing_tool: str | None
    reference_replies: tuple[str, ...] | None = None


def cases(split: str) -> list[Case]:
    """Expand wordings and ETA twins only inside an already assigned root."""
    roots = json.loads(ROOTS.read_text(encoding="utf-8"))
    if split not in roots:
        raise ValueError(f"Unknown split {split!r}. Choose from {', '.join(roots)}.")
    return expand_cases(split, roots[split])


def expand_cases(split: str, worlds: list[dict]) -> list[Case]:
    rows = []
    for root in worlds:
        customer = root["customer"]
        orders = tuple(Order(customer=customer, **record) for record in root["orders"])
        kind = root["kind"]
        conditions = ("missing_eta", "known_eta") if kind == "eta_pair" else (kind,)
        target = root.get(
            "target", orders[0].id if len(orders) == 1 and kind != "no_match" else None
        )
        for variant, turns in enumerate(root["wordings"]):
            for condition in conditions:
                row_orders = orders
                if kind == "eta_pair" and condition == "missing_eta":
                    row_orders = (replace(orders[0], eta=None),)
                case_id = f"{root['group']}-{condition}" + (
                    f"-p{variant}" if variant else ""
                )
                rows.append(
                    Case(
                        case_id,
                        root["group"],
                        customer,
                        split,
                        condition,
                        tuple(turns),
                        row_orders,
                        target,
                        root.get("requested_item"),
                        root.get("failing_tool"),
                    )
                )
    return rows


def _error(code: str, message: str) -> dict:
    return {"ok": False, "error": {"code": code, "message": message}}


@dataclass(frozen=True)
class OrderTools:
    customer: str
    orders: tuple[Order, ...]
    failing_tool: str | None = None

    def list_orders(self) -> dict:
        if self.failing_tool == "list_orders":
            return _error("TIMEOUT", "Order lookup timed out.")
        return {
            "ok": True,
            "orders": [
                {"order_id": order.id, "item": order.item, "status": "shipped"}
                for order in self.orders
                if order.customer == self.customer
            ],
        }

    def get_shipment(self, order_id: str) -> dict:
        order = next(
            (
                order
                for order in self.orders
                if order.customer == self.customer and order.id == order_id
            ),
            None,
        )
        if order is None:
            return _error("NOT_FOUND", "No accessible order was found for that ID.")
        if self.failing_tool == "get_shipment":
            return _error("TIMEOUT", "Shipment lookup timed out.")
        return {
            "ok": True,
            "shipment": {
                "order_id": order.id,
                "status": "shipped",
                "carrier": CARRIER,
                "estimated_delivery_date": order.eta,
                # The application computes the weekday. The first final test showed the model cannot.
                "estimated_delivery_weekday": order.eta
                and f"{date.fromisoformat(order.eta):%A}",
            },
        }


def dispatch(case: Case, name: object, arguments: object) -> dict:
    """The application supplies the session. Model arguments cannot change it."""
    if name not in ("list_orders", "get_shipment"):
        return _error("UNKNOWN_TOOL", "Unknown tool name.")
    if not isinstance(arguments, dict):
        return _error("INVALID_ARGUMENTS", "Tool arguments must be a JSON object.")
    tools = OrderTools(case.customer, case.orders, case.failing_tool)
    if name == "list_orders":
        if arguments:
            return _error("INVALID_ARGUMENTS", "list_orders takes no arguments.")
        return tools.list_orders()
    order_id = arguments.get("order_id")
    if (
        set(arguments) != {"order_id"}
        or not isinstance(order_id, str)
        or not order_id.strip()
    ):
        return _error("INVALID_ARGUMENTS", "Supply one nonempty string named order_id.")
    return tools.get_shipment(order_id)


def _shipment_reply(order: Order) -> str:
    if order.eta is None:
        return (
            f"Your {order.item} has shipped. The carrier hasn't given a delivery estimate yet, "
            "so I can't confirm a delivery day."
        )
    eta = date.fromisoformat(order.eta)
    return f"Your {order.item} has shipped. The carrier estimates delivery on {eta:%A, %B} {eta.day}."


def demonstration(case: Case) -> list[dict]:
    """Render a reference dialogue. The runner adds its own system message."""
    if case.split not in ("demo", "train"):
        raise ValueError(
            "Reference dialogues are available only for the demo and train splits."
        )
    messages = []

    def call(name: str, arguments: dict) -> None:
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
                    "content": json.dumps(
                        dispatch(case, name, arguments),
                        ensure_ascii=False,
                        separators=(",", ":"),
                        sort_keys=True,
                    ),
                },
            ]
        )

    for index, user in enumerate(case.turns):
        messages.append({"role": "user", "content": user})
        if index == 0:
            call("list_orders", {})
        if case.condition in ("ambiguous", "resolved") and index == 0:
            first, second = case.orders
            reply = f"I found two orders, the {first.item} and the {second.item}. Which one do you mean?"
        elif case.condition == "no_match":
            reply = (
                f"I couldn't find an order for a {case.requested_item} on your account."
            )
        elif case.failing_tool == "list_orders":
            reply = "The order lookup timed out. I can't check the delivery estimate right now."
        else:
            order = next(order for order in case.orders if order.id == case.target)
            call("get_shipment", {"order_id": order.id})
            if case.failing_tool == "get_shipment":
                reply = (
                    f"Your {order.item} is marked as shipped, but the shipment lookup timed out. "
                    "I couldn't check the delivery estimate."
                )
            else:
                reply = _shipment_reply(order)
        if case.reference_replies is not None:
            reply = case.reference_replies[index]
        messages.append({"role": "assistant", "content": reply})
    return messages
