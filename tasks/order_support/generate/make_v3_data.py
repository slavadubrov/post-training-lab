"""Write study-v3.json: the study-v2 data with 150 more training customers.

Run once after make_v2_data.py: uv run python tasks/order_support/generate/make_v3_data.py
The first 50 training customers are unchanged, so the first 10, 50 and 200 customers give
three nested training sets of 12, 60 and 240 conversations for a learning curve.
Validation is unchanged. The script stops if a new customer, order, item or sentence
occurs in validation or in final-test-b.json.
"""

import json
import random
from datetime import date, timedelta
from itertools import product
from pathlib import Path

DATA = Path(__file__).resolve().parents[3] / "data" / "order_support" / "source"
v2 = json.loads((DATA / "study-v2.json").read_text())
test_b = json.loads((DATA / "final-test-b.json").read_text())["dev"]
rng = random.Random(3)


def facts(worlds):
    return (
        {w["customer"] for w in worlds}
        | {o["id"] for w in worlds for o in w["orders"]}
        | {o["item"] for w in worlds for o in w["orders"]}
        | {w["requested_item"] for w in worlds if "requested_item" in w}
        | {t for w in worlds for wording in w["wordings"] for t in wording}
    )


held_out = facts(v2["dev"]) | facts(test_b)
taken = held_out | facts(v2["train"])

MATERIALS = [
    "oak",
    "steel",
    "bamboo",
    "ceramic",
    "glass",
    "copper",
    "linen",
    "leather",
    "wool",
    "cork",
    "marble",
    "wicker",
    "felt",
    "canvas",
    "enamel",
    "walnut",
]
NOUNS = [
    "tray",
    "bottle",
    "bowl",
    "stool",
    "shelf",
    "basket",
    "coaster set",
    "lamp",
    "clock",
    "jug",
    "planter",
    "bookend",
    "hanger",
    "box",
    "mug",
    "bench",
    "frame",
    "rug",
    "cushion",
    "pot",
]
ITEMS = [f"{m} {n}" for m, n in product(MATERIALS, NOUNS) if f"{m} {n}" not in taken]
rng.shuffle(ITEMS)
items = iter(ITEMS)
MISSING = [
    f"{a} {n}"
    for a, n in product(
        ("folding", "electric", "spare", "travel"),
        ("ladder", "scooter", "heater", "printer", "blender", "tent", "radio", "drill"),
    )
]
rng.shuffle(MISSING)

CONTEXT = [
    "",
    "",
    "",
    "It's a gift for my sister. ",
    "I'm moving next week. ",
    "I'll be travelling from Thursday. ",
    "I work nights this week. ",
    "My neighbour can take it in on Tuesday. ",
    "Hi there. ",
    "Quick question. ",
    "I'm out of town until Saturday. ",
    "We have guests on Sunday. ",
]
ABOUT_ITEM = [
    "When is the {} going to be delivered?",
    "Do you know the delivery day for the {}?",
    "Is the {} coming on Wednesday?",
    "Will I have the {} by Monday?",
    "What does the carrier say about my {}?",
    "Can you see when my {} arrives?",
    "Is there an estimate for the {} yet?",
    "Should the {} be here before Saturday?",
    "On which date is the {} due?",
    "Could you check the delivery of my {}?",
    "Is my {} expected on the 16th?",
    "How many days until my {} arrives?",
]
ABOUT_ORDER = [
    "When is my order going to be delivered?",
    "Do you know the delivery day for my parcel?",
    "Is my package coming on Tuesday?",
    "Will I have my order by Monday?",
    "What does the carrier say about my delivery?",
    "Can you see when my package arrives?",
    "Is there an estimate for my order yet?",
    "Should my parcel be here before Saturday?",
    "On which date is my delivery due?",
    "Could you check on my delivery?",
]
CHOICE = [
    "The {}.",
    "I meant the {}.",
    "It's the {} I'm asking about.",
    "The {}, thanks.",
    "The order with the {}.",
    "{} is the one.",
    "Check the {}, please.",
    "The {} one, please.",
]

dates = (
    (date(2026, 12, 8) + timedelta(days=n * 5 % 14)).isoformat() for n in range(10_000)
)  # 8 to 21 December, as in study-v2
order_ids = iter(range(60000, 69999))
used_sentences = set()


def sentence(forms, value=None, context=True):
    for _ in range(1000):
        text = (rng.choice(CONTEXT) if context else "") + rng.choice(forms)
        text = text.format(value) if value else text
        text = text[0].upper() + text[1:]
        if text not in taken and text not in used_sentences:
            used_sentences.add(text)
            return text
    raise SystemExit("Ran out of distinct sentences")


def order(eta=True):
    return {
        "id": f"ORD-{next(order_ids)}",
        "item": next(items),
        "eta": next(dates) if eta else None,
    }


new = []
for n in range(30):
    for kind in ("eta_pair", "ambiguous", "resolved", "no_match", "timeout"):
        world: dict = {
            "group": f"x{len(new):03}",
            "customer": f"member{len(new):03}",
            "kind": kind,
        }
        if kind in ("eta_pair", "timeout"):
            world["orders"] = [order()]
            world["wordings"] = [[sentence(ABOUT_ITEM, world["orders"][0]["item"])]]
            if kind == "timeout":
                world["failing_tool"] = ("list_orders", "get_shipment")[n % 2]
        elif kind == "ambiguous":
            world["orders"] = [order(n % 3 > 0), order()]
            world["wordings"] = [[sentence(ABOUT_ORDER)]]
        elif kind == "resolved":
            world["orders"] = [order(), order(n % 5 > 0)]
            target = world["orders"][n % 2]
            world["target"] = target["id"]
            world["wordings"] = [
                [sentence(ABOUT_ORDER), sentence(CHOICE, target["item"], context=False)]
            ]
        else:
            world["orders"] = [order()] if n % 2 else []
            world["requested_item"] = MISSING[n]
            world["wordings"] = [[sentence(ABOUT_ITEM, MISSING[n])]]
        new.append(world)

assert not facts(new) & taken, facts(new) & taken
(DATA / "study-v3.json").write_text(
    json.dumps({"train": v2["train"] + new, "dev": v2["dev"]}, indent=1) + "\n"
)
