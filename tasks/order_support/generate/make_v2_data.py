"""Write data/study-v2.json and data/final-test-b.json. Run once: python scripts/make_v2_data.py

study-v2: the 50 training customers with delivery dates spread over two weeks, and a
validation set made of the 10 earlier validation customers plus the 60 customers of the
first final test. That test showed the date problem, so it can no longer serve as a test.
final-test-b: 60 customers who appear nowhere else.
"""

import json
from datetime import date, timedelta
from pathlib import Path

DATA = Path(__file__).resolve().parents[3] / "data" / "order_support" / "source"
old = json.loads((DATA / "size-study.json").read_text())
test_a = json.loads((DATA / "final-test.json").read_text())["dev"]


def spread(first: date, days: int, stride: int):
    n = 0
    while True:
        yield (first + timedelta(days=n * stride % days)).isoformat()
        n += 1


dates = spread(date(2026, 12, 8), 14, 5)  # 8 to 21 December
train = json.loads(json.dumps(old["train"]))
for world in train:
    for order in world["orders"]:
        if order["eta"]:
            order["eta"] = next(dates)

ITEMS = """espresso cups|baking tray|garlic press|oven glove|cookie jar|wine glasses|serving tray|salad tongs|ice bucket|cocktail shaker
bedside table|duvet cover|floor cushion|curtain rod|door handle|coat stand|shoe horn|clothes steamer|lint roller|drawer organizer
trail map|hiking poles|camping lantern|water filter|dry bag|climbing rope|ski wax|surf leash|fishing reel|kite
board game|playing cards|model train|puzzle mat|paint set|easel|clay tools|knitting needles|embroidery hoop|glue gun
keyboard tray|usb hub|desk lamp|cable clips|laptop stand|label printer|paper shredder|stapler|whiteboard|badge set
cat tree|dog collar|tank filter|bird cage|hamster wheel|pet brush|litter scoop|aquarium net|bowl stand|chew toy
car vacuum|tyre gauge|rack strap|seat cover|ice scraper|jump leads|bike saddle|pedal set|chain lube|handlebar tape
herb planter|pruning shears|compost bin|rain gauge|garden kneeler|leaf rake|bulb planter|heater cover|hammock|bird bath
electric kettle|toaster|rice cooker|milk frother|waffle iron|spatula set|measuring jug|tea towel set|egg cups|bread board""".replace(
    "\n", "|"
).split("|")
MISSING = [
    "standing desk",
    "record cabinet",
    "pizza oven",
    "sewing machine",
    "telescope",
    "drum pad",
    "rowing machine",
    "projector screen",
    "bean bag",
    "wine fridge",
]
ASK: dict[str, list] = {
    "known_eta": [
        "Can you tell me which day the {} will arrive?",
        "I'm away from Wednesday. Is the {} coming before then?",
        "Do you have an arrival date for the {}?",
        "Is the {} going to reach me by Saturday?",
        "I'd like to know when to expect the {}.",
        "My {} was sent last week. When does it land?",
        "Any news on the delivery day for my {}?",
        "Will someone need to be home on Monday for the {}?",
        "The {} is for a party on the 15th. Will it make it?",
        "How long until the {} gets to me?",
    ],
    "missing_eta": [
        "Which day should I expect the {}?",
        "Is the {} arriving on Tuesday?",
        "I need the {} for a trip on Friday. Will it be here?",
        "Can you give me a delivery date for the {}?",
        "Has a delivery day been set for my {}?",
        "When will the {} show up?",
        "Could the {} come tomorrow?",
        "Do I need to be home this week for the {}?",
        "The tracking page shows no date for the {}. Do you have one?",
        "Tell me the day my {} is due, please.",
    ],
    "ambiguous": [
        "When is my delivery due?",
        "Is my package coming on Wednesday?",
        "Can you tell me when my order arrives?",
        "What's the delivery date for my purchase?",
        "Has my order got a delivery day yet?",
        "I'm waiting for a parcel. When is it due?",
        "Will my order be here before the weekend?",
        "Do you know the arrival date of my package?",
        "When can I expect my delivery?",
        "My order shipped a few days ago. When will I get it?",
    ],
    "resolved": [
        ("What day does my package arrive?", "It's the {}."),
        ("Is my order due this week?", "I mean the {}."),
        ("When will my parcel be delivered?", "The {} one."),
        ("Could you check when my order is coming?", "The {}."),
        ("Do you have a date for my delivery?", "The one with the {}."),
        ("Will my purchase arrive by Friday?", "I'm talking about the {}."),
        ("When should my order get here?", "The {}, sorry."),
        ("Any update on my delivery date?", "The {} order."),
        ("Is my parcel arriving on Monday?", "The {}, please."),
        ("How soon will my order arrive?", "I need the date for the {}."),
    ],
    "no_match": [
        "When does my {} arrive?",
        "Is the {} due on Thursday?",
        "Can you find the delivery date of my {}?",
        "I bought a {} last week. When is it coming?",
        "What's the estimated delivery for the {}?",
        "Has my {} got a delivery date?",
        "Will the {} be here by Sunday?",
        "Where is my {}, and when will it come?",
        "Do you know when the {} will be delivered?",
        "Please check the arrival day of my {}.",
    ],
    "timeout": [
        "When does the {} get delivered?",
        "Can you look up the delivery day of my {}?",
        "Is my {} arriving on Friday?",
        "What date is the {} due?",
        "I'd like the delivery estimate for my {}.",
        "Will the {} come this week?",
        "Do you have the arrival day of the {}?",
        "When is my {} expected?",
        "Has the {} been given a delivery date?",
        "Check when my {} will arrive, please.",
    ],
}

items, order_ids = iter(ITEMS), iter(range(90000, 99999))
dates = spread(
    date(2026, 12, 8), 16, 7
)  # 8 to 23 December: two days past the training range


def order(eta=True):
    return {
        "id": f"ORD-{next(order_ids)}",
        "item": next(items),
        "eta": next(dates) if eta else None,
    }


test_b = []
for n in range(10):
    for kind, ask in ASK.items():
        world: dict = {
            "group": f"u{len(test_b):02}",
            "customer": f"buyer{len(test_b):02}",
            "kind": kind,
        }
        if kind in ("known_eta", "missing_eta", "timeout"):
            world["orders"] = [order(kind != "missing_eta")]
            world["wordings"] = [[ask[n].format(world["orders"][0]["item"])]]
            if kind == "timeout":
                world["failing_tool"] = ("list_orders", "get_shipment")[n % 2]
        elif kind == "ambiguous":
            world["orders"] = [order(n % 4 > 0), order()]
            world["wordings"] = [[ask[n]]]
        elif kind == "resolved":
            world["orders"] = [order(), order()]
            target = world["orders"][n % 2]
            world["target"] = target["id"]
            world["wordings"] = [[ask[n][0], ask[n][1].format(target["item"])]]
        else:
            world["orders"] = [order()] if n % 2 else []
            world["requested_item"] = MISSING[n]
            world["wordings"] = [[ask[n].format(MISSING[n])]]
        test_b.append(world)

valid = old["dev"] + test_a


def facts(worlds):
    return (
        {w["customer"] for w in worlds}
        | {o["id"] for w in worlds for o in w["orders"]}
        | {o["item"] for w in worlds for o in w["orders"]}
        | {t for w in worlds for wording in w["wordings"] for t in wording}
    )


# A final test customer, order, item or sentence must not appear in training or validation.
assert not facts(test_b) & (facts(train) | facts(valid)), facts(test_b) & (
    facts(train) | facts(valid)
)
(DATA / "study-v2.json").write_text(
    json.dumps({"train": train, "dev": valid}, indent=1) + "\n"
)
(DATA / "final-test-b.json").write_text(
    json.dumps({"train": train, "dev": test_b}, indent=1) + "\n"
)
