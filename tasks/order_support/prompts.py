from pathlib import Path

from posttrain.data import read_rows

from .cases import cases, demonstration

VARIANTS = (
    "default",
    "explicit",
    "few_shot",
    "rubric",
    "no_guarantee",
    "rubric_no_guarantee",
    "clear_rules",
    "clear_rules_examples",
)
CLOCK = "Today is Monday, December 7, 2026 in Europe/Berlin."
POLICY = (
    "You answer delivery questions for the signed-in customer. Look up their orders before answering. "
    "If several orders fit, ask which one they mean before looking up a shipment. Use the user's follow-up to choose. "
    "Get the shipment for the matching order. State the shipment status and the carrier's estimate when available. "
    "An estimate is not a guarantee. When there is no estimate, say so. If no order matches or the lookup fails, "
    "explain what happened. Do not invent dates, order details or successful actions. Be brief."
)
# A model of part 2 repeats this line to the customers. The variants with `no_guarantee` or
# `clear_rules` leave it out, and all of them except `no_guarantee` also forbid the sentence.
GUARANTEE = "An estimate is not a guarantee. "
# The preference of part 2, written as an instruction. `preferences.py` scores replies by it.
RUBRIC = (
    "When the customer asks whether an order arrives by a date, start the reply with Yes, No or "
    "I can't confirm that yet. Then give the carrier's estimate as an estimate: do not say that "
    "the order will or will not arrive. Use at most 30 words."
)
# The same preference with the parts that RUBRIC leaves open: when each opening applies, and
# what a reply without an estimate has to say.
CLEAR_RULES = (
    "When the customer asks whether an order arrives by a date, compare the carrier's estimate "
    "with that date and start the reply with the answer. Say Yes if the estimate is before the "
    "customer's date, No if it is after it, and I can't confirm that yet if there is no estimate. "
    "Then give the carrier's date as an estimate. If there is none, say so, and say that the order "
    "has shipped. Do not say that the order will or will not arrive, and do not add that an "
    "estimate is not a guarantee. Use at most 30 words."
)
# The first training customer with each answer. Their chosen replies follow every rule.
EXAMPLES = ("tr000-yes#a", "tr001-no#a", "tr002-unknown#a")
CHOSEN = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "order_support"
    / "preference"
    / "train-chosen.jsonl"
)


def prefix(variant: str) -> list[dict]:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown prompt {variant}")
    policy = POLICY
    if variant.endswith("no_guarantee") or variant.startswith("clear_rules"):
        policy = policy.replace(GUARANTEE, "")
    system = CLOCK if variant == "default" else f"{CLOCK}\n{policy}"
    if variant.startswith("rubric"):
        system += " " + RUBRIC
    if variant == "rubric_no_guarantee":
        system += " Do not add that an estimate is not a guarantee."
    if variant.startswith("clear_rules"):
        system += " " + CLEAR_RULES
    messages = [{"role": "system", "content": system}]
    if variant == "few_shot":
        for case in cases("demo"):
            messages.extend(demonstration(case))
    if variant == "clear_rules_examples":
        rows = {row["id"]: row["messages"] for row in read_rows(CHOSEN)}
        for name in EXAMPLES:
            # Without the row's own system message.
            messages.extend(rows[name][1:])
    return messages
