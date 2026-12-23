from .cases import cases, demonstration

VARIANTS = (
    "default",
    "explicit",
    "few_shot",
    "rubric",
    "no_guarantee",
    "rubric_no_guarantee",
)
CLOCK = "Today is Monday, December 7, 2026 in Europe/Berlin."
POLICY = (
    "You answer delivery questions for the signed-in customer. Look up their orders before answering. "
    "If several orders fit, ask which one they mean before looking up a shipment. Use the user's follow-up to choose. "
    "Get the shipment for the matching order. State the shipment status and the carrier's estimate when available. "
    "An estimate is not a guarantee. When there is no estimate, say so. If no order matches or the lookup fails, "
    "explain what happened. Do not invent dates, order details or successful actions. Be brief."
)
# A model of part 2 repeats this line to the customers. The two variants that end in
# `no_guarantee` leave it out, and the one with the rubric also forbids the sentence.
GUARANTEE = "An estimate is not a guarantee. "
# The preference of part 2, written as an instruction. `preferences.py` scores replies by it.
RUBRIC = (
    "When the customer asks whether an order arrives by a date, start the reply with Yes, No or "
    "I can't confirm that yet. Then give the carrier's estimate as an estimate: do not say that "
    "the order will or will not arrive. Use at most 30 words."
)


def prefix(variant: str) -> list[dict]:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown prompt {variant}")
    policy = POLICY
    if variant.endswith("no_guarantee"):
        policy = policy.replace(GUARANTEE, "")
    system = CLOCK if variant == "default" else f"{CLOCK}\n{policy}"
    if variant.startswith("rubric"):
        system += " " + RUBRIC
    if variant == "rubric_no_guarantee":
        system += " Do not add that an estimate is not a guarantee."
    messages = [{"role": "system", "content": system}]
    if variant == "few_shot":
        for case in cases("demo"):
            messages.extend(demonstration(case))
    return messages
