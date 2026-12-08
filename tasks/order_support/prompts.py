from .cases import cases, demonstration

VARIANTS = ("default", "explicit", "few_shot")
CLOCK = "Today is Monday, December 7, 2026 in Europe/Berlin."
POLICY = (
    "You answer delivery questions for the signed-in customer. Look up their orders before answering. "
    "If several orders fit, ask which one they mean before looking up a shipment. Use the user's follow-up to choose. "
    "Get the shipment for the matching order. State the shipment status and the carrier's estimate when available. "
    "An estimate is not a guarantee. When there is no estimate, say so. If no order matches or the lookup fails, "
    "explain what happened. Do not invent dates, order details or successful actions. Be brief."
)


def prefix(variant: str) -> list[dict]:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown prompt {variant}")
    system = CLOCK if variant == "default" else f"{CLOCK}\n{POLICY}"
    messages = [{"role": "system", "content": system}]
    if variant == "few_shot":
        for case in cases("demo"):
            messages.extend(demonstration(case))
    return messages
