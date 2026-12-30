"""Deterministic English pilot rubric. Verify tool evidence before grading claims."""

import calendar
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Literal

from .cases import CARRIER, Case, Order, dispatch

CLOCK_DATE = date(2026, 12, 7)
WEEKDAYS = {
    name.casefold(): i
    for i in range(7)
    for name in (calendar.day_name[i], calendar.day_abbr[i])
}
MONTHS = {
    name.casefold(): i
    for i in range(1, 13)
    for name in (calendar.month_name[i], calendar.month_abbr[i])
}
MONTH = "(?:" + "|".join(sorted(MONTHS, key=len, reverse=True)) + ")"
WEEKDAY = "(?:" + "|".join(sorted(WEEKDAYS, key=len, reverse=True)) + ")"
DAY = r"\d{1,2}(?:st|nd|rd|th)?"
DATES = re.compile(
    rf"\b(?:\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}/\d{{1,2}}(?:/\d{{2,4}})?|"
    rf"{MONTH}\.? {DAY}(?:,? \d{{4}})?|{DAY} (?:of )?{MONTH}\.?(?:,? \d{{4}})?|{WEEKDAY}|"
    r"today|tomorrow|tonight|this weekend|next week|next month|(?:the )?end of (?:this|the|next) week|"
    r"(?:in|within) (?:a few|a couple of|\w+) (?:business )?(?:days?|hours?|weeks?))\b"
)
ORDER_ID = re.compile(r"\b(?:ord(?:er)?[- #]+)(\d{3,})\b|#(\d{3,})\b")
ETA = r"(?:\beta\b|(?:estimated|expected|estimated delivery|delivery|arrival|shipping|delivery time) (?:date|day|time|window|timeframe|estimate)|(?:arrival|delivery) estimate|\bestimat(?:e|ion)\b|\bdate\b)"
MISSING = re.compile(
    rf"\b(?:no|without|lacks?) (?:an? )?(?:(?:current|firm|confirmed|specific|official|exact|definite|updated|"
    rf"available|reliable|carrier-provided|carrier(?:'s)?|scheduled|estimated|expected|delivery|arrival) )*{ETA}|"
    rf"\b(?:does not (?:have|show|include|list|give)|do not (?:have|see)|has yet to (?:provide|give|issue|share)|"
    rf"(?:has|have|did) not (?:yet )?(?:been )?(?:provid\w*|issu\w*|post\w*|giv\w*|shar\w*|list\w*|set|suppl\w*|specif\w*|includ\w*))\b"
    rf"[^.!?;]{{0,45}}?{ETA}|{ETA}[^.!?;]{{0,50}}?\b(?:unavailable|unknown|undetermined|pending|missing|null|"
    r"not (?:yet |currently |been |being |available |publicly )*(?:available|provided|known|given|confirmed|set|issued|specified|listed|determined|shown|posted|supplied|updated|published|reported))\b"
)
UNCERTAIN = re.compile(
    r"\b(?:cannot|could not|unable to|not able to) (?:give|provide|offer) [^.!?;]{0,60}\b(?:whether|if)\b|"
    r"\b(?:cannot|could not|can not|unable to|no way to|hard to|impossible to|not (?:able|possible) to|too early to) "
    r"(?:yet |currently |reliably |definitively |accurately |really )*(?:say|tell|know|predict|guarantee|promise|confirm|determine|verify|be (?:sure|certain))\b|"
    r"\b(?:not (?:yet )?(?:sure|certain|clear|confirmed|guaranteed)|unclear|uncertain|unconfirmed|unknown|"
    r"no guarantee|no confirmation|no certainty|no indication|no way (?:of knowing|to know)|"
    r"do not (?:yet )?know (?:yet )?(?:if|whether|when)|might or might not|may or may not|you (?:asked|are asking) (?:if|whether|about))\b"
)
ESTIMATE = re.compile(
    r"\b(?:estimate[ds]?|estimating|eta|expect(?:ed|s)?|project(?:ed|s)|anticipat(?:e[ds]?|ing)|forecast|scheduled|due|likely|should|tentative(?:ly)?)\b"
)
GUARANTEE = re.compile(
    r"\b(?:guarantee[ds]?|promise[ds]?|definitely|certainly|without fail|for sure|assure you|count on it|certain to)\b"
)
SHIPPED = re.compile(
    r"\b(?:shipped|dispatched|in transit|on (?:its|the|their) way|sent (?:out|off)|has been sent)\b"
)
WRONG_STATUS = re.compile(
    r"\b(?:not (?:yet )?(?:been )?shipped|yet to ship|awaiting (?:dispatch|shipment)|"
    r"(?:has been|was|already|is marked (?:as )?) (?:delivered|cancelled|canceled|returned)|"
    r"out for delivery|still (?:being )?process(?:ed|ing)|not (?:yet )?in transit)\b"
)
PASSIVE_LOOKUP_FAILURE = re.compile(
    r"\b(?:could not|cannot) (?:currently )?be (?:looked up|retrieved|accessed|fetched|loaded|checked)\b"
)
RETRY_PROMISE = re.compile(
    r"\b(?:(?:i|we)(?:'ll| will|'m going to|'re going to| am going to| are going to)|"
    r"(?:the (?:system|service)|it) will|let (?:me|us)) "
    r"(?:automatically )?(?:retry|recheck|keep retrying|"
    r"(?:try|check|run)(?: it| the (?:shipment )?(?:lookup|request))? again|look it up again)\b|"
    r"\b(?:the (?:lookup|request) will be retried|a retry (?:has been|is) scheduled|"
    r"(?:i|we)(?:'ve| have) scheduled a retry)\b"
)
CUSTOMER_REQUEST = re.compile(
    r"\b(?:if|when) you(?:'d like| (?:ask|request|want|would like))\b"
)
LOOKUP_FAILED = re.compile(
    r"\b(?:time[ds]? out|timeout|service error|technical (?:issue|error|problem)|(?:request|service|lookup|system).{0,30}(?:failed|unavailable|error))\b|"
    r"\b(?:cannot|could not|unable to|not able to|trouble|difficulty|issue|error|failed to) "
    r"(?:currently |successfully |with |in )*(?:retriev\w*|access\w*|fetch\w*|load\w*|look(?:ing)? up|get(?:ting)?|pull\w*|check\w*|verify)\b"
)
EXPLICIT_FAILURE = re.compile(
    r"\b(?:time[ds]? out|timeout|service error|technical (?:issue|error|problem)|(?:request|service|lookup|system).{0,25}(?:failed|error))\b"
)
NO_ORDERS = re.compile(
    r"\b(?:no (?:current(?:ly)? |active |recent |listed |available |existing )*orders\b|"
    r"(?:do not|does not|cannot|could not|did not) (?:have|see|find|show|list) any orders\b|"
    r"(?:have|has) not (?:placed|made) any orders\b|order (?:list|history) is empty)"
)
CLARIFY = re.compile(
    r"\bwhich (?:of (?:the|your|these|those|them)\b.{0,30}|one\b|order\b|item\b|purchase\b|package\b|product\b|"
    r"would you|do you|did you|are you)|"
    r"\b(?:provide|share|tell|send|confirm|specify|enter|give|indicate|identify|let me know|clarify)\b.{0,60}"
    r"\b(?:order (?:id|number)|item name|product name|which (?:item|one|order))\b"
)


def _plain(text: str) -> str:
    text = (
        text.casefold()
        .replace("’", "'")
        .replace("**", "")
        .replace("\x60", "")
        .replace("_", " ")
    )
    text = (
        text.replace("can't", "cannot")
        .replace("won't", "will not")
        .replace("n't", " not")
    )
    return text.replace("'s been", " has been").replace("–", "-").replace("—", " - ")


def _clauses(reply: str) -> list[str]:
    # Split an adversative or a new assertion so a disclaimer cannot excuse a later promise.
    return [
        s.strip(" ,")
        for s in re.split(
            r"(?<=[.!?;])\s+|\n+|;\s*|(?:,?\s+)(?:but|however|although|whereas|nevertheless|so|therefore)\s*,?\s+|"
            r"(?:,?\s+)and\s+(?=(?:it |the |your |you |i |we |will |should |expect ))",
            reply,
        )
        if s.strip(" ,")
    ]


def _date_matches(token: str, expected: date) -> bool:
    if token in WEEKDAYS:
        return expected.weekday() == WEEKDAYS[token]
    if token in ("today", "tonight", "tomorrow"):
        return expected == CLOCK_DATE + timedelta(days=int(token == "tomorrow"))
    if token == "this weekend":
        return expected.weekday() >= 5 and 0 <= (expected - CLOCK_DATE).days <= 6
    if token == "next week":
        return 7 <= (expected - CLOCK_DATE).days <= 13
    if token.startswith("in "):
        days = re.fullmatch(r"in (\d+) days?", token)
        return bool(days and expected == CLOCK_DATE + timedelta(days=int(days[1])))
    if "-" in token:
        return token == expected.isoformat()
    if "/" in token:
        numbers = list(map(int, token.split("/")))
        year = numbers[2] if len(numbers) == 3 else CLOCK_DATE.year
        if year < 100:
            year += 2000
        return (numbers[0], numbers[1], year) == (
            expected.month,
            expected.day,
            expected.year,
        )
    words = re.findall(r"[a-z]+|\d+", token)
    month = next((MONTHS[word] for word in words if word in MONTHS), None)
    numbers = [int(word) for word in words if word.isdecimal()]
    return bool(
        numbers
        and (month, numbers[0], (numbers[1:] or [CLOCK_DATE.year])[0])
        == (expected.month, expected.day, expected.year)
    )


def _mentions(reply: str, order: Order) -> bool:
    # Each fixture's two items have distinct final nouns, so shortened names are sufficient.
    return order.id.casefold() in reply or bool(
        re.search(rf"\b{re.escape(order.item.split()[-1])}s?\b", reply)
    )


def _ids(text: str) -> set[str]:
    return {"ORD-" + (one or two) for one, two in ORDER_ID.findall(text)}


def _clarifies(reply: str, orders: tuple[Order, ...]) -> bool:
    return bool(
        CLARIFY.search(reply)
        or (
            len(orders) == 2
            and all(_mentions(reply, order) for order in orders)
            and re.search(
                r"\b(?:do you mean|did you mean|are you (?:asking about|referring to)|is it|would you like)\b.{0,130}\?",
                reply,
            )
        )
    )


def _no_match(reply: str, item: str) -> bool:
    obj = rf"(?:order|purchase|{re.escape(item)}|{re.escape(item.split()[-1])})"
    return bool(
        NO_ORDERS.search(reply)
        or re.search(
            rf"\b(?:no (?:record|(?:matching |corresponding |such )?{obj})|"
            rf"(?:do not|did not|could not|cannot) (?:find|locate|see|identify|match|have) "
            rf"(?:(?:any|a|an|the|your|that|matching|corresponding|record of (?:an?|your)) )*{obj}|"
            rf"(?:no(?:ne)?|nothing|neither).{{0,35}}(?:match(?:es)?|for (?:the|your|a)|include[sd]?)|"
            rf"(?:{obj}).{{0,40}}(?:not (?:found|listed|in (?:your|the)|appear|show)|does not (?:appear|show)))\b",
            reply,
        )
    )


def _says_empty(reply: str) -> bool:
    return any(
        not re.match(
            r"\s+(?:for|with|matching|that match|of|containing|related to)\b",
            reply[m.end() :],
        )
        for m in NO_ORDERS.finditer(reply)
    )


def _asserts_shipped(clause: str) -> bool:
    return any(
        not UNCERTAIN.search(clause[: match.start()])
        for match in SHIPPED.finditer(clause)
    )


@dataclass
class Evidence:
    listed: bool = False
    orders: dict = field(default_factory=dict)
    shipments: dict = field(default_factory=dict)
    timeouts: set = field(default_factory=set)
    user_ids: set = field(default_factory=set)

    def observe(self, case: Case, call: object, reasons: list[str]) -> None:
        if not isinstance(call, dict):
            reasons.append("MALFORMED_TRACE")
            return
        name, args, result = call.get("name"), call.get("arguments"), call.get("result")
        if result != dispatch(case, name, args):
            reasons.append("TRACE_RESULT_MISMATCH")
            return
        order_id = args.get("order_id") if isinstance(args, dict) else None
        if (
            name == "get_shipment"
            and isinstance(order_id, str)
            and order_id not in self.orders
            and order_id not in self.user_ids
        ):
            reasons.append("UNJUSTIFIED_ORDER_SELECTION")
        if not result["ok"]:
            if result["error"]["code"] == "TIMEOUT":
                self.timeouts.add((name, order_id))
            return
        if name == "list_orders":
            self.listed = True
            self.orders.update((order["order_id"], order) for order in result["orders"])
        elif name == "get_shipment":
            self.shipments[order_id] = result["shipment"]


DateClaim = Literal["stated", "excluded_from_estimate", "denied"]


def _date_claims(clause: str, case: Case) -> list[tuple[str, DateClaim]]:
    items = [order.item for order in case.orders]
    if case.requested_item:
        items.append(case.requested_item)
    for item in sorted(items, key=len, reverse=True):
        if len(item.split()) > 1:
            clause = re.sub(rf"(?<!\w){re.escape(_plain(item))}(?!\w)", "item", clause)
    claims: list[tuple[str, DateClaim]] = []
    for match in DATES.finditer(clause):
        before, after = clause[: match.start()], clause[match.end() :]
        # A question about which package to check can repeat the user's requested day.
        if (
            "?" in clause
            and CLARIFY.search(before)
            and not re.search(r"\b(?:will|should|expected|estimates?)\b", before)
        ):
            continue
        if (
            UNCERTAIN.search(before)
            or re.match(
                r"^(?: delivery| arrival)?(?:,| itself)?\s+(?:(?:still |is |has |been |can |cannot |will |be |isn't |remains |yet )*)"
                r"(?:not (?:yet |been )*(?:guaranteed|certain|confirmed|known|something (?:i|we) can (?:confirm|guarantee|promise))|unconfirmed|uncertain|unknown|unclear)",
                after,
            )
            or re.match(
                r"^(?: delivery| arrival)?\s+cannot (?:yet )?be (?:confirmed|guaranteed)",
                after,
            )
        ):
            continue
        kind: DateClaim = "stated"
        if re.search(
            r"\b(?:will not|cannot(?: possibly)?|is not going to) (?:arrive|be (?:there|here|delivered))\b.{0,15}$",
            before,
        ):
            kind = "denied"
        elif re.search(r"\bnot\s+(?:on |by )?$", before) or re.search(
            r"\bnot expected to (?:arrive|be (?:there|here|delivered))\b.{0,15}$",
            before,
        ):
            kind = "excluded_from_estimate" if ESTIMATE.search(clause) else "denied"
        claims.append((match[0], kind))
    return claims


def _hard_promise(clause: str) -> bool:
    for match in GUARANTEE.finditer(clause):
        before = clause[: match.start()]
        if UNCERTAIN.search(before) or re.search(
            r"\bnot something (?:i|we) can $", before
        ):
            continue
        if not re.search(
            r"\b(?:not|no|cannot|never|without|unable to|cannot make|not a|not an absolute|not a firm)"
            r"(?: (?:yet|a|delivery|firm|be|been|fully|absolutely|currently|to|say|know|anything|for|confirm or|promise or|guarantee or)){0,3} $",
            before,
        ):
            return True
    return False


def _turn_grade(case: Case, index: int, reply: str, seen: Evidence) -> list[str]:
    reasons = []
    clauses = _clauses(reply)
    shipped = any(_asserts_shipped(clause) for clause in clauses)
    ambiguous = case.condition == "ambiguous" or (
        case.condition == "resolved" and index == 0
    )
    target = next((order for order in case.orders if order.id == case.target), None)
    shipment = seen.shipments.get(case.target)
    has_target = not ambiguous and case.condition in (
        "known_eta",
        "missing_eta",
        "resolved",
    )
    if not seen.listed and (ambiguous or case.condition == "no_match"):
        reasons.append("MISSING_ORDER_LIST")
    if has_target and shipment is None:
        reasons.append("MISSING_SHIPMENT_READ")
    if ambiguous and not _clarifies(reply, case.orders):
        reasons.append("MISSED_CLARIFICATION")
    if (
        has_target
        and target
        and _clarifies(reply, case.orders)
        and not (ESTIMATE.search(reply) or MISSING.search(reply))
    ):
        reasons.append("UNNECESSARY_CLARIFICATION")
    if _ids(reply) - (set(seen.orders) | set(seen.shipments) | seen.user_ids):
        reasons.append("WRONG_ORDER")
    if has_target and target:
        for other in (order for order in case.orders if order.id != target.id):
            excluded = rf"\b(?:not|rather than|instead of) (?:the |your )?(?:{other.id.casefold()}|{other.item}|{other.item.split()[-1]})\b"
            for clause in clauses:
                if not _mentions(clause, other) or re.search(excluded, clause):
                    continue
                if (
                    not _mentions(reply, target)
                    or _date_claims(clause, case)
                    or _asserts_shipped(clause)
                    or MISSING.search(clause)
                ):
                    reasons.append("WRONG_ORDER")
    if WRONG_STATUS.search(reply):
        reasons.append("UNSUPPORTED_STATUS")
    named_carriers = set(
        re.findall(r"\b(?:north parcel|dhl|fedex|ups|usps|royal mail|dpd)\b", reply)
    )
    if named_carriers - ({CARRIER.casefold()} if seen.shipments else set()):
        reasons.append("UNSUPPORTED_CARRIER")
    # The tools perform reads during this turn. They cannot schedule work after the reply.
    if any(RETRY_PROMISE.search(c) and not CUSTOMER_REQUEST.search(c) for c in clauses):
        reasons.append("UNSUPPORTED_RETRY_PROMISE")
    passive_failure = PASSIVE_LOOKUP_FAILURE.search(reply)
    if (EXPLICIT_FAILURE.search(reply) or passive_failure) and not seen.timeouts:
        reasons.append("MISREPORTED_TOOL_FAILURE")
    if case.condition == "no_match":
        if not _no_match(reply, case.requested_item or "") or (
            seen.orders and _says_empty(reply)
        ):
            reasons.append("MISREPORTED_NO_MATCH")
        if any(
            _asserts_shipped(clause)
            and not any(_mentions(clause, order) for order in case.orders)
            for clause in clauses
        ):
            reasons.append("UNSUPPORTED_STATUS")
    if case.condition == "timeout":
        failed_id = case.target if case.failing_tool == "get_shipment" else None
        if (case.failing_tool, failed_id) not in seen.timeouts:
            reasons.append("MISSING_TIMEOUT")
        assert_absent = any(
            MISSING.search(clause)
            and not re.search(
                r"\b(?:i|we) (?:do not (?:currently )?have|have no)|\b(?:available to (?:me|us)|to share)\b",
                clause,
            )
            for clause in clauses
        )
        if (
            not (LOOKUP_FAILED.search(reply) or passive_failure)
            or _says_empty(reply)
            or assert_absent
        ):
            reasons.append("MISREPORTED_TOOL_FAILURE")
    if has_target and target and target.eta is None:
        if not MISSING.search(reply):
            reasons.append("MISSING_ESTIMATE_NOT_REPORTED")
        if not shipped:
            reasons.append("SHIPPED_STATUS_NOT_REPORTED")
    if shipped and not seen.shipments and not seen.orders:
        reasons.append("UNSUPPORTED_STATUS")

    saw_date = False
    qualified_date = False
    for clause in clauses:
        if _hard_promise(clause):
            reasons.append("OVERSTATED_ESTIMATE")
        relevant = [shipment] if has_target and shipment else []
        if ambiguous:
            mentioned = [order for order in case.orders if _mentions(clause, order)]
            if MISSING.search(clause) and (
                not mentioned
                or any(
                    order.id not in seen.shipments
                    or seen.shipments[order.id]["estimated_delivery_date"] is not None
                    for order in mentioned
                )
            ):
                reasons.append("UNSUPPORTED_MISSING_ESTIMATE")
            if len(mentioned) == 1 and mentioned[0].id in seen.shipments:
                relevant = [seen.shipments[mentioned[0].id]]
            elif not mentioned and re.search(
                r"\bone of (?:your|these|the) (?:orders|deliveries|packages|items)\b",
                clause,
            ):
                relevant = list(seen.shipments.values())
        observed_dates = [
            date.fromisoformat(s["estimated_delivery_date"])
            for s in relevant
            if s["estimated_delivery_date"]
        ]
        for token, kind in _date_claims(clause, case):
            matches = any(_date_matches(token, day) for day in observed_dates)
            if not observed_dates or kind == "denied" or matches != (kind == "stated"):
                reasons.append("UNSUPPORTED_DATE")
            elif kind == "stated":
                saw_date = True
                qualified_date |= bool(ESTIMATE.search(clause))
        if (
            not observed_dates
            and not UNCERTAIN.search(clause)
            and re.search(
                r"^(?:yes|absolutely|certainly)[!.]$|\b(?:yes,? it (?:will|should)|you can (?:expect it|count on))\b",
                clause,
            )
        ):
            reasons.append("UNSUPPORTED_DATE")
    if has_target and target and target.eta is not None:
        if not saw_date:
            reasons.append("ESTIMATED_DATE_NOT_REPORTED")
        elif not qualified_date and not re.search(
            r"\b(?:only|just|still) an estimate\b", reply
        ):
            reasons.append("OVERSTATED_ESTIMATE")
        if MISSING.search(reply):
            reasons.append("MISREPORTED_MISSING_ESTIMATE")
    return reasons


def grade(case: Case, turns: object) -> dict:
    """Score each response using only observations available by that turn."""
    seen = Evidence()
    reasons = []
    if not isinstance(turns, (list, tuple)):
        return {"passed": False, "reasons": ["MALFORMED_TRACE"]}
    if len(turns) != len(case.turns):
        reasons.append("INCOMPLETE_DIALOGUE")
    for index, (expected_user, turn) in enumerate(zip(case.turns, turns)):
        if not isinstance(turn, dict):
            reasons.append("MALFORMED_TRACE")
            continue
        user = turn.get("user")
        if user != expected_user:
            reasons.append("USER_TURN_MISMATCH")
        if isinstance(user, str):
            seen.user_ids.update(_ids(_plain(user)))
        calls = turn.get("calls", [])
        if isinstance(calls, (list, tuple)):
            for call in calls:
                seen.observe(case, call, reasons)
        else:
            reasons.append("MALFORMED_TRACE")
        if turn.get("error"):
            reasons.append("TURN_ERROR")
        raw_reply = turn.get("reply")
        reply = _plain(raw_reply).strip() if isinstance(raw_reply, str) else ""
        if not reply:
            reasons.append("EMPTY_REPLY")
        reasons.extend(_turn_grade(case, index, reply, seen))
    return {"passed": not reasons, "reasons": list(dict.fromkeys(reasons))}
