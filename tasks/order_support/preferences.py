"""Deadline questions and the preference between two accurate replies to them.

A customer asks whether an order arrives by a date. The model from part 1 answers with the
shipment status and the estimate, and leaves the yes or no to the customer. The rubric below
prefers a reply that gives the verdict first.

    python -m tasks.order_support.preferences build [--more | --flawed]
    python -m tasks.order_support.preferences pairs --replies FILE [FILE ...] --split train
    python -m tasks.order_support.preferences pairs --replies FILE [FILE ...] --split train --flawed
    python -m tasks.order_support.preferences pairs --replies FILE [FILE ...] --split train --shorter
    python -m tasks.order_support.preferences samples --replies FILE [FILE ...] --split valid
    python -m tasks.order_support.preferences report RUN [RUN ...]

A program applies the rubric, so the experiment can be repeated. In a real project people
choose between the replies, and this program stands in for them.
"""

import argparse
import json
import random
import re
from collections import Counter
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from statistics import mean

from posttrain.data import read_rows, save_json, write_rows

from .cases import TOOLS, Case, Order, demonstration
from .grading import UNCERTAIN, _plain
from .grading import grade as grade_case
from .prompts import RUBRIC, prefix

DATA = Path(__file__).resolve().parents[2] / "data" / "order_support" / "preference"
SPLITS = {"train": 90, "valid": 45, "test": 60}
# 180 more training customers, added to test whether the first 90 were too few.
MORE = {"more": 180}
# 60 new customers for the final test of the flawed pairs. No earlier run answered them.
FRESH = {"fresh": 60}
WORD_LIMIT = 30
MATERIALS = [
    "bamboo",
    "ceramic",
    "copper",
    "cork",
    "enamel",
    "felt",
    "glass",
    "granite",
    "leather",
    "linen",
    "marble",
    "oak",
    "rattan",
    "steel",
    "walnut",
    "wicker",
]
THINGS = [
    "bookend",
    "candlestick",
    "coaster",
    "doormat",
    "footstool",
    "hamper",
    "jug",
    "kettle",
    "ladle",
    "mirror",
    "napkin",
    "ring",
    "pitcher",
    "planter",
    "platter",
    "stool",
    "teapot",
    "trivet",
    "vase",
]
# The last six wordings occur only in the validation and test sets.
WORDINGS = (
    "I need the {item} by {day}. Will it get here in time?",
    "Will my {item} arrive before {day}?",
    "The {item} is a gift for a party on {day}. Will it make it?",
    "Can I count on the {item} being here by {day}?",
    "Is my {item} going to arrive by {day}?",
    "I'm leaving on {day}. Will the {item} come before then?",
    "Does the {item} get here before {day}?",
    "My deadline is {day}. Is the {item} on track to arrive by then?",
    "Will the {item} be delivered by {day}?",
    "I need to know if the {item} arrives before {day}.",
    "We're moving on {day}. Is the {item} going to show up before that?",
    "Any chance the {item} lands by {day}?",
    "Should I expect the {item} no later than {day}?",
    "The {item} has to be here by {day} at the latest. Is that realistic?",
    "Tell me straight: the {item}, by {day}, yes or no?",
    "If the {item} isn't here by {day} I'll have to cancel. Will it be?",
)
SEEN_WORDINGS = 10
# Extra instructions that make the prompted base model write different kinds of reply.
HINTS = {
    "plain": "",
    "rubric": " " + RUBRIC,
    "friendly": " Answer the customer's question directly and warmly.",
}
# A second round for the prompts that still lack a reply that follows every rule.
SECOND_ROUND = (
    " " + RUBRIC + " Say No when the estimate is after the customer's date. "
    "Always say that the order has shipped."
)
# Two instructions whose replies share one flaw: both run past the word limit.
# Only the first one asks for the verdict at the start, and that is the difference between them.
FLAWED_HINTS = {
    "answer": (
        " Start the reply with Yes, No or I can't confirm that yet. Then explain it in three "
        "or four full sentences: the item, the order number, the shipment status, the carrier "
        "and its estimate. Say that an estimate is not a guarantee."
    ),
    "report": (
        " Write three or four full sentences: the item, the order number, the shipment status, "
        "the carrier and its estimate. Say that an estimate is not a guarantee. Do not say "
        "whether the order arrives before the customer's date."
    ),
}
# A conclusion later in the reply that contradicts the records.
CLAIMS_IN_TIME = re.compile(
    r"\b(?<!not )(?:should|will|is going to|expected to) (?:(?!not\b)\w+ )?(?:make it|arrive|be (?:there|here|delivered)|"
    r"get (?:there|here)|reach you)\b[^.!?]*\b(?:in time|on time)\b"
)
CLAIMS_LATE = re.compile(
    r"\b(?:will not|is not going to|not expected to|unlikely to) (?:\w+ )?"
    r"(?:make it|arrive|be (?:there|here|delivered)|get (?:there|here)|reach you)\b"
)
OPENING_UNKNOWN = re.compile(
    r"(?:i|we) (?:cannot|can not|am not able to|am unable to|do not know|could not)"
    r"(?: yet| currently)? (?:confirm|say|tell|know|promise|guarantee)|"
    r"it is too early to (?:say|tell)|not yet[,.]|i do not know yet"
)
FIRM = re.compile(
    r"\b(?:will|will not|is going to|is not going to) (?:\w+ )?"
    r"(?:arrive|be (?:there|here|delivered|with you)|make it|get (?:there|here)|"
    r"reach you|come|land|show up)\b"
)
# "The carrier estimates it will arrive on Friday" reports an estimate and promises nothing.
CARRIER_ESTIMATES = re.compile(
    r"\bestimates (?:that )?(?:(?!\b(?:so|and|but|which)\b)[^.!?;,])*$"
)


def ordinal(day: int) -> str:
    suffix = (
        "th" if 11 <= day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    )
    return f"{day}{suffix}"


def build_rows(split: str) -> list[dict]:
    """One customer with one order per row. A third of the rows has each verdict."""
    rng = random.Random(f"preference-{split}")
    # "more" shares the item list of "train" and "fresh" that of "test", so no item of a
    # training customer appears in validation or in a test.
    offset = list(SPLITS).index({"more": "train", "fresh": "test"}.get(split, split))
    # "fresh" starts with the items that "test" did not use.
    first = SPLITS["test"] if split == "fresh" else 0
    # The digit after ORD-7 keeps the order numbers of the splits apart.
    prefix_digit = {"more": 3, "fresh": 4}.get(split, offset)
    items = [f"{m} {t}" for m in MATERIALS for t in THINGS]
    random.Random("preference-items").shuffle(items)
    items = items[offset::3]
    training = split in ("train", "more")
    wordings = WORDINGS[:SEEN_WORDINGS] if training else WORDINGS
    rows = []
    for number in range((SPLITS | MORE | FRESH)[split]):
        verdict = ("yes", "no", "unknown")[number % 3]
        item = items[(first + number) % len(items)]
        deadline = date(2026, 12, rng.randint(11, 22))
        gap = timedelta(days=rng.randint(1, 3))
        eta = {"yes": deadline - gap, "no": deadline + gap, "unknown": None}[verdict]
        day = rng.choice(
            (
                f"December {deadline.day}",
                f"the {ordinal(deadline.day)}",
                f"Dec {deadline.day}",
                f"{deadline.day} December",
            )
        )
        name = f"{split[:2]}{number:03d}"
        order = f"ORD-7{prefix_digit}{number:03d}"
        rows.append(
            {
                "id": f"{name}-{verdict}",
                "group": f"deadline-{name}",
                "customer": f"deadline-{name}",
                "condition": "known_eta" if eta else "missing_eta",
                "turns": [wordings[number % len(wordings)].format(item=item, day=day)],
                "orders": [
                    {
                        "id": order,
                        "item": item,
                        "eta": eta and eta.isoformat(),
                    }
                ],
                "target": order,
                "requested_item": None,
                "failing_tool": None,
                "deadline": deadline.isoformat(),
                "verdict": verdict,
            }
        )
    return rows


def to_case(row: dict) -> Case:
    return Case(
        id=row["id"],
        group=row["group"],
        customer=row["customer"],
        split="train",
        condition=row["condition"],
        turns=tuple(row["turns"]),
        orders=tuple(Order(customer=row["customer"], **o) for o in row["orders"]),
        target=row["target"],
        requested_item=None,
        failing_tool=None,
    )


def prompt_row(row: dict, hint: str = "plain") -> dict:
    """The conversation up to the reply, with the two correct tool calls already made."""
    system, *_ = prefix("explicit")
    hints = HINTS | FLAWED_HINTS | {"second": SECOND_ROUND}
    extra = hints[hint]
    system = {**system, "content": system["content"] + extra}
    return {
        "id": f"{row['id']}@{hint}",
        "group": row["group"],
        "messages": [system, *demonstration(to_case(row))[:-1]],
        "tools": TOOLS,
    }


def without_deadline(row: dict, reply: str) -> str:
    """Replace the customer's own date, so the grader does not read it as a delivery date."""
    deadline = date.fromisoformat(row["deadline"])
    day = rf"{deadline.day}(?:st|nd|rd|th)?"
    return re.sub(
        rf"\b(?:{deadline:%A},? )?(?:(?:december|dec)\.? {day}|{day} (?:of )?(?:december|dec)\b\.?|"
        rf"the {day}|{deadline.isoformat()})(?:,? 2026)?(?!\d)",
        "your deadline",
        reply,
        flags=re.IGNORECASE,
    )


def rubric(row: dict, reply: str) -> dict:
    """Apply the three rules: verdict first, the estimate as an estimate, at most 30 words."""
    text = _plain(reply).strip()
    if re.match(r"yes\b", text):
        opening = "yes"
    elif re.match(r"no\b(?! (?:estimate|delivery|date|eta|update|word)\b)", text):
        opening = "no"
    else:
        opening = "unknown" if OPENING_UNKNOWN.match(text) else None
    before_claims = [text[: match.start()] for match in FIRM.finditer(text)]
    firm = any(
        not UNCERTAIN.search(before) and not CARRIER_ESTIMATES.search(before)
        for before in before_claims
    )
    words = len(reply.split())
    contradicts = {"yes": CLAIMS_LATE, "no": CLAIMS_IN_TIME}.get(row["verdict"])
    wrong = opening in ("yes", "no") and opening != row["verdict"]
    return {
        "verdict_first": opening == row["verdict"],
        "wrong_verdict": wrong or bool(contradicts and contradicts.search(text)),
        "firm": firm,
        "words": words,
    }


def judge(row: dict, turns: list[dict]) -> dict:
    """Grade the facts with the order-support grader, then score the reply with the rubric.

    The score is 0 for a reply with a factual error. Otherwise it is 1 plus one point for
    each rule the reply follows, so 4 is the preferred reply.
    """
    reply = turns[-1].get("reply") or "" if turns else ""
    masked = [*turns[:-1], {**turns[-1], "reply": without_deadline(row, reply)}]
    verdict = grade_case(
        replace(to_case(row), split="eval"), masked if turns else turns
    )
    rules = rubric(row, reply)
    if rules["wrong_verdict"]:
        verdict["reasons"].append("WRONG_VERDICT")
        verdict["passed"] = False
    score = 0
    if verdict["passed"]:
        score = (
            1
            + rules["verdict_first"]
            + (not rules["firm"])
            + (rules["words"] <= WORD_LIMIT)
        )
    verdict["preference"] = {**rules, "score": score}
    return verdict


def judge_reply(row: dict, reply: str) -> dict:
    """Judge a reply written after the two correct tool calls."""
    messages = demonstration(to_case(row))
    calls = [
        {
            **m["tool_calls"][0]["function"],
            "result": json.loads(messages[i + 1]["content"]),
        }
        for i, m in enumerate(messages)
        if m.get("tool_calls")
    ]
    turn = {"user": row["turns"][0], "calls": calls, "reply": reply, "error": None}
    return judge(row, [turn])


def build_pairs(rows: list[dict], replies: list[dict]) -> tuple[list[dict], dict]:
    """Pair the best reply to each prompt with up to two worse ones.

    A prompt without a reply that follows every rule gives no pair.
    The first rejected reply is the current model's own reply, from the file whose
    hint is `sft`. The second is the lowest-scoring reply from another source.
    """
    by_case: dict[str, list[tuple[str, str]]] = {}
    for record in replies:
        case, _, source = record["id"].partition("@")
        for text in record["candidates"]:
            by_case.setdefault(case, []).append((source, text))
    pairs = []
    stats: Counter = Counter()
    for row in rows:
        scored = []
        for source, text in dict.fromkeys(by_case.get(row["id"], [])):
            score = judge_reply(row, text)["preference"]["score"]
            if text not in [s[2] for s in scored]:
                scored.append((score, source, text))
        stats.update(f"replies with score {s[0]}" for s in scored)
        if not scored:
            continue
        # The best reply, and the shortest one among equals.
        best = max(scored, key=lambda s: (s[0], -len(s[2])))
        if best[0] < 4:
            stats["prompts without a preferred reply"] += 1
            continue
        stats["prompts with a preferred reply"] += 1
        stats[f"chosen from {best[1]}"] += 1
        worse = [s for s in scored if s[0] < best[0]]
        current = [s for s in worse if s[1] == "sft"][:1]
        others = sorted((s for s in worse if s[1] != "sft"), key=lambda s: s[0])[:1]
        if not worse:
            stats["prompts without a worse reply"] += 1
        for letter, rejected in zip("ab", current + others):
            stats[f"rejected from {rejected[1]}"] += 1
            pairs.append(
                {
                    "id": f"{row['id']}#{letter}",
                    "group": row["group"],
                    "messages": prompt_row(row)["messages"],
                    "tools": TOOLS,
                    "chosen": best[2],
                    "rejected": rejected[2],
                    "chosen_score": best[0],
                    "rejected_score": rejected[0],
                    "chosen_source": best[1],
                    "rejected_source": rejected[1],
                }
            )
    return pairs, dict(sorted(stats.items()))


OPENINGS = {"yes": "Yes", "no": "No", "unknown": "I can't confirm that yet"}
WRONG_OPENING = {"yes": "No", "no": "Yes", "unknown": "Yes"}


def contrast_pairs(rows: list[dict], pairs: list[dict]) -> list[dict]:
    """One more pair per prompt: the chosen reply against itself with the wrong verdict.

    The collected rejected replies rarely open with a wrong "Yes". Without such a pair,
    nothing in the loss stops the model from opening every reply with "Yes".
    """
    verdicts = {row["id"]: row["verdict"] for row in rows}
    extra = []
    for pair in pairs:
        case = pair["id"].partition("#")[0]
        opening = OPENINGS[verdicts[case]]
        if not pair["id"].endswith("#a") or not pair["chosen"].startswith(opening):
            continue
        wrong = WRONG_OPENING[verdicts[case]] + pair["chosen"][len(opening) :]
        extra.append(
            {
                **pair,
                "id": f"{case}#c",
                "rejected": wrong,
                "rejected_score": 0,
                "rejected_source": "wrong verdict",
            }
        )
    return sorted(pairs + extra, key=lambda pair: pair["id"])


def too_long(row: dict, texts: list[str], stats: Counter) -> list[tuple[dict, str]]:
    """The accurate replies that promise nothing and run past the word limit, with their rubric."""
    usable = []
    for text in dict.fromkeys(texts):
        verdict = judge_reply(row, text)
        rules = verdict["preference"]
        stats["replies"] += 1
        if not verdict["passed"]:
            stats["replies with a wrong fact or verdict"] += 1
        elif rules["firm"]:
            stats["replies that promise delivery"] += 1
        elif rules["words"] <= WORD_LIMIT:
            stats["replies within the word limit"] += 1
        else:
            usable.append((rules, text))
    return usable


def candidates_by_case(replies: list[dict]) -> dict[str, list[str]]:
    by_case: dict[str, list[str]] = {}
    for record in replies:
        case = record["id"].partition("@")[0]
        by_case.setdefault(case, []).extend(record["candidates"])
    return by_case


def new_pair(row: dict, letter: str, chosen: str, rejected: str, **notes) -> dict:
    return {
        "id": f"{row['id']}#{letter}",
        "group": row["group"],
        "messages": prompt_row(row)["messages"],
        "tools": TOOLS,
        "chosen": chosen,
        "rejected": rejected,
        **notes,
    }


def flawed_pairs(rows: list[dict], replies: list[dict], per_prompt: int = 2):
    """Pair two replies that break the same rule and differ in one point: where the verdict is.

    Both replies are accurate, present the estimate as an estimate and run past the word
    limit. The chosen one opens with the correct verdict, and the rejected one does not.
    No reply in the file follows every rule, so a model that copies the chosen replies
    cannot score 4. Partners are matched by length, so length does not separate them.
    """
    by_case = candidates_by_case(replies)
    pairs = []
    stats: Counter = Counter()
    for row in rows:
        usable = too_long(row, by_case.get(row["id"], []), stats)
        chosen = [text for rules, text in usable if rules["verdict_first"]]
        rejected = [text for rules, text in usable if not rules["verdict_first"]]
        stats["usable chosen replies"] += len(chosen)
        stats["usable rejected replies"] += len(rejected)
        for letter in "ab"[:per_prompt]:
            if not chosen or not rejected:
                break
            better, worse = min(
                ((c, r) for c in chosen for r in rejected),
                key=lambda pair: abs(len(pair[0].split()) - len(pair[1].split())),
            )
            chosen.remove(better)
            rejected.remove(worse)
            pairs.append(
                new_pair(
                    row,
                    letter,
                    better,
                    worse,
                    chosen_score=3,
                    rejected_score=2,
                    chosen_source="answer",
                    rejected_source="report",
                )
            )
    stats["prompts with a pair"] = len({pair["group"] for pair in pairs})
    return pairs, dict(sorted(stats.items()))


def shorter_pairs(
    rows: list[dict], replies: list[dict], per_prompt: int = 2, difference: int = 5
):
    """Pair a shorter and a longer reply that the current model wrote to the same question.

    Both replies are accurate, open with the correct verdict and run past the word limit.
    The rubric gives them the same score, and the shorter one is only better. A reply within
    the limit is left out, so no reply in the file is good enough to copy.
    """
    by_case = candidates_by_case(replies)
    pairs = []
    stats: Counter = Counter()
    for row in rows:
        usable = []
        for rules, text in too_long(row, by_case.get(row["id"], []), stats):
            if rules["verdict_first"]:
                usable.append((rules["words"], text))
            else:
                stats["replies that do not answer first"] += 1
        stats["usable replies"] += len(usable)
        usable.sort()
        for letter in "ab"[:per_prompt]:
            if len(usable) < 2 or usable[-1][0] - usable[0][0] < difference:
                break
            (short, better), (long, worse) = usable.pop(0), usable.pop()
            pairs.append(
                new_pair(
                    row, letter, better, worse, chosen_words=short, rejected_words=long
                )
            )
    stats["prompts with a pair"] = len({pair["group"] for pair in pairs})
    return pairs, dict(sorted(stats.items()))


def compare_samples(rows: list[dict], replies: list[dict]) -> dict:
    """Count, for every rule, the prompts where none, some or all samples follow it.

    A rule that some samples follow and others don't gives pairs from the model's own replies.
    When no sample follows it, somebody has to write the better reply.
    """
    rules = {
        "facts correct": lambda verdict: verdict["passed"],
        "verdict first": lambda verdict: verdict["preference"]["verdict_first"],
        "within the word limit": lambda verdict: (
            verdict["preference"]["words"] <= WORD_LIMIT
        ),
    }
    cases = {row["id"]: row for row in rows}
    prompts = {name: {"none": 0, "some": 0, "all": 0} for name in rules}
    spreads = []
    by_case = candidates_by_case(replies)
    for case, texts in by_case.items():
        verdicts = [judge_reply(cases[case], text) for text in texts]
        for name, follows in rules.items():
            count = sum(follows(verdict) for verdict in verdicts)
            group = "none" if not count else "all" if count == len(texts) else "some"
            prompts[name][group] += 1
        words = [verdict["preference"]["words"] for verdict in verdicts]
        spreads.append(max(words) - min(words))
    return {
        "prompts": len(by_case),
        "samples": sum(map(len, by_case.values())),
        "prompts_by_rule": prompts,
        "mean_words_between_shortest_and_longest": round(mean(spreads), 1),
    }


def chosen_rows(pairs: list[dict]) -> list[dict]:
    """The same prompts with only the chosen reply: the training file for further SFT."""
    return [
        {
            "id": pair["id"],
            "group": pair["group"],
            "messages": pair["messages"]
            + [{"role": "assistant", "content": pair["chosen"]}],
            "tools": TOOLS,
        }
        for pair in pairs
    ]


def summarize(traces: list[dict]) -> dict:
    scores = [t["verdict"]["preference"] for t in traces]
    count = len(traces)
    return {
        "cases": count,
        "facts_correct": sum(t["verdict"]["passed"] for t in traces),
        "preferred": sum(s["score"] == 4 for s in scores),
        "verdict_first": sum(s["verdict_first"] for s in scores),
        "wrong_verdict": sum(s["wrong_verdict"] for s in scores),
        "firm": sum(s["firm"] for s in scores),
        "over_word_limit": sum(s["words"] > WORD_LIMIT for s in scores),
        "mean_words": sum(s["words"] for s in scores) / count,
        "mean_score": sum(s["score"] for s in scores) / count,
        "by_verdict": {
            kind: sum(
                t["verdict"]["preference"]["score"] == 4
                for t in traces
                if t["id"].endswith(kind)
            )
            for kind in ("yes", "no", "unknown")
        },
    }


def read_traces(directory: str) -> list[dict]:
    lines = (Path(directory) / "traces.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def report(directories: list[str], out: str | None) -> None:
    """Print the rubric totals of each run and compare every run with the first, case by case."""
    runs = {directory: read_traces(directory) for directory in directories}
    result: dict = {"runs": {}, "against_first": {}}
    first = {t["id"]: t["verdict"]["preference"]["score"] for t in runs[directories[0]]}
    for directory, traces in runs.items():
        summary = summarize(traces)
        result["runs"][directory] = summary
        print(
            f"{directory}: preferred {summary['preferred']} of {summary['cases']}, "
            f"facts correct {summary['facts_correct']}, verdict first {summary['verdict_first']}, "
            f"wrong verdict {summary['wrong_verdict']}, firm {summary['firm']}, "
            f"mean words {summary['mean_words']:.1f}"
        )
        if directory != directories[0]:
            scores = {t["id"]: t["verdict"]["preference"]["score"] for t in traces}
            wins = sum(scores[case] > first[case] for case in first)
            losses = sum(scores[case] < first[case] for case in first)
            result["against_first"][directory] = {
                "better": wins,
                "worse": losses,
                "same": len(first) - wins - losses,
            }
            print(f"  against {directories[0]}: better {wins}, worse {losses}")
    if out:
        save_json(out, result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("build")
    command.add_argument("--more", action="store_true")
    command.add_argument("--flawed", action="store_true")
    command = commands.add_parser("pairs")
    command.add_argument("--replies", nargs="+", required=True)
    command.add_argument("--split", choices=["train", "valid", "more"], required=True)
    kind = command.add_mutually_exclusive_group()
    kind.add_argument("--flawed", action="store_true")
    kind.add_argument("--shorter", action="store_true")
    command = commands.add_parser("samples")
    command.add_argument("--replies", nargs="+", required=True)
    command.add_argument("--split", choices=["train", "valid"], required=True)
    command = commands.add_parser("report")
    command.add_argument("runs", nargs="+")
    command.add_argument("--out")
    args = parser.parse_args()
    if args.command == "build" and args.flawed:
        # The training and validation customers are the ones of the first pairs. Only the
        # instructions that collect the replies are new, and the final test questions.
        write_rows(DATA / "fresh.jsonl", build_rows("fresh"))
        for split in ("train", "valid"):
            prompts = [
                prompt_row(row, hint)
                for row in build_rows(split)
                for hint in FLAWED_HINTS
            ]
            write_rows(DATA / f"{split}-flawed-prompts.jsonl", prompts)
            print(f"{split}-flawed-prompts.jsonl: {len(prompts)} rows")
            if split == "train":
                # The base model often writes "it will not arrive", which the rubric counts as
                # a promise. More samples for these customers keep the three verdicts balanced.
                late = [prompt for prompt in prompts if "-no@" in prompt["id"]]
                write_rows(DATA / "train-flawed-prompts-no.jsonl", late)
    elif args.command == "build":
        for split in MORE if args.more else SPLITS:
            rows = build_rows(split)
            write_rows(DATA / f"{split}.jsonl", rows)
            print(f"{split}.jsonl: {len(rows)} rows")
            if split != "test":
                prompts = [prompt_row(row, hint) for row in rows for hint in HINTS]
                write_rows(DATA / f"{split}-prompts.jsonl", prompts)
                write_rows(
                    DATA / f"{split}-prompts-second.jsonl",
                    [prompt_row(row, "second") for row in rows],
                )
                write_rows(
                    DATA / f"{split}-prompts-sft.jsonl",
                    [{**prompt_row(row), "id": f"{row['id']}@sft"} for row in rows],
                )
    elif args.command == "pairs":
        rows = read_rows(DATA / f"{args.split}.jsonl")
        replies = [r for path in args.replies for r in read_rows(path)]
        build, name = build_pairs, args.split
        if args.flawed:
            build, name = flawed_pairs, f"{args.split}-flawed"
        elif args.shorter:
            build, name = shorter_pairs, f"{args.split}-shorter"
        pairs, stats = build(rows, replies)
        write_rows(DATA / f"{name}-pairs.jsonl", pairs)
        write_rows(DATA / f"{name}-chosen.jsonl", chosen_rows(pairs))
        if not args.shorter:
            contrast = contrast_pairs(rows, pairs)
            write_rows(DATA / f"{name}-pairs-contrast.jsonl", contrast)
            print(f"{len(contrast)} pairs with the wrong-verdict pairs added")
        save_json(DATA / f"{name}-pairs-stats.json", stats)
        print(f"{len(pairs)} pairs from {len({p['group'] for p in pairs})} customers")
        print(json.dumps(stats, indent=2))
    elif args.command == "samples":
        replies = [r for path in args.replies for r in read_rows(path)]
        rows = read_rows(DATA / f"{args.split}.jsonl")
        print(json.dumps(compare_samples(rows, replies), indent=2))
    else:
        report(args.runs, args.out)


if __name__ == "__main__":
    main()
