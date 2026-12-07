"""Choose complete training scenarios for a rank or data-size comparison."""

import json
from collections import defaultdict
from dataclasses import replace
from datetime import date
from itertools import islice, zip_longest
from pathlib import Path

from .cases import Case, cases, expand_cases


def _read_split(pack: dict, split: str) -> list[Case]:
    worlds = pack[split]
    if not isinstance(worlds, list) or not worlds:
        raise ValueError(f"{split} must contain at least one scenario")
    kinds = {
        "eta_pair",
        "known_eta",
        "missing_eta",
        "ambiguous",
        "resolved",
        "no_match",
        "timeout",
    }
    groups: set[str] = set()
    customers: set[str] = set()
    orders: set[str] = set()
    for world in worlds:
        if not isinstance(world, dict):
            raise TypeError(f"Expected a scenario object in {split}")
        group, customer, kind = (
            world.get(key) for key in ("group", "customer", "kind")
        )
        if (
            not isinstance(group, str)
            or not group.strip()
            or not isinstance(customer, str)
            or not customer.strip()
            or not isinstance(kind, str)
        ):
            raise ValueError(f"Each {split} scenario needs a group, customer and kind")
        if group in groups or customer in customers or kind not in kinds:
            raise ValueError(
                f"{split}/{group}: repeat group or customer, or unknown kind"
            )
        groups.add(group)
        customers.add(customer)
        turns = 2 if kind == "resolved" else 1
        wordings = world.get("wordings")
        if (
            not isinstance(wordings, list)
            or not wordings
            or not all(
                isinstance(w, list)
                and len(w) == turns
                and all(isinstance(t, str) and t.strip() for t in w)
                for w in wordings
            )
        ):
            raise ValueError(
                f"{split}/{group}: each wording must contain {turns} customer turn(s)"
            )
        records = world.get("orders")
        if not isinstance(records, list):
            raise TypeError(f"{split}/{group}: expected an order list")
        for order in records:
            if not isinstance(order, dict) or set(order) != {"id", "item", "eta"}:
                raise ValueError(f"{split}/{group}: each order needs id, item and eta")
            if not all(
                isinstance(order[k], str) and order[k].strip() for k in ("id", "item")
            ):
                raise ValueError(
                    f"{split}/{group}: each order needs an ID and item name"
                )
            if order["id"] in orders:
                raise ValueError(f"{split}/{group}: repeated order ID {order['id']}")
            orders.add(order["id"])
            eta = order["eta"]
            if eta is not None and (
                not isinstance(eta, str) or date.fromisoformat(eta).isoformat() != eta
            ):
                raise ValueError(
                    f"{split}/{group}: eta must be null or a YYYY-MM-DD date"
                )
        if kind in {"ambiguous", "resolved"} and len(records) != 2:
            raise ValueError(f"{split}/{group}: expected two plausible orders")
        if kind in {"eta_pair", "known_eta", "missing_eta"} and (
            len(records) != 1 or (records[0]["eta"] is None) != (kind == "missing_eta")
        ):
            raise ValueError(f"{split}/{group}: order and eta do not match {kind}")
        if kind == "no_match":
            item = world.get("requested_item")
            if (
                not isinstance(item, str)
                or not item.strip()
                or any(
                    item.casefold() == record["item"].casefold() for record in records
                )
            ):
                raise ValueError(
                    f"{split}/{group}: the requested item must be missing from the order list"
                )
        failed = world.get("failing_tool")
        if (kind == "timeout" and failed not in ("list_orders", "get_shipment")) or (
            kind != "timeout" and failed is not None
        ):
            raise ValueError(f"{split}/{group}: failing_tool must describe a timeout")
        target = world.get("target", records[0]["id"] if len(records) == 1 else None)
        if (
            kind in {"eta_pair", "known_eta", "missing_eta", "resolved"}
            or failed == "get_shipment"
        ) and target not in {o["id"] for o in records}:
            raise ValueError(
                f"{split}/{group}: target must identify an order in this scenario"
            )
    expanded = expand_cases(split, worlds)
    if len({case.id for case in expanded}) != len(expanded):
        raise ValueError(f"{split}: generated case IDs must be unique")
    return expanded


def _identifiers(rows: list[Case]) -> tuple[set[str], set[str], set[str], set[str]]:
    return (
        {c.id for c in rows},
        {c.group for c in rows},
        {c.customer for c in rows},
        {order.id for c in rows for order in c.orders},
    )


def study_cohorts(
    group_limit: int | None, data_path: Path | None
) -> tuple[list[Case], list[Case]]:
    """Keep ETA twins and paraphrases together. Each larger subset includes the smaller one."""
    if data_path is None:
        train, dev = cases("train"), cases("dev")
    else:
        pack = json.loads(data_path.read_text(encoding="utf-8"))
        if (
            not isinstance(pack, dict)
            or not {"train", "dev"} <= pack.keys()
            or pack.keys() - {"train", "dev", "reference_replies"}
        ):
            raise ValueError(
                "Study data needs train and dev only, with optional reference_replies"
            )
        train, dev = _read_split(pack, "train"), _read_split(pack, "dev")
        for field in zip(
            _identifiers(train),
            _identifiers(dev),
            _identifiers(cases("demo")),
            strict=True,
        ):
            if any(field[i] & field[j] for i, j in ((0, 1), (0, 2), (1, 2))):
                raise ValueError(
                    "Training, development and prompt demonstrations must use disjoint case, group, customer and order IDs"
                )
        refs = pack.get("reference_replies", {})
        ids = {c.id for c in train}
        if not isinstance(refs, dict) or refs.keys() - ids:
            raise ValueError("Reference replies may name only training cases")
        for i, case in enumerate(train):
            if case.id in refs:
                replies = refs[case.id]
                if (
                    not isinstance(replies, list)
                    or len(replies) != len(case.turns)
                    or not all(isinstance(s, str) and s.strip() for s in replies)
                ):
                    raise ValueError(
                        f"{case.id}: supply one nonempty reference reply per customer turn"
                    )
                train[i] = replace(case, reference_replies=tuple(replies))

    kinds: dict[str, set[str]] = defaultdict(set)
    for case in train:
        kinds[case.group].add(case.condition)
    if group_limit is None:
        return train, dev
    if not 1 <= group_limit <= len(kinds):
        raise ValueError(f"Choose between 1 and {len(kinds)} training groups")
    # Interleave scenario kinds in a fixed order so larger budgets retain coverage.
    by_kind: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for group in sorted(kinds):
        by_kind[tuple(sorted(kinds[group]))].append(group)
    interleaved = zip_longest(*(by_kind[kind] for kind in sorted(by_kind)))
    selected = set(
        islice(
            (g for batch in interleaved for g in batch if g is not None), group_limit
        )
    )
    return [case for case in train if case.group in selected], dev
