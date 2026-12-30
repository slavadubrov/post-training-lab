import json
import unittest
from collections import Counter
from dataclasses import replace

from posttrain.data import read_rows
from tasks.order_support.cases import TOOLS, cases, demonstration, dispatch
from tasks.order_support.preferences import DATA, judge_reply
from tasks.order_support.prompts import EXAMPLES, prefix


class FixtureTests(unittest.TestCase):
    def test_splits_own_distinct_roots_customers_and_orders(self):
        sizes = {
            "train": (12, 5),
            "demo": (2, 2),
            "dev": (6, 5),
            "test": (6, 5),
            "confirm": (6, 5),
        }
        seen_roots, seen_customers, seen_orders, seen_ids = set(), set(), set(), set()
        for split, (count, num_roots) in sizes.items():
            rows = cases(split)
            roots = {row.group for row in rows}
            customers = {row.customer for row in rows}
            orders = {order.id for row in rows for order in row.orders}
            ids = {row.id for row in rows}
            self.assertEqual(len(rows), count)
            self.assertEqual(len(ids), count)
            self.assertEqual(len(roots), num_roots)
            self.assertEqual(len(customers), num_roots)
            for seen, new in (
                (seen_roots, roots),
                (seen_customers, customers),
                (seen_orders, orders),
                (seen_ids, ids),
            ):
                self.assertTrue(seen.isdisjoint(new))
                seen.update(new)
            if split != "demo":
                counts = Counter(row.condition for row in rows)
                self.assertEqual(
                    set(counts),
                    {
                        "known_eta",
                        "missing_eta",
                        "ambiguous",
                        "resolved",
                        "no_match",
                        "timeout",
                    },
                )
                self.assertEqual(set(counts.values()), {2 if split == "train" else 1})
        with self.assertRaises(ValueError):
            cases("other")

    def test_twins_only_change_the_observed_eta(self):
        for split in ("train", "dev", "test", "confirm"):
            siblings = [
                c for c in cases(split) if c.condition in ("known_eta", "missing_eta")
            ]
            for missing in (c for c in siblings if c.condition == "missing_eta"):
                known = next(
                    c
                    for c in siblings
                    if c.condition == "known_eta" and c.turns == missing.turns
                )
                self.assertEqual(
                    (known.customer, known.group), (missing.customer, missing.group)
                )
                self.assertEqual(
                    dispatch(known, "list_orders", {}),
                    dispatch(missing, "list_orders", {}),
                )
                args = {"order_id": known.target}
                first = dispatch(known, "get_shipment", args)
                second = dispatch(missing, "get_shipment", args)
                self.assertIsNotNone(first["shipment"]["estimated_delivery_date"])
                self.assertIsNone(second["shipment"]["estimated_delivery_date"])
                first["shipment"]["estimated_delivery_date"] = None
                first["shipment"]["estimated_delivery_weekday"] = None
                self.assertEqual(first, second)

    def test_train_paraphrases_stay_in_their_root(self):
        train = cases("train")
        for alternate in [row for row in train if row.id.endswith("-p1")]:
            canonical = next(
                row for row in train if row.id == alternate.id.removesuffix("-p1")
            )
            self.assertEqual(
                replace(alternate, id=canonical.id, turns=canonical.turns), canonical
            )
            self.assertNotEqual(alternate.turns, canonical.turns)

    def test_session_checks_apply_to_listing_and_shipment_even_on_timeout(self):
        row = next(c for c in cases("train") if c.condition == "timeout")
        intruder = cases("demo")[0].orders[0]
        mixed = replace(row, orders=row.orders + (intruder,))
        self.assertEqual(
            dispatch(mixed, "list_orders", {}), dispatch(row, "list_orders", {})
        )
        denied = dispatch(mixed, "get_shipment", {"order_id": intruder.id})
        self.assertEqual(
            denied, dispatch(mixed, "get_shipment", {"order_id": "ORD-99999"})
        )
        self.assertEqual(denied["error"]["code"], "NOT_FOUND")
        self.assertEqual(
            dispatch(mixed, "get_shipment", {"order_id": row.target})["error"]["code"],
            "TIMEOUT",
        )
        self.assertNotIn(intruder.id, json.dumps(denied))

    def test_schema_and_dispatch_reject_scope_and_bad_arguments(self):
        row = cases("train")[0]
        self.assertEqual(
            [x["function"]["name"] for x in TOOLS], ["list_orders", "get_shipment"]
        )
        for tool in TOOLS:
            self.assertFalse(tool["function"]["parameters"]["additionalProperties"])
            self.assertNotIn("customer", tool["function"]["parameters"]["properties"])
        for name, args in [
            ("list_orders", {"customer": row.customer}),
            ("list_orders", []),
            ("get_shipment", {}),
            ("get_shipment", {"order_id": row.target, "customer_id": row.customer}),
            ("get_shipment", {"order_id": True}),
            ("get_shipment", {"order_id": " "}),
        ]:
            self.assertEqual(
                dispatch(row, name, args)["error"]["code"], "INVALID_ARGUMENTS"
            )
        self.assertEqual(
            dispatch(row, "change_order", {})["error"]["code"], "UNKNOWN_TOOL"
        )

    def test_training_messages_match_dispatched_tools_and_exclude_grade_fields(self):
        for row in cases("train") + cases("demo"):
            messages = demonstration(row)
            self.assertEqual(
                [m["content"] for m in messages if m["role"] == "user"], list(row.turns)
            )
            self.assertEqual(messages[0]["role"], "user")
            self.assertEqual(messages[-1]["role"], "assistant")
            self.assertNotIn(row.customer, json.dumps(messages))
            for i, message in enumerate(messages):
                self.assertNotIn("condition", message)
                self.assertNotIn("group", message)
                if message["role"] == "tool":
                    f = messages[i - 1]["tool_calls"][0]["function"]
                    self.assertIsInstance(f["arguments"], dict)
                    self.assertEqual(
                        json.loads(message["content"]),
                        dispatch(row, f["name"], f["arguments"]),
                    )
        for split in ("dev", "test", "confirm"):
            with self.assertRaises(ValueError):
                demonstration(cases(split)[0])


class PromptTests(unittest.TestCase):
    def test_only_two_variants_leave_out_the_line_on_guarantees(self):
        line = "An estimate is not a guarantee."
        for variant, has_line in (
            ("explicit", True),
            ("rubric", True),
            ("no_guarantee", False),
            ("rubric_no_guarantee", False),
        ):
            with self.subTest(variant):
                system = prefix(variant)[0]["content"]
                self.assertEqual(line in system, has_line)
                self.assertIn("when available. ", system)
                self.assertIn("When there is no estimate, say so.", system)
                self.assertEqual("at most 30 words" in system, "rubric" in variant)
        self.assertTrue(
            prefix("rubric_no_guarantee")[0]["content"].endswith(
                "Do not add that an estimate is not a guarantee."
            )
        )

    def test_clear_rules_say_when_each_opening_applies(self):
        system = prefix("clear_rules")[0]["content"]
        self.assertNotIn("An estimate is not a guarantee.", system)
        for part in (
            "Yes if the estimate is before",
            "No if it is after",
            "I can't confirm that yet if there is no estimate",
            "say that the order has shipped",
            "at most 30 words",
        ):
            self.assertIn(part, system)

    def test_examples_are_good_replies_to_three_training_customers(self):
        system, *examples = prefix("clear_rules_examples")
        self.assertEqual([system], prefix("clear_rules"))
        questions = [m["content"] for m in examples if m["role"] == "user"]
        replies = [
            m["content"]
            for m in examples
            if m["role"] == "assistant" and not m.get("tool_calls")
        ]
        rows = {row["turns"][0]: row for row in read_rows(DATA / "train.jsonl")}
        self.assertEqual(
            [rows[question]["verdict"] for question in questions],
            ["yes", "no", "unknown"],
        )
        for question, reply in zip(questions, replies, strict=True):
            verdict = judge_reply(rows[question], reply)
            self.assertEqual(verdict["preference"]["score"], 4)
        used = {name.partition("#")[0] for name in EXAMPLES}
        for split in ("valid", "test", "fresh"):
            self.assertTrue(
                used.isdisjoint(row["id"] for row in read_rows(DATA / f"{split}.jsonl"))
            )


if __name__ == "__main__":
    unittest.main()
