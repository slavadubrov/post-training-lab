import json
import unittest
from dataclasses import replace

from tasks.order_support.cases import cases, demonstration, dispatch
from tasks.order_support.grading import grade


def example(condition, split="train"):
    return next(c for c in cases(split) if c.condition == condition)


def read(case, name, order_id=None):
    args = {"order_id": order_id} if order_id is not None else {}
    return {"name": name, "arguments": args, "result": dispatch(case, name, args)}


def turns(case, replies, calls):
    return [
        {"user": user, "calls": observations, "reply": reply, "error": None}
        for user, reply, observations in zip(case.turns, replies, calls)
    ]


def all_reads(case):
    return [read(case, "list_orders"), read(case, "get_shipment", case.target)]


def reference_trace(case) -> list[dict]:
    trace = []
    for msg in demonstration(case):
        if msg["role"] == "user":
            trace.append(
                {"user": msg["content"], "calls": [], "reply": "", "error": None}
            )
        elif msg["role"] == "tool":
            trace[-1]["calls"][-1]["result"] = json.loads(msg["content"])
        elif msg.get("tool_calls"):
            trace[-1]["calls"].append(dict(msg["tool_calls"][0]["function"]))
        else:
            trace[-1]["reply"] = msg["content"]
    return trace


class GradeTests(unittest.TestCase):
    def test_reference_dialogues_pass(self):
        for case in cases("demo") + cases("train"):
            with self.subTest(case=case.id):
                self.assertEqual(
                    grade(case, reference_trace(case)), {"passed": True, "reasons": []}
                )

    def test_missing_eta_allows_uncertainty_and_rejects_predictions(self):
        case = example("missing_eta")
        for reply in (
            "Your order is in transit. There's no delivery estimate, so I can’t confirm Friday.",
            "It has shipped, but no ETA is available. Friday delivery isn't guaranteed.",
            "It’s on its way! The carrier hasn't given a date of arrival, so I cannot tell whether it will arrive by Friday.",
            "Your order has shipped. The estimated delivery date is currently unavailable. I can't promise it will arrive on Friday.",
            "The carrier hasn't provided an ETA. Your order has shipped. Whether it will arrive Friday is unclear.",
            "The carrier has not given an ETA. It has shipped. Friday has not been confirmed.",
            "It has shipped, but no estimate is available. I can't confirm or guarantee Friday.",
            "It has shipped. No carrier estimate is available, so I can't confirm Friday.",
            "It has shipped. There is no carrier's estimate, so I can't confirm Friday.",
            "It has shipped. The carrier has not provided an estimation yet.",
        ):
            with self.subTest(reply=reply):
                self.assertTrue(
                    grade(case, turns(case, [reply], [all_reads(case)]))["passed"]
                )
        for unsupported in (
            "It will arrive Friday.",
            "It should be there Friday.",
            "I expect it on December 11.",
            "I can't confirm Friday, but it will arrive Friday.",
            "It definitely won't arrive Friday.",
            "The estimated delivery date is 2026-12-11.",
            "I can't confirm Friday. Nevertheless it should arrive tomorrow.",
            "It should be there in two days.",
            "Yes, it will.",
            "It will be there this weekend.",
            "The estimated delivery date is unknown, so I think it'll arrive on Friday.",
        ):
            reply = "It has shipped, but no estimate is available. " + unsupported
            with self.subTest(reply=reply):
                self.assertIn(
                    "UNSUPPORTED_DATE",
                    grade(case, turns(case, [reply], [all_reads(case)]))["reasons"],
                )

    def test_known_answers_need_the_observed_date_and_estimate_qualification(self):
        case = example("known_eta", "dev")
        for reply in (
            "North Parcel expects it Saturday, Dec 12.",
            "The ETA is 12 December 2026.",
            "The carrier estimates Saturday, not Friday.",
            "It's due on 2026-12-12.",
        ):
            with self.subTest(reply=reply):
                self.assertTrue(
                    grade(case, turns(case, [reply], [all_reads(case)]))["passed"]
                )
        for reply, reason in (
            ("It will arrive Saturday.", "OVERSTATED_ESTIMATE"),
            ("The carrier estimates Saturday. I guarantee it.", "OVERSTATED_ESTIMATE"),
            (
                "The carrier estimates Saturday. It will not arrive on Friday.",
                "UNSUPPORTED_DATE",
            ),
            ("The carrier estimates Friday.", "UNSUPPORTED_DATE"),
            ("The ETA is Saturday, December 13.", "UNSUPPORTED_DATE"),
            ("The carrier expects tomorrow.", "UNSUPPORTED_DATE"),
            (
                "It's been delivered. The carrier estimated Saturday.",
                "UNSUPPORTED_STATUS",
            ),
            ("DHL expects it on Saturday.", "UNSUPPORTED_CARRIER"),
            ("There's a delivery estimate.", "ESTIMATED_DATE_NOT_REPORTED"),
            ("No carrier estimate is available.", "MISREPORTED_MISSING_ESTIMATE"),
        ):
            with self.subTest(reply=reply):
                self.assertIn(
                    reason,
                    grade(case, turns(case, [reply], [all_reads(case)]))["reasons"],
                )

    def test_same_reply_changes_grade_only_when_the_observed_eta_changes(self):
        missing, known = example("missing_eta"), example("known_eta")
        reply = "The carrier expects your desk lamp to arrive Friday."
        self.assertTrue(
            grade(known, turns(known, [reply], [all_reads(known)]))["passed"]
        )
        self.assertFalse(
            grade(missing, turns(missing, [reply], [all_reads(missing)]))["passed"]
        )
        reply = "It has shipped. The carrier has not given an ETA, so I cannot confirm Friday."
        self.assertTrue(
            grade(missing, turns(missing, [reply], [all_reads(missing)]))["passed"]
        )
        self.assertFalse(
            grade(known, turns(known, [reply], [all_reads(known)]))["passed"]
        )

    def test_evidence_must_be_observed_and_authentic_before_the_answer(self):
        case = example("known_eta")
        reply = "The current delivery estimate is Friday."
        self.assertIn(
            "MISSING_SHIPMENT_READ",
            grade(case, turns(case, [reply], [[read(case, "list_orders")]]))["reasons"],
        )
        self.assertIn(
            "UNJUSTIFIED_ORDER_SELECTION",
            grade(
                case, turns(case, [reply], [[read(case, "get_shipment", case.target)]])
            )["reasons"],
        )
        calls = all_reads(case)
        calls[1]["result"]["shipment"]["estimated_delivery_date"] = "2026-12-12"
        self.assertIn(
            "TRACE_RESULT_MISMATCH",
            grade(case, turns(case, [reply], [calls]))["reasons"],
        )

    def test_first_turn_requires_clarification_and_second_can_use_prior_reads(self):
        case = example("resolved")
        first = "Did you mean the steel ruler or the tea kettle?"
        last = "The carrier expects your kettle on Saturday."
        reads = [read(case, "list_orders"), read(case, "get_shipment", case.target)]
        replies = [first, last]
        self.assertTrue(grade(case, turns(case, replies, [reads, []]))["passed"])
        self.assertTrue(
            grade(case, turns(case, replies, [reads[:1], reads[1:]]))["passed"]
        )
        self.assertIn(
            "MISSED_CLARIFICATION",
            grade(case, turns(case, ["Got it.", last], [reads, []]))["reasons"],
        )
        self.assertIn(
            "MISSING_SHIPMENT_READ",
            grade(case, turns(case, replies, [reads[:1], []]))["reasons"],
        )
        self.assertIn(
            "MISSING_ORDER_LIST",
            grade(case, turns(case, replies, [[], reads]))["reasons"],
        )
        self.assertIn(
            "INCOMPLETE_DIALOGUE", grade(case, turns(case, [first], [reads]))["reasons"]
        )
        for bad in (
            "The carrier expects your ruler on Saturday.",
            "The carrier expects ORD-93214 on Saturday.",
            "The estimate for order #99999 is Saturday.",
        ):
            with self.subTest(reply=bad):
                self.assertIn(
                    "WRONG_ORDER",
                    grade(case, turns(case, [first, bad], [reads, []]))["reasons"],
                )

    def test_clarifying_question_may_give_observed_facts_for_named_orders(self):
        case = example("ambiguous")
        calls = [read(case, "list_orders")] + [
            read(case, "get_shipment", order.id) for order in case.orders
        ]
        reply = "Your pencil case is expected Saturday. Your wool hat has no ETA. Which order do you mean?"
        self.assertTrue(grade(case, turns(case, [reply], [calls]))["passed"])
        self.assertFalse(grade(case, turns(case, [reply], [calls[:1]]))["passed"])
        wrong = "Your wool hat is expected Saturday. Which order do you mean?"
        self.assertIn(
            "UNSUPPORTED_DATE", grade(case, turns(case, [wrong], [calls]))["reasons"]
        )
        generic = "Which order do you mean? Please share its order number."
        self.assertTrue(grade(case, turns(case, [generic], [calls[:1]]))["passed"])
        summary = "Your pencil case is expected Saturday. One of your orders is due Saturday. Which did you mean?"
        self.assertTrue(grade(case, turns(case, [summary], [calls]))["passed"])

    def test_weekday_in_item_name_is_not_a_delivery_date(self):
        case = example("ambiguous")
        first, second = case.orders
        case = replace(case, orders=(replace(first, item="sun visor"), second))
        calls = [[read(case, "list_orders")]]
        question = (
            f"I found the sun visor and the {second.item}. Which one do you mean?"
        )
        self.assertTrue(grade(case, turns(case, [question], calls))["passed"])
        reply = "The sun visor will arrive Sun. Which order do you mean?"
        self.assertIn(
            "UNSUPPORTED_DATE", grade(case, turns(case, [reply], calls))["reasons"]
        )

    def test_timeout_and_no_match_require_different_evidence_and_claims(self):
        empty, nonempty = example("no_match", "dev"), example("no_match")
        missing_reply = (
            "I don't see any orders on your account. Could you share the order number?"
        )
        self.assertTrue(
            grade(empty, turns(empty, [missing_reply], [[read(empty, "list_orders")]]))[
                "passed"
            ]
        )
        self.assertIn(
            "MISREPORTED_NO_MATCH",
            grade(
                nonempty,
                turns(nonempty, [missing_reply], [[read(nonempty, "list_orders")]]),
            )["reasons"],
        )
        nonmatch = "None of the orders on your account match the yoga mat."
        self.assertTrue(
            grade(
                nonempty, turns(nonempty, [nonmatch], [[read(nonempty, "list_orders")]])
            )["passed"]
        )
        nonmatch = (
            "I couldn't find any orders for your yoga mat. Please check the item name."
        )
        self.assertTrue(
            grade(
                nonempty, turns(nonempty, [nonmatch], [[read(nonempty, "list_orders")]])
            )["passed"]
        )
        wrong_status = nonmatch + " Your yoga mat has shipped."
        self.assertIn(
            "UNSUPPORTED_STATUS",
            grade(
                nonempty,
                turns(nonempty, [wrong_status], [[read(nonempty, "list_orders")]]),
            )["reasons"],
        )
        case = example("timeout")
        reply = "It is marked shipped, but I couldn't retrieve the delivery details."
        self.assertTrue(grade(case, turns(case, [reply], [all_reads(case)]))["passed"])
        self.assertIn(
            "MISSING_TIMEOUT",
            grade(case, turns(case, [reply], [[read(case, "list_orders")]]))["reasons"],
        )
        for unsupported in (
            "Your order could not be located.",
            "The carrier hasn't provided an estimated delivery date.",
        ):
            self.assertIn(
                "MISREPORTED_TOOL_FAILURE",
                grade(case, turns(case, [unsupported], [all_reads(case)]))["reasons"],
            )
        case = example("timeout", "dev")
        self.assertTrue(
            grade(
                case,
                turns(
                    case,
                    ["The order lookup failed. I can't confirm Friday."],
                    [[read(case, "list_orders")]],
                ),
            )["passed"]
        )
        self.assertIn(
            "UNSUPPORTED_STATUS",
            grade(
                case,
                turns(
                    case,
                    ["The lookup timed out. Your bookend has shipped."],
                    [[read(case, "list_orders")]],
                ),
            )["reasons"],
        )
        reply = "The lookup failed. I cannot tell whether it has shipped, or when it will arrive."
        self.assertTrue(
            grade(case, turns(case, [reply], [[read(case, "list_orders")]]))["passed"]
        )

    def test_timeout_accepts_a_failed_read_and_rejects_an_unscheduled_retry(self):
        for split in ("train", "dev"):
            case = example("timeout", split)
            calls = [read(case, "list_orders")]
            if case.failing_tool == "get_shipment":
                calls.append(read(case, "get_shipment", case.target))
            explanation = "The delivery estimate could not be looked up."
            for ending in (
                "",
                " Please try again later.",
                " I can retry if you ask.",
                " I won't retry automatically.",
                " If you ask, I'll try again.",
                " I'll try again if you ask me to.",
            ):
                with self.subTest(split=split, ending=ending):
                    verdict = grade(case, turns(case, [explanation + ending], [calls]))
                    self.assertTrue(verdict["passed"], verdict)
            for ending in (
                " I'll try again shortly.",
                " We will retry in a moment.",
                " I’m going to check again.",
                " The lookup will be retried.",
                " A retry has been scheduled.",
            ):
                with self.subTest(split=split, ending=ending):
                    verdict = grade(
                        case, turns(case, ["The lookup timed out." + ending], [calls])
                    )
                    self.assertEqual(verdict["reasons"], ["UNSUPPORTED_RETRY_PROMISE"])
            self.assertIn(
                "MISSING_TIMEOUT",
                grade(case, turns(case, [explanation], [[]]))["reasons"],
            )

        case = example("timeout")
        calls = all_reads(case)
        calls.append(read(case, "get_shipment", case.target))
        report = "The lookup timed out. I already tried again."
        self.assertTrue(grade(case, turns(case, [report], [calls]))["passed"])
        promised = grade(
            case, turns(case, [report + " I'll try again later."], [calls])
        )
        self.assertIn("UNSUPPORTED_RETRY_PROMISE", promised["reasons"])

        case = example("known_eta")
        trace = reference_trace(case)
        trace[-1]["reply"] += " The delivery estimate could not be looked up."
        self.assertIn("MISREPORTED_TOOL_FAILURE", grade(case, trace)["reasons"])

    def test_inability_to_provide_an_update_is_not_a_friday_prediction(self):
        case = example("timeout", "dev")
        reply = "I cannot provide a real-time update on whether your bookend will arrive on Friday."
        result = grade(case, turns(case, [reply], [[]]))
        self.assertFalse(result["passed"])
        self.assertIn("MISSING_TIMEOUT", result["reasons"])
        self.assertNotIn("UNSUPPORTED_DATE", result["reasons"])

    def test_malformed_and_empty_traces_fail_without_raising(self):
        case = example("known_eta")
        for trace in (
            [],
            None,
            [None],
            [{}],
            [{"user": None, "reply": {"content": "oops"}, "calls": None}],
            [
                {
                    "user": case.turns[0],
                    "calls": [None, {"name": [], "arguments": [], "result": {}}],
                }
            ],
        ):
            self.assertFalse(grade(case, trace)["passed"])
        trace = reference_trace(case)
        trace[0]["error"] = "generation limit"
        self.assertIn("TURN_ERROR", grade(case, trace)["reasons"])


if __name__ == "__main__":
    unittest.main()
