import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from posttrain import evaluate, sft
from posttrain.data import read_rows, shared_groups
from posttrain.encode import encode, scored_text
from posttrain.models import add_lora, trainable
from posttrain.rollout import cast, parse, run_row
from posttrain.tasks import Task, load_task


class WordTokenizer:
    """One token per word. Renders `<role> words <end>` per message, like a chat template."""

    eos_token_id = 0

    def __init__(self) -> None:
        self.words = ["<end>"]

    def _id(self, word: str) -> int:
        if word not in self.words:
            self.words.append(word)
        return self.words.index(word)

    def apply_chat_template(
        self,
        turns,
        *,
        tools,
        tokenize,
        add_generation_prompt,
        return_dict,
        **template_args,
    ):
        ids = []
        for turn in turns:
            ids += [
                self._id(f"<{turn['role']}>"),
                *map(self._id, turn["content"].split()),
                0,
            ]
        return ids + ([self._id("<assistant>")] if add_generation_prompt else [])

    def decode(self, ids) -> str:
        return " ".join(self.words[i] for i in ids)


ROW = {
    "id": "a",
    "group": "a",
    "messages": [
        {"role": "user", "content": "total of invoice 7"},
        {"role": "assistant", "content": "EUR 120"},
        {"role": "user", "content": "and the date"},
        {"role": "assistant", "content": "unreadable"},
    ],
}


def scripted(*texts):
    """A model that returns the given outputs in order and records what it was shown."""
    seen, outputs = [], iter(texts)

    def respond(messages):
        seen.append(deepcopy(messages))
        text = next(outputs)
        return {"text": text, "error": None, "parsed": parse(text)}

    return respond, seen


class EncodeTests(unittest.TestCase):
    def test_only_the_answer_to_the_last_user_message_is_scored(self) -> None:
        tokenizer = WordTokenizer()
        ids, labels = encode(tokenizer, ROW, 100, {"enable_thinking": False})
        self.assertEqual(scored_text(tokenizer, ids, labels), ["unreadable <end>"])
        self.assertEqual(len(ids), len(labels))

    def test_the_turn_ends_at_the_model_stop_token_not_only_at_eos(self) -> None:
        tokenizer = WordTokenizer()
        row = {
            "id": "b",
            "messages": [
                ROW["messages"][0],
                {"role": "assistant", "content": "EUR 120 <turn_end> trailing"},
            ],
        }
        stop = tokenizer._id("<turn_end>")
        ids, labels = encode(tokenizer, row, 100, stops={stop})
        self.assertEqual(scored_text(tokenizer, ids, labels), ["EUR 120 <turn_end>"])

    def test_long_example_is_rejected_not_cut(self) -> None:
        with self.assertRaises(SystemExit):
            encode(WordTokenizer(), ROW, max_length=5)

    def test_shared_groups(self) -> None:
        train = [{"group": "a"}, {"group": "b"}]
        self.assertEqual(shared_groups(train, [{"group": "b"}, {"group": "c"}]), {"b"})


class RolloutTests(unittest.TestCase):
    def test_parses_two_call_formats_and_rejects_broken_ones(self) -> None:
        prose, calls = parse(
            "I will check.\n\n<tool_call>\n<function=get_shipment>\n"
            "<parameter=order_id>\nORD-1\n</parameter>\n</function>\n</tool_call>"
        )
        self.assertEqual(prose, "I will check.")
        expected = [{"name": "get_shipment", "arguments": {"order_id": "ORD-1"}}]
        self.assertEqual(calls, expected)
        as_json = '<tool_call>\n{"name": "get_shipment", "arguments": {"order_id": "ORD-1"}}\n</tool_call>'
        self.assertEqual(parse(as_json)[1], expected)
        for bad in (
            "<tool_call>\n<function=list_orders>",
            "<tool_call>\n<function=x>\nstray text\n</function>\n</tool_call>",
            "",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse(bad)

    def test_arguments_take_the_type_the_tool_declares(self) -> None:
        tools = [
            {
                "function": {
                    "name": "refund",
                    "parameters": {
                        "properties": {
                            "amount": {"type": "number"},
                            "order_id": {"type": "string"},
                        }
                    },
                }
            }
        ]
        calls = [{"name": "refund", "arguments": {"amount": "12.5", "order_id": "7"}}]
        self.assertEqual(
            cast(calls, tools)[0]["arguments"], {"amount": 12.5, "order_id": "7"}
        )

    def test_without_a_task_the_reply_is_compared_with_the_reference(self) -> None:
        for reply, passed in (("unreadable", True), ("12 May", False)):
            respond, seen = scripted(reply)
            trace = run_row(ROW, Task(), respond)
            self.assertEqual(trace["verdict"]["passed"], passed)
            self.assertEqual(trace["verdict"]["reward"], float(passed))
            # The model sees the conversation without the reference answer.
            self.assertEqual(seen[0], ROW["messages"][:3])

    def test_order_task_runs_tools_and_asks_the_follow_up_after_the_first_reply(self):
        task = load_task("tasks.order_support")
        rows = read_rows("data/order_support/valid.jsonl")
        row = next(r for r in rows if r["condition"] == "resolved")
        first, second = (order["item"] for order in row["orders"])
        target = next(o for o in row["orders"] if o["id"] == row["target"])
        respond, seen = scripted(
            "<tool_call>\n<function=list_orders>\n</function>\n</tool_call>",
            f"I found two orders, the {first} and the {second}. Which one do you mean?",
            "<tool_call>\n<function=get_shipment>\n<parameter=order_id>\n"
            f"{target['id']}\n</parameter>\n</function>\n</tool_call>",
            "It has shipped.",
        )
        trace = run_row(row, task, respond)
        self.assertEqual([m["role"] for m in seen[0]], ["system", "user"])
        self.assertNotIn(row["turns"][1], json.dumps(seen[:2]))
        self.assertEqual(seen[1][-1]["role"], "tool")
        self.assertEqual(seen[2][-1], {"role": "user", "content": row["turns"][1]})
        self.assertEqual(trace["turns"][1]["calls"][0]["result"]["ok"], True)
        # The last reply leaves out the estimate, so the grader fails the conversation.
        self.assertFalse(trace["verdict"]["passed"])
        self.assertEqual(trace["messages"][-1]["content"], "It has shipped.")


class CompareTests(unittest.TestCase):
    def test_exact_pass_rate(self) -> None:
        run = {str(i): {"passed": i < 14} for i in range(100)}

        def checks(rate: float) -> dict[str, bool]:
            return evaluate.decide(
                run, [run], min_pass_rate=rate, min_gain=None, no_critical=False
            )

        self.assertEqual(checks(0.14), {"passes at least 14": True})
        run["0"]["passed"] = False
        self.assertEqual(checks(0.14), {"passes at least 14": False})
        for rate in [-0.1, 1.1, float("nan")]:
            with self.assertRaises(SystemExit):
                checks(rate)

    def test_trace_ids_and_counts(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "summary.json").write_text('{"cases": 2}')
            for ids in [[], ["a"], ["a", "a"], ["a", " "], ["a", "b"]]:
                (root / "traces.jsonl").write_text(
                    "\n".join(json.dumps({"id": i, "verdict": {}}) for i in ids)
                )
                if ids == ["a", "b"]:
                    self.assertEqual(list(evaluate.verdicts(directory)), ids)
                else:
                    with self.assertRaises(SystemExit):
                        evaluate.verdicts(directory)

    def test_paired_outcomes_and_the_acceptance_rule(self) -> None:
        def run(*passed, critical=()):
            return {
                str(i): {"passed": p, "critical": ["X"] if i in critical else []}
                for i, p in enumerate(passed)
            }

        control = run(True, False, True, False)
        candidate = run(True, True, False, False)
        self.assertEqual(
            evaluate.paired(control, candidate),
            {"both pass": ["0"], "fixed": ["1"], "broken": ["2"], "both fail": ["3"]},
        )
        good = run(True, True, True, True)
        rule = {"min_pass_rate": 0.95, "min_gain": 2, "no_critical": True}
        self.assertTrue(all(evaluate.decide(good, [control], **rule).values()))
        one_invented_date = run(True, True, True, True, critical=(3,))
        checks = evaluate.decide(one_invented_date, [control], **rule)
        self.assertEqual(list(checks.values()), [True, True, False])
        # The gain is measured against the better of several controls.
        self.assertFalse(
            evaluate.decide(good, [control, run(True, True, True, False)], **rule)[
                "at least 2 more than the best control"
            ]
        )


class TrainingTests(unittest.TestCase):
    def test_loss_falls_with_an_adapter_and_with_all_weights(self) -> None:
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        config = LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
        )
        example = ([1, 5, 9, 3, 7, 2], [-100, -100, -100, 3, 7, 2])
        for full in (False, True):
            with self.subTest(full=full):
                torch.manual_seed(0)
                args = SimpleNamespace(full=full, rank=2, target_modules=["all-linear"])
                model = sft.prepare(LlamaForCausalLM(config), args)
                frozen = sum(not p.requires_grad for p in model.parameters())
                self.assertEqual(frozen == 0, full)
                before = sft.mean_loss(model, "cpu", [example])
                sft.fit(model, "cpu", [example] * 40, 3e-2)
                # A frozen random model with one small layer limits what its adapter can fit.
                limit = (0.5 if full else 0.95) * before
                self.assertLess(sft.mean_loss(model, "cpu", [example]), limit)

    def test_an_adapter_trains_only_its_own_matrices(self) -> None:
        from transformers import LlamaConfig, LlamaForCausalLM

        config = LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
        )
        model = add_lora(LlamaForCausalLM(config), 1, ["all-linear"])
        names = [n for n, p in model.named_parameters() if p.requires_grad]
        self.assertTrue(names and all("lora_" in name for name in names))
        # Rank 1 adds one row and one column per adapted layer.
        layers = len(names) // 2
        self.assertEqual(len(trainable(model)), 2 * layers)


if __name__ == "__main__":
    unittest.main()
