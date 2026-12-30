import contextlib
import io
import math
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from posttrain import dpo, sft
from posttrain.data import write_rows
from posttrain.encode import IGNORE, encode
from tasks.order_support import grade
from tasks.order_support.preferences import (
    SPLITS,
    WORD_LIMIT,
    build_pairs,
    build_rows,
    chosen_rows,
    compare_samples,
    contrast_pairs,
    flawed_pairs,
    judge_reply,
    prompt_row,
    shorter_pairs,
    without_deadline,
)
from tests.test_posttrain import ROW, WordTokenizer


def row_with(verdict: str) -> dict:
    return next(row for row in build_rows("train") if row["verdict"] == verdict)


def estimate(row: dict) -> str:
    eta = date.fromisoformat(row["orders"][0]["eta"])
    return f"{eta:%A, %B} {eta.day}"


class LossTests(unittest.TestCase):
    def test_the_loss_is_ln_2_before_training_and_falls_as_the_margin_grows(self):
        import torch

        zero = torch.tensor(0.0)
        loss, margin = dpo.pair_loss(0.1, zero - 40.0, zero - 55.0, (-40.0, -55.0))
        self.assertEqual(margin.item(), 0.0)
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        # The chosen reply gained 2 and the rejected one lost 1: margin 3.
        loss, margin = dpo.pair_loss(0.5, zero - 38.0, zero - 56.0, (-40.0, -55.0))
        self.assertEqual(margin.item(), 3.0)
        self.assertAlmostEqual(loss.item(), -math.log(1 / (1 + math.exp(-1.5))), 6)
        # The margin is also 3 when both replies lost probability.
        self.assertEqual(
            dpo.pair_loss(0.5, zero - 41.0, zero - 59.0, (-40.0, -55.0))[1].item(), 3.0
        )

    def test_only_the_reply_is_scored(self) -> None:
        ids, labels = encode(WordTokenizer(), ROW, 64, only_last=True)
        scored = [i for i, label in enumerate(labels) if label != IGNORE]
        # "unreadable" and the end token. The earlier answer "EUR 120" is context.
        self.assertEqual(len(scored), 2)
        self.assertEqual(scored[-1], len(ids) - 1)

    def test_training_raises_the_chosen_reply_above_the_rejected_one(self) -> None:
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        torch.manual_seed(0)
        config = LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
        )
        pair = (
            ([1, 5, 9, 3, 7, 2], [IGNORE] * 3 + [3, 7, 2]),
            ([1, 5, 9, 4, 8, 6, 2], [IGNORE] * 3 + [4, 8, 6, 2]),
        )
        model = LlamaForCausalLM(config)
        reference = dpo.log_probs(model, "cpu", [pair])[0]
        args = SimpleNamespace(full=False, rank=2, target_modules=["all-linear"])
        model = sft.prepare(model, args)
        optimizer = torch.optim.AdamW(sft.trainable(model), lr=3e-2)
        losses = []
        for _ in range(30):
            optimizer.zero_grad()
            loss, margin, _, _ = dpo.step_loss(model, "cpu", pair, reference, 0.5)
            losses.append(loss.item())
            loss.backward()
            optimizer.step()
        self.assertAlmostEqual(losses[0], math.log(2), places=4)
        self.assertGreater(margin.item(), 1.0)
        measured = dpo.measure(0.5, dpo.log_probs(model, "cpu", [pair]), [reference])
        self.assertLess(measured["loss"], losses[0])
        self.assertGreater(measured["chosen_gain"], measured["rejected_gain"])

    def test_gradient_checkpointing_changes_memory_and_not_the_gradients(self) -> None:
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        config = LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
        )
        pair = (
            ([1, 5, 9, 3, 7, 2], [IGNORE] * 3 + [3, 7, 2]),
            ([1, 5, 9, 4, 8, 6, 2], [IGNORE] * 3 + [4, 8, 6, 2]),
        )
        args = SimpleNamespace(full=False, rank=2, target_modules=["all-linear"])
        gradients, runs = [], []
        for checkpointing in (False, True):
            torch.manual_seed(0)
            model = LlamaForCausalLM(config)
            if checkpointing:
                model.activation_checkpointing_enable()
            calls = []
            model.model.layers[0].self_attn.register_forward_pre_hook(
                lambda *_, calls=calls: calls.append(1)
            )
            model = sft.prepare(model, args).train()
            dpo.step_loss(model, "cpu", pair, (-9.0, -12.0), 0.5)[0].backward()
            gradients.append([weight.grad for weight in sft.trainable(model)])
            runs.append(len(calls))
        # Two replies: two forward passes, and two more when the backward pass repeats them.
        self.assertEqual(runs, [2, 4])
        self.assertTrue(any(grad.abs().max() > 0 for grad in gradients[0]))
        for plain, repeated in zip(*gradients, strict=True):
            self.assertTrue(torch.allclose(plain, repeated, atol=1e-7))

    def test_a_run_can_keep_the_adapter_of_every_validation_point(self) -> None:
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        torch.manual_seed(0)
        config = LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
        )
        rows = [
            {
                "id": f"p{number}",
                "group": f"g{number}",
                "messages": [{"role": "user", "content": "will it arrive"}],
                "chosen": "yes it will",
                "rejected": "it has shipped",
            }
            for number in range(4)
        ]
        loaded = (WordTokenizer(), LlamaForCausalLM(config), {"device": "cpu"})
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "run"
            write_rows(Path(folder) / "train.jsonl", rows[:3])
            write_rows(Path(folder) / "valid.jsonl", rows[3:])
            args = SimpleNamespace(
                pairs=f"{folder}/train.jsonl",
                valid=f"{folder}/valid.jsonl",
                out=str(out),
                model="tiny",
                device="cpu",
                revision=None,
                full=False,
                four_bit=False,
                gradient_checkpointing=False,
                max_length=64,
                template_args={},
                replay=None,
                seed=0,
                rank=2,
                target_modules=["all-linear"],
                learning_rate=1e-3,
                beta=0.1,
                sft_weight=0.2,
                epochs=2,
                valid_every=2,
                keep_checkpoints=True,
            )
            with (
                patch.object(dpo, "load", return_value=loaded),
                patch.object(dpo, "stop_ids", return_value={0}),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                dpo.train(args)
            kept = {path.parent.name for path in out.glob("step-*/adapter")}
            # Three pairs, two epochs: the last validation point is the final adapter.
            self.assertEqual(kept, {"step-2", "step-3", "step-4"})
            self.assertTrue((out / "adapter" / "adapter_config.json").exists())


class RubricTests(unittest.TestCase):
    def test_data_has_one_third_of_each_verdict_and_no_shared_customer(self) -> None:
        groups: set[str] = set()
        for split, count in SPLITS.items():
            rows = build_rows(split)
            self.assertEqual(len(rows), count)
            for row in rows:
                eta, deadline = row["orders"][0]["eta"], row["deadline"]
                expected = (
                    "unknown" if eta is None else "yes" if eta < deadline else "no"
                )
                self.assertEqual(row["verdict"], expected)
            self.assertFalse(groups & {row["group"] for row in rows})
            groups |= {row["group"] for row in rows}

    def test_the_preferred_reply_gives_the_verdict_first(self) -> None:
        row = row_with("no")
        item = row["orders"][0]["item"]
        day = int(row["deadline"][-2:])
        status = f"Your {item} has shipped. The carrier estimates delivery on {estimate(row)}."
        direct = f"No. The carrier estimates delivery on {estimate(row)}, after December {day}."
        firm = f"No, it will not arrive in time. The carrier estimates {estimate(row)}."
        wrong = f"Yes. The carrier estimates delivery on {estimate(row)}."
        scores = [
            judge_reply(row, r)["preference"]["score"]
            for r in (direct, firm, status, wrong)
        ]
        self.assertEqual(scores, [4, 3, 3, 0])
        self.assertIn("WRONG_VERDICT", judge_reply(row, wrong)["reasons"])

    def test_an_arrival_date_the_carrier_estimates_is_no_promise(self) -> None:
        row = row_with("yes")
        item, day = row["orders"][0]["item"], estimate(row)
        for reply, firm in (
            (f"Yes. The carrier estimates it will arrive on {day}.", False),
            (
                f"Yes, the carrier estimates that the {item} will arrive on {day}.",
                False,
            ),
            (f"Yes. The carrier estimates {day}, so it will arrive in time.", True),
            (f"Yes. The carrier estimates {day} so it will arrive in time.", True),
            (f"Yes. It will arrive in time. The carrier estimates {day}.", True),
        ):
            with self.subTest(reply):
                rules = judge_reply(row, reply)["preference"]
                self.assertEqual(rules["firm"], firm)
                self.assertEqual(rules["score"], 3 if firm else 4)

    def test_a_reply_without_an_estimate_must_say_so(self) -> None:
        row = row_with("unknown")
        item = row["orders"][0]["item"]
        good = f"I can't confirm that yet. Your {item} has shipped, but the carrier hasn't given a delivery estimate."
        self.assertEqual(judge_reply(row, good)["preference"]["score"], 4)
        self.assertEqual(judge_reply(row, "Yes, it should.")["preference"]["score"], 0)

    def test_the_customers_own_date_is_not_read_as_a_delivery_date(self) -> None:
        row = {"deadline": "2026-12-15"}
        for text in ("by December 15", "before the 15th", "Tuesday, Dec 15, 2026"):
            self.assertNotIn("15", without_deadline(row, text))
        self.assertIn("December 16", without_deadline(row, "on December 16"))

    def test_the_task_grader_scores_a_deadline_row(self) -> None:
        row = row_with("yes")
        reply = f"Yes. The carrier estimates delivery on {estimate(row)}."
        turns = [{"user": row["turns"][0], "calls": [], "reply": reply, "error": None}]
        verdict = grade(row, turns)
        # The facts are not supported, because this trace has no tool calls.
        self.assertFalse(verdict["passed"])
        self.assertEqual(verdict["preference"]["score"], 0)

    def test_pairs_take_the_best_reply_and_reject_the_current_models_reply(self):
        row = row_with("yes")
        item = row["orders"][0]["item"]
        status = f"Your {item} has shipped. The carrier estimates delivery on {estimate(row)}."
        direct = f"Yes. The carrier estimates delivery on {estimate(row)}."
        wrong = f"No. The carrier estimates delivery on {estimate(row)}."
        replies = [
            {"id": f"{row['id']}@sft", "candidates": [status]},
            {"id": f"{row['id']}@rubric", "candidates": [direct, wrong, direct]},
        ]
        pairs, stats = build_pairs([row], replies)
        self.assertEqual([p["chosen"] for p in pairs], [direct, direct])
        self.assertEqual([p["rejected"] for p in pairs], [status, wrong])
        self.assertEqual(pairs[0]["messages"], prompt_row(row)["messages"])
        self.assertEqual(pairs[0]["messages"][-1]["role"], "tool")
        self.assertEqual(stats["replies with score 4"], 1)
        self.assertEqual(chosen_rows(pairs)[0]["messages"][-1]["content"], direct)
        added = contrast_pairs([row], pairs)
        self.assertEqual([p["id"][-1] for p in added], ["a", "b", "c"])
        self.assertEqual(added[2]["rejected"], wrong)

    def test_the_final_test_shares_no_item_or_order_with_training(self) -> None:
        def values(split: str, field: str) -> set[str]:
            return {row["orders"][0][field] for row in build_rows(split)}

        fresh = build_rows("fresh")
        self.assertEqual(len(fresh), 60)
        for split in ("train", "more", "valid"):
            self.assertFalse(values("fresh", "item") & values(split, "item"))
        for split in ("train", "more", "valid", "test"):
            self.assertFalse(values("fresh", "id") & values(split, "id"))

    def test_flawed_pairs_share_the_length_flaw_and_differ_in_the_verdict(self):
        row = row_with("yes")
        item, order = row["orders"][0]["item"], row["orders"][0]["id"]
        status = (
            f"The {item} is in order {order}, which has shipped with North Parcel. The "
            f"carrier estimates delivery on {estimate(row)}. An estimate is not a guarantee, "
            "so the date can still change while the parcel is on its way to you."
        )
        long, short = f"Yes. {status}", f"Yes. The carrier estimates {estimate(row)}."
        wrong = f"No. {status}"
        replies = [
            {"id": f"{row['id']}@answer", "candidates": [long, short, wrong]},
            {"id": f"{row['id']}@report", "candidates": [status]},
        ]
        pairs, stats = flawed_pairs([row], replies)
        self.assertEqual(
            [(p["chosen"], p["rejected"]) for p in pairs], [(long, status)]
        )
        for reply in (long, status):
            rules = judge_reply(row, reply)["preference"]
            self.assertGreater(rules["words"], WORD_LIMIT)
            self.assertLess(rules["score"], 4)
        self.assertEqual(stats["replies within the word limit"], 1)
        self.assertEqual(stats["replies with a wrong fact or verdict"], 1)
        self.assertEqual(contrast_pairs([row], pairs)[1]["rejected"], wrong)

    def test_shorter_pairs_differ_in_length_and_contain_no_reply_within_the_limit(self):
        row = row_with("yes")
        item, order = row["orders"][0]["item"], row["orders"][0]["id"]
        facts = (
            f"The {item} is in order {order}, which has shipped with North Parcel. The "
            f"carrier estimates delivery on {estimate(row)}. An estimate is not a guarantee, "
            "so the date can still change"
        )
        shorter, longer = (
            f"Yes. {facts}.",
            f"Yes. {facts} while the parcel is on its way to you.",
        )
        close = f"Yes. {facts} at any time."
        within = f"Yes. The carrier estimates {estimate(row)}."
        late = f"{facts} while the parcel is on its way to you."
        replies = [
            {
                "id": f"{row['id']}@model",
                "candidates": [longer, within, close, shorter, late],
            }
        ]
        pairs, stats = shorter_pairs([row], replies)
        self.assertEqual(
            [(p["chosen"], p["rejected"]) for p in pairs], [(shorter, longer)]
        )
        for reply in (shorter, longer):
            rules = judge_reply(row, reply)["preference"]
            self.assertTrue(rules["verdict_first"])
            self.assertGreater(rules["words"], WORD_LIMIT)
        self.assertEqual(stats["replies within the word limit"], 1)
        self.assertEqual(stats["replies that do not answer first"], 1)
        # Two replies of nearly the same length say nothing about length.
        replies = [{"id": f"{row['id']}@model", "candidates": [close, shorter]}]
        self.assertEqual(shorter_pairs([row], replies)[0], [])

    def test_compare_samples_counts_prompts_where_the_samples_differ_in_a_rule(self):
        row = row_with("yes")
        item = row["orders"][0]["item"]
        report = f"Your {item} has shipped. The carrier estimates delivery on {estimate(row)}."
        answer = f"Yes. {report}"
        replies = [{"id": f"{row['id']}@model", "candidates": [report, answer]}]
        result = compare_samples([row], replies)
        self.assertEqual((result["prompts"], result["samples"]), (1, 2))
        self.assertEqual(
            result["prompts_by_rule"],
            {
                "facts correct": {"none": 0, "some": 0, "all": 1},
                "verdict first": {"none": 0, "some": 1, "all": 0},
                "within the word limit": {"none": 0, "some": 0, "all": 1},
            },
        )
        self.assertEqual(result["mean_words_between_shortest_and_longest"], 1)
        replies[0]["candidates"] = [report]
        result = compare_samples([row], replies)
        self.assertEqual(result["prompts_by_rule"]["verdict first"]["none"], 1)


if __name__ == "__main__":
    unittest.main()
