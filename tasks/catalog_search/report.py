"""Reproduce the learning-rate choice and paired comparisons from saved traces."""

import argparse
import json
from math import isclose
from pathlib import Path
from random import Random
from statistics import fmean, quantiles

from posttrain.data import read_rows, sha256

from . import DATA, catalog, grade, score, terms

SEEDS = (42, 7, 123)
REPEAT = tuple(range(7))
RATES = ("1e-5", "5e-5")
METHODS = ("grpo", "imitate")


def paired(a, b):
    """Resample requests after averaging seeds. Avoid counting one request three times."""
    delta = [x - y for x, y in zip(a, b, strict=True)]
    random = Random(58)
    draws = [fmean(random.choices(delta, k=len(delta))) for _ in range(10_000)]
    cuts = quantiles(draws, n=40, method="inclusive")
    return fmean(delta), cuts[0], cuts[-1]


def crossed(a, b):
    """Resample seed pairs and requests. Each request draw is shared across seeds."""
    delta = [
        [x - y for x, y in zip(left, right, strict=True)]
        for left, right in zip(a, b, strict=True)
    ]
    n = len(delta[0]) if delta else 0
    if not n or any(len(row) != n for row in delta):
        raise ValueError("Expected the same nonempty query set for all seeds")
    random = Random(58)
    draws = []
    for _ in range(10_000):
        rows = random.choices(delta, k=len(delta))
        cols = random.choices(range(n), k=n)
        draws.append(fmean(row[j] for row in rows for j in cols))
    cuts = quantiles(draws, n=40, method="inclusive")
    return fmean(map(fmean, delta)), cuts[0], cuts[-1]


def select(scores):
    return {method: max(RATES, key=lambda lr: scores[method, lr]) for method in METHODS}


def evaluate(root, split, requests, name):
    directory = root / f"{split}-{name}"
    summary = json.loads((directory / "summary.json").read_text())
    rows = read_rows(directory / "traces.jsonl")
    if summary["data_sha256"] != sha256(DATA / f"{split}.jsonl") or [
        r["id"] for r in rows
    ] != [r["id"] for r in requests]:
        raise ValueError(f"{directory} has different queries or a different order")
    for request, trace in zip(requests, rows, strict=True):
        expected = grade(request, trace["turns"])
        saved = trace["verdict"]
        if (
            trace["turns"][0]["user"] != request["turns"][0]
            or any(expected[k] != saved[k] for k in ("products", "gains", "passed"))
            or not isclose(expected["reward"], saved["reward"], abs_tol=1e-12)
        ):
            raise ValueError(f"{directory} cannot reproduce request {trace['id']}")
    return [r["verdict"] for r in rows]


def results(name, verdicts, first=None):
    if first is not None:
        verdicts = retry_empty(first, verdicts)
    rewards = [v["reward"] for v in verdicts]
    gains = [g for v in verdicts for g in v["gains"]]
    print(
        f"{name:20} {fmean(rewards):.5f}  "
        f"{sum(v['passed'] for v in verdicts):3d}   "
        f"{sum(3 in v['gains'] for v in verdicts):3d}   "
        f"{sum(not v['products'] for v in verdicts):3d}   "
        f"{gains.count(None):4d}/{len(gains)}"
    )
    return rewards


def retry_empty(first, second):
    return [a if a["products"] else b for a, b in zip(first, second, strict=True)]


def short_retry(db, labels, requests, literal, positions):
    """Retry each empty search once with a fixed slice of the original terms."""
    outputs = []
    for row, hit in zip(requests, literal, strict=True):
        if not hit["products"]:
            words = terms(row["turns"][0])[positions]
            hit = score(db, labels[row["id"]], " ".join(words))
        outputs.append(hit)
    return outputs


def trim_words(db, labels, requests, literal, *, front):
    """Retry an empty list up to five times, stopping at the first nonempty list."""
    attempts = 0
    outputs = []
    for row, hit in zip(requests, literal, strict=True):
        words = terms(row["turns"][0])
        for _ in range(5):
            if hit["products"] or len(words) <= 1:
                break
            words = words[1:] if front else words[:-1]
            hit = score(db, labels[row["id"]], " ".join(words))
            attempts += 1
        outputs.append(hit)
    return outputs, attempts


def report(root, split, rates, *, retry=False, seeds=SEEDS):
    requests = read_rows(DATA / f"{split}.jsonl")
    db, labels = catalog()
    print(f"\n{split}, {len(requests)} queries, retry only on empty = {retry}")
    print("Setting              nDCG@10  First Hit10 Empty Unjudged/returned")

    def original(any_word):
        return [
            score(db, labels[r["id"]], r["turns"][0], any_word=any_word)
            for r in requests
        ]

    literal = original(False)
    first = literal if retry else None
    controls = {
        "all words": results("all words", literal),
        "any word": results("any word", original(True), first),
        "prompt": results("prompt", evaluate(root, split, requests, "start"), first),
    }
    if retry:
        print("Extra searches with one retry:", sum(not v["products"] for v in literal))
        for count in (1, 2):
            for side, positions in (
                ("first", slice(count)),
                ("last", slice(-count, None)),
            ):
                key = f"{side} {count}"
                short = short_retry(db, labels, requests, literal, positions)
                controls[key] = results(key, short)
        for key, front in (("trim front", True), ("trim end", False)):
            trimmed, calls = trim_words(db, labels, requests, literal, front=front)
            controls[key] = results(key, trimmed)
            print(key, "extra searches:", calls)
    runs = {}
    for method in METHODS:
        candidates = (rates[method],) if rates else RATES
        for rate in candidates:
            scores = []
            for seed in seeds:
                name = f"{method}-{rate}-{seed}"
                scores.append(
                    results(name, evaluate(root, split, requests, name), first)
                )
            runs[method, rate] = scores
    means = {k: [fmean(col) for col in zip(*v, strict=True)] for k, v in runs.items()}
    if not rates:
        for key, values in means.items():
            print(*key, f"{fmean(values):.5f}")
        return select({key: fmean(v) for key, v in means.items()})

    print("\nDifferences in nDCG@10 with paired 95% intervals")
    for method in ("imitate", "grpo"):
        scores = means[method, rates[method]]
        print(f"{method} mean {fmean(scores):.5f}")
        for key, baseline in controls.items():
            diff, lo, hi = paired(scores, baseline)
            print(f"{method} minus {key}: {diff:+.5f} [{lo:+.5f}, {hi:+.5f}]")
        controls[method] = scores
    if split == "test":
        grpo, imitate = (runs[m, rates[m]] for m in METHODS)
        diffs = [fmean(x) - fmean(y) for x, y in zip(grpo, imitate, strict=True)]
        print("GRPO minus imitation by seed:", *(f"{d:+.5f}" for d in diffs))
        diff, lo, hi = crossed(grpo, imitate)
        print(f"Resampling seeds and queries: {diff:+.5f} [{lo:+.5f}, {hi:+.5f}]")
    return rates


def fit_summary(root, rates, *, split="valid", seeds=SEEDS):
    """Report the selected costs and the optional check on tied groups."""
    requests = read_rows(DATA / f"{split}.jsonl")
    print(f"\nFit                  Steps Positive ties  Seconds  Sample  {split}")
    runs = list(rates.items())
    if split == "valid" and (root / "valid-mixed-1e-5-42").exists():
        runs.append(("mixed", "1e-5"))
    for method, rate in runs:
        for seed in seeds:
            name = f"{method}-{rate}-{seed}"
            fit = json.loads((root / name / "run.json").read_text())
            groups = fit["groups"]
            positive = sum(min(g["rewards"]) == max(g["rewards"]) > 0 for g in groups)
            sampling = sum(g["rollout_seconds"] for g in groups)
            result = evaluate(root, split, requests, name)
            print(
                f"{name:20} {fit['steps']:3d}      {positive:3d}         "
                f"{fit['seconds']:5.1f}   {sampling:5.1f}  "
                f"{fmean(t['reward'] for t in result):.5f}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    rates = report(args.root, "valid", None)
    print("Selected", rates)
    fit_summary(args.root, rates)
    if args.test:
        report(args.root, "valid", rates, retry=True)
        report(args.root, "test", rates)
        report(args.root, "test", rates, retry=True)
        if (args.root / "grpo-1e-5-0").exists():
            print("\nAdditional seeds with fixed settings")
            fixed = dict.fromkeys(METHODS, "1e-5")
            fit_summary(args.root, fixed, split="test", seeds=REPEAT)
            report(args.root, "test", fixed, seeds=REPEAT)
            report(args.root, "test", fixed, retry=True, seeds=REPEAT)
