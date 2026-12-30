"""Choose search terms. The model sees only the shopper's words."""

import csv
import math
import re
import sqlite3
from collections import defaultdict
from functools import cache
from pathlib import Path

from posttrain.data import sha256

DATA = Path("run/wands")
HASHES = {
    "query": "63b61660560fecc33ec490804c7e2b81402ee3e7c31a9cbb5e03736639f68e95",
    "label": "c11fe81ad62f17f56f316b0ec9630ebe8fbe1393578cb0ca4f05c17253a180ef",
    "product": "d993926254572e6eba96c8fd87cc549a17fb91ad3748308036eee4cf92b10ac6",
}
PROMPT = (
    "Rewrite the shopper's search for a home goods catalog. Every word in your "
    "query must appear in the product title or category. The engine handles "
    "plurals. Choose keywords that will put close matches in the first ten "
    "results. Keep distinguishing details. Drop unnecessary words. "
    "Return only the search query."
)


def source(name):
    path = DATA / f"{name}.csv"
    if sha256(path) != HASHES[name]:
        raise ValueError(f"Unexpected WANDS file: {path}")
    with path.open(encoding="utf-8") as file:
        yield from csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE)


def judgments(rows):
    labels: dict[str, dict[int, int]] = defaultdict(dict)
    conflicts = set()
    for row in rows:
        key, product = row["query_id"], int(row["product_id"])
        gain = {"Exact": 3, "Partial": 1, "Irrelevant": 0}[row["label"]]
        if labels[key].setdefault(product, gain) != gain:
            conflicts.add((key, product))
    for key, product in conflicts:
        del labels[key][product]
    return dict(labels)


def index(products):
    db = sqlite3.connect(":memory:")
    db.execute(
        "CREATE VIRTUAL TABLE products USING fts5(title, category, tokenize='porter unicode61')"
    )
    db.executemany(
        "INSERT INTO products(rowid, title, category) VALUES (?, ?, ?)", products
    )
    return db


@cache
def catalog():
    db = index(
        (int(p["product_id"]), p["product_name"], p["product_class"])
        for p in source("product")
    )
    return db, judgments(source("label"))


def terms(query):
    return list(dict.fromkeys(re.findall(r"[^\W_]+", query.casefold())))


def dcg(gains):
    return math.fsum((g or 0) / math.log2(rank + 2) for rank, g in enumerate(gains))


def score(db, labels, query, *, any_word=False):
    # Quote each word. A model cannot inject FTS operators or choose columns.
    separator = " OR " if any_word else " AND "
    expression = separator.join(f'"{word}"' for word in terms(query))
    hits = []
    if expression:
        matches = db.execute(
            "SELECT rowid FROM products WHERE products MATCH ? ORDER BY rank, rowid LIMIT 10",
            (expression,),
        )
        hits = [i for (i,) in matches]
    # Keep unjudged hits in their real positions. None gets no credit but is
    # distinct from an explicit Irrelevant label in the saved results.
    gains = [labels.get(i) for i in hits]
    ideal = dcg(sorted(labels.values(), reverse=True)[:10])
    first_exact = bool(gains) and gains[0] == 3
    return {
        "reward": dcg(gains) / ideal if ideal else 0.0,
        "passed": first_exact,
        "reasons": [] if first_exact else ["no_exact_first_hit"],
        "products": hits,
        "gains": gains,
    }


def start(row, variant="short"):
    prompts = {
        "plain": PROMPT,
        "short": PROMPT
        + " Use one or two words. Prefer the type of product and one important feature.",
    }
    return [{"role": "system", "content": prompts[variant]}]


def grade(row, turns):
    db, labels = catalog()
    turn = turns[-1]
    query = "" if turn["error"] or turn["calls"] else turn["reply"]
    return score(db, labels[row["id"]], query)
