"""Keep the shuffled split fixed across policies and training seeds."""

from random import Random

from posttrain.data import write_rows

from . import DATA, source, terms

rows = [{"id": q["query_id"], "turns": [q["query"]]} for q in source("query")]
if len({tuple(sorted(terms(r["turns"][0]))) for r in rows}) != len(rows):
    raise ValueError("Queries share a set of search terms")
Random(58).shuffle(rows)
for name, split in (
    ("dev", rows[:24]),
    ("train", rows[24:264]),
    ("valid", rows[264:320]),
    ("test", rows[320:]),
):
    write_rows(DATA / f"{name}.jsonl", split)
    print(f"{name}: {len(split)}")
