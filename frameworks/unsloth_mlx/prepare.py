"""Record expected prompt and reply token hashes for both data splits."""

import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

from posttrain.data import read_rows, save_json, sha256
from posttrain.encode import IGNORE, encode


def token_hash(prefix, chosen, rejected):
    return hashlib.sha256(
        json.dumps(
            [list(prefix), list(chosen), list(rejected)], separators=(",", ":")
        ).encode()
    ).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "train", "valid", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    records = {}
    for split, path in (("train", args.train), ("valid", args.valid)):
        rows = read_rows(path)
        hashes = []
        for row in rows:
            first_prefix = None
            completions = []
            for side in ("chosen", "rejected"):
                msgs = [*row["messages"], {"role": "assistant", "content": row[side]}]
                ids, labels = encode(
                    tokenizer,
                    {**row, "messages": msgs},
                    2048,
                    {"enable_thinking": False},
                    only_last=True,
                )
                reply = [x for x in labels if x != IGNORE]
                prefix = ids[: labels.index(reply[0])]
                completions.append(reply)
                if side == "chosen":
                    first_prefix = prefix
                elif first_prefix != prefix:
                    raise ValueError(f"{row['id']}: branches have different prompts")
            hashes.append(token_hash(prefix, *completions))
        records[split] = {"sha256": sha256(path), "tokens": hashes}
    save_json(args.out, records)


if __name__ == "__main__":
    main()
