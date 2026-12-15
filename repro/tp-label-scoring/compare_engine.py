"""Compare two fresh Engine.score traces including every returned value."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def compare(base, candidate):
    left, right = [json.loads(p.read_text()) for p in (base, candidate)]
    assert left["weights"] == right["weights"] and left["logits"] != right["logits"]
    out = []
    for x, y in zip(left["cases"], right["cases"], strict=True):
        assert x["counts"] == y["counts"] and x["softmax"] == y["softmax"]
        assert len(x["scores"]) == sum(x["counts"])
        errors = []
        relative = []
        flips = 0
        for ref, got in zip(x["scores"], y["scores"], strict=True):
            flips += int(ref.index(max(ref)) != got.index(max(got)))
            for a, b in zip(ref, got, strict=True):
                assert math.isfinite(a) and math.isfinite(b)
                errors.append(abs(b - a))
                if a != 0:
                    relative.append(abs(b - a) / abs(a))
        row = dict(
            positions=sum(x["counts"]),
            softmax=x["softmax"],
            values=len(errors),
            max_absolute_error=max(errors),
            max_relative_error=max(relative, default=0),
            top1_changes=flips,
        )
        if isinstance(x["seconds"], list):
            assert x["prompt_tokens"] == y["prompt_tokens"]
            row["prompt_tokens"] = x["prompt_tokens"]
            assert len(x["seconds"]) == len(y["seconds"])
            row["trials"] = len(x["seconds"])
            for name, trace in [("base", x), ("new", y)]:
                row[name + "_ms"] = statistics.median(trace["seconds"]) * 1000
            row["speedup"] = row["base_ms"] / row["new_ms"]
        out.append(row)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = compare(args.base, args.candidate)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(
        "cases",
        len(rows),
        "values",
        sum(r["values"] for r in rows),
        "top1 changes",
        sum(r["top1_changes"] for r in rows),
        "max absolute error",
        max(r["max_absolute_error"] for r in rows),
        "max relative error",
        max(r["max_relative_error"] for r in rows),
    )
