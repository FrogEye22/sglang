"""Cross-check the request order and output scores against separate engine processes."""

import argparse
import csv
import json
import statistics as st
from pathlib import Path


def read(path):
    return path, json.loads(path.read_text())


def analyze(paired, base, new):
    pp, obj = read(paired)
    refs = {k: read(p)[1] for k, p in [("base", base), ("new", new)]}
    assert all(s["weights"] == obj["weights"] for s in refs.values())
    assert (
        obj["logits"] == refs["new"]["logits"] and obj["base"] == refs["base"]["logits"]
    )
    order = []
    for item in obj["cases"]:
        order += [
            [version, item["counts"]] for version in ("base", "new", "new", "base")
        ] * 11
    assert len(order) == obj["verified_calls_per_rank"] == 616
    for rank in [0, 1]:
        assert json.loads(Path(str(pp) + f".rank{rank}.json").read_text()) == order
    rows = []
    for i, case in enumerate(obj["cases"]):
        errors = {}
        for key in ["base", "new"]:
            ref = refs[key]["cases"][i]
            assert ref["softmax"] == case["softmax"] and ref["counts"] == case["counts"]
            errors[key] = max(
                abs(a - b)
                for reference_row, paired_row in zip(
                    ref["scores"], case["scores"][key], strict=True
                )
                for a, b in zip(reference_row, paired_row, strict=True)
            )
        base_times, new_times = [case["seconds"][v] for v in ("base", "new")]
        assert len(base_times) == len(new_times) == 18
        b, a = [st.median(vals) * 1000 for vals in (base_times, new_times)]
        deltas = [
            1000 * (sum(base_times[t : t + 2]) - sum(new_times[t : t + 2])) / 2
            for t in range(0, 18, 2)
        ]
        rows.append(
            dict(
                positions=case["counts"][0],
                softmax=case["softmax"],
                prompt_tokens=case["prompt_tokens"],
                base_ms=b,
                new_ms=a,
                speedup=b / a,
                blocks_faster=sum(d > 0 for d in deltas),
                blocks=len(deltas),
                median_block_saving_ms=st.median(deltas),
                max_vs_separate_process=max(errors.values()),
            )
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paired", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = analyze(args.paired, args.base, args.new)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(
        "Largest difference from separate engine processes",
        max(r["max_vs_separate_process"] for r in rows),
    )
    for r in rows:
        print(
            r["positions"],
            r["softmax"],
            *(
                round(r[k], 3)
                for k in [
                    "base_ms",
                    "new_ms",
                    "speedup",
                    "blocks_faster",
                    "median_block_saving_ms",
                ]
            ),
        )
