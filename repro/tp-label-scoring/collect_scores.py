"""Recompute paired TP timing statistics and verify source and rank integrity."""

import argparse
import csv
import json
import statistics
from pathlib import Path


def line_records(path):
    return list(map(json.loads, path.read_text().splitlines()))


def ranks(root, stage):
    streams = [line_records(root / f"{stage}-rank{rank}.jsonl") for rank in (0, 1)]
    assert all(
        s[0]["kind"] == "env" and s[-1] == dict(kind="complete", rank=i, stage=stage)
        for i, s in enumerate(streams)
    )
    for a, b in zip(*streams, strict=True):
        assert a["rank"] == 0 and b["rank"] == 1
        for k in set(a) | set(b):
            if k not in ("rank", "samples", "message", "peak_mib"):
                assert a[k] == b[k], (stage, k)
    return streams


def summary(root):
    output = {}
    stages = {
        stage: ranks(root, stage)
        for stage in ("bench", "check", "consumer", "capacity")
        if (root / f"{stage}-rank0.jsonl").exists()
    }
    info = stages["bench"][0][0]
    assert all(
        s[0]["backend"] == "nccl"
        and s[0]["world"] == 2
        and all(s[0][k] == info[k] for k in ("base", "patched", "processor"))
        for stageset in stages.values()
        for s in stageset
    )
    output["sources"] = {k: info[k] for k in ("base", "patched", "processor")}
    output["environment"] = {
        k: v
        for k, v in info.items()
        if k not in ("kind", "rank", "base", "patched", "processor")
    }
    if "check" in stages:
        stream = stages["check"][0]
        tests = [s for s in stream if s["kind"] == "parity"]
        edges = [s for s in stream if s["kind"] == "edge"]
        assert len(tests) == 12 and len(edges) == 5
        assert all(t["top1_equal"] and t["max_vs_fp64"] < 2e-5 for t in tests)
        opts = [s for s in stream if s["kind"] in ("fallback", "masked")]
        assert len(opts) == 21 and all(t["ok"] for t in opts)
        output["parity"] = dict(
            cases=len(tests),
            max_abs_vs_main=max(t["max_vs_baseline"] for t in tests),
            max_abs_vs_fp64=max(t["max_vs_fp64"] for t in tests),
            top1_equal=True,
            edges={r["case"]: r["error"] for r in edges},
            other_cases=len(opts),
        )
    if "consumer" in stages:
        rows = [
            s
            for s in stages["consumer"][0]
            if s["kind"] == "consumer" and s["version"] == "new"
        ]
        assert len(rows) == 4 and all(
            s["items"] == 65 and s["all_gather_bytes"] == [s["positions"] * 24]
            for s in rows
        )
        output["consumer"] = [
            {
                k: v
                for k, v in row.items()
                if k not in ("digest", "version", "kind", "rank")
            }
            for row in rows
        ]
    rows = []
    for a, b in zip(*stages["bench"], strict=True):
        if a["kind"] != "bench":
            continue
        assert a["top1_equal"] and a["error"] < 2e-5
        rec = {
            k: a[k]
            for k in (
                "mode",
                "rows",
                "labels",
                "vocab",
                "hidden",
                "local_width",
                "error",
                "top1_equal",
            )
        }
        rec["trials"] = len(a["samples"]["base"])
        for v in ("base", "new"):
            samples = list(zip(a["samples"][v], b["samples"][v], strict=True))
            assert len(samples) == rec["trials"]
            times = [max(x[0], y[0]) for x, y in samples]
            rec[v + "_ms"] = statistics.median(times)
            rec[v + "_incremental_mib"] = max(m[2] for p in samples for m in p)
            rec[v + "_gather_bytes"] = a["collectives"][v][0][2]
            rec[v + "_rank_max_ms"] = times
        rec["speedup"] = rec["base_ms"] / rec["new_ms"]
        rec["sharded"] = rec["rows"] * rec["local_width"] >= 2**21
        assert rec["base_gather_bytes"] == rec["rows"] * rec["local_width"] * 2
        assert rec["new_gather_bytes"] == (
            4 * rec["rows"] * (rec["labels"] + 2)
            if rec["sharded"]
            else rec["base_gather_bytes"]
        )
        assert rec["sharded"] or rec["error"] == 0
        rows.append(rec)
    assert len(rows) == 13
    output["bench"] = rows
    cap = []
    for a, b in zip(*stages["capacity"], strict=True):
        if a["kind"] == "capacity":
            item = dict(
                rows=a["rows"], version=a["ver"], status=[x["result"] for x in (a, b)]
            )
            if a["result"] == "success":
                assert a["finite"] and b["finite"]
                item["peak_mib_by_rank"] = [a["peak_mib"], b["peak_mib"]]
            else:
                assert a["ver"] == "base" and all(
                    "out of memory" in m["message"] for m in (a, b)
                )
            cap.append(item)
        elif a["kind"] == "capacity_parity":
            assert a["top1_equal"] and a["error"] < 2e-5
            output["capacity_parity"] = {
                k: v for k, v in a.items() if k not in ("rank", "kind")
            }
    assert "capacity_parity" in output and len(cap) == 2
    output["capacity"] = cap
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = [summary(root) for root in args.paths]
    assert all(
        s["sources"] == result[0]["sources"]
        and s["environment"] == result[0]["environment"]
        for s in result
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    with args.out.with_suffix(".csv").open("w", newline="") as f:
        fields = [k for k in result[0]["bench"][0] if not k.endswith("_rank_max_ms")]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for s in result:
            writer.writerows(s["bench"])
    for s in result:
        print("trials", s["bench"][0]["trials"], s["capacity_parity"])
        for r in s["bench"]:
            print(
                r["mode"],
                r["rows"],
                r["labels"],
                *(
                    round(r[k], 4)
                    for k in [
                        "base_ms",
                        "new_ms",
                        "speedup",
                        "base_incremental_mib",
                        "new_incremental_mib",
                    ]
                ),
                r["base_gather_bytes"],
                r["new_gather_bytes"],
            )
