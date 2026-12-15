"""Diagnostic only: alternate the original and candidate anchor methods in two fixed TP workers."""

import argparse
import hashlib
import importlib.util
import inspect
import json
import os
import statistics
import sys
import time
from pathlib import Path


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs(model_path, n):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model_path / "tokenizer.json"))

    def ids(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    anchors = ids("?")
    labels = ids("正确") + ids("错误")
    assert anchors == [30] and labels == [88991, 32100]
    query = ids("请在每个算式末尾回答正确或错误。\n")
    item = []
    for i in range(n):
        a, b = i % 9, (i // 9) % 9
        item.extend(ids(f"{a} + {b} = {(a + b + i % 2) % 10}") + anchors + ids("\n"))
    assert item.count(anchors[0]) == n and anchors[0] not in query
    return dict(
        query=query,
        items=[item],
        label_token_ids=labels,
        score_extraction_token_id=anchors[0],
    )


ORDER = ("base", "new", "new", "base")
WARMUP = 2
BLOCKS = 9
SIZES = (1, 27, 28, 64, 128, 256, 512)
N_CALLS = len(ORDER) * (WARMUP + BLOCKS) * len(SIZES) * 2


def install_dispatch():
    from sglang.srt.layers import logits_processor as lp

    base = Path(os.environ["SCORE_REF"])
    spec = importlib.util.spec_from_file_location("original_score", base)
    original = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = original
    spec.loader.exec_module(original)
    # The engine checks the return type by identity. Both revisions use the same dataclass.
    original.LogitsProcessorOutput = lp.LogitsProcessorOutput
    methods = dict(
        base=original.LogitsProcessor.compute_logprobs_at_positions,
        new=lp.LogitsProcessor.compute_logprobs_at_positions,
    )
    trace = []

    def paired(
        self, input_ids, hidden_states, lm_head, logits_metadata, token_indices_to_pool
    ):
        rank = lm_head.tp_group.rank_in_group
        version = ORDER[len(trace) % len(ORDER)]
        trace.append([version, [len(t) for t in token_indices_to_pool]])
        result = methods[version](
            self,
            input_ids,
            hidden_states,
            lm_head,
            logits_metadata,
            token_indices_to_pool,
        )
        if len(trace) == N_CALLS:
            Path(os.environ["SCORE_OUT"] + f".rank{rank}.json").write_text(
                json.dumps(trace)
            )
        return result

    lp.LogitsProcessor.compute_logprobs_at_positions = paired


def main(model_path, out, base):
    os.environ["SCORE_REF"] = str(base.resolve())
    os.environ["SCORE_OUT"] = str(out.resolve())
    import sglang as sgl
    import torch
    from sglang.srt.layers.logits_processor import LogitsProcessor

    assert not out.exists()
    weights = sha256(model_path / "model.safetensors")
    assert weights == "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342"
    data = dict(
        weights=weights, logits=sha256(inspect.getfile(LogitsProcessor)), cases=[]
    )
    print(data, flush=True)
    batches = {n: inputs(model_path, n) for n in SIZES}
    data["base"] = sha256(base)
    expected = []
    engine = sgl.Engine(
        model_path=str(model_path.resolve()),
        tp_size=2,
        disable_radix_cache=True,
        chunked_prefill_size=-1,
        cuda_graph_config={
            phase: {"backend": "disabled"} for phase in ("decode", "prefill")
        },
        attention_backend="triton",
        sampling_backend="pytorch",
        grammar_backend="none",
        dtype="bfloat16",
        context_length=8192,
        max_total_tokens=16384,
        max_running_requests=8,
        disable_custom_all_reduce=True,
        mem_fraction_static=0.42,
        random_seed=348,
        log_level="warning",
    )
    try:
        for n, params in batches.items():
            for soft in (False, True):
                times = {"base": [], "new": []}
                scores = {}
                kwargs = dict(
                    params, apply_softmax=soft, temperature=0.7 if soft else 1.0
                )
                for trial in range(-WARMUP, BLOCKS):
                    for version in ORDER:
                        expected.append([version, [n]])
                        start = time.perf_counter()
                        result = engine.score(**kwargs)
                        elapsed = time.perf_counter() - start
                        if trial < 0:
                            continue
                        times[version].append(elapsed)
                        assert len(result.scores) == 1
                        got = torch.tensor(result.scores[0], dtype=torch.float64)
                        assert got.shape == (n, 2) and torch.isfinite(got).all()
                        if version not in scores:
                            scores[version] = got.tolist()
                        else:
                            torch.testing.assert_close(
                                got,
                                torch.tensor(scores[version], dtype=torch.float64),
                                rtol=2e-5,
                                atol=1e-9,
                            )
                length = len(params["query"]) + len(params["items"][0])
                b, a = [
                    torch.tensor(scores[k], dtype=torch.float64)
                    for k in ["base", "new"]
                ]
                torch.testing.assert_close(b, a, rtol=2e-5, atol=1e-9)
                assert torch.equal(a.argmax(-1), b.argmax(-1))
                print(
                    "ok",
                    n,
                    soft,
                    *[
                        round(1000 * statistics.median(times[k]), 3)
                        for k in ("base", "new")
                    ],
                    flush=True,
                )
                data["cases"].append(
                    dict(
                        counts=[n],
                        softmax=soft,
                        seconds=times,
                        scores=scores,
                        prompt_tokens=length,
                    )
                )
    finally:
        engine.shutdown()
    for rank in (0, 1):
        assert json.loads(Path(str(out) + f".rank{rank}.json").read_text()) == expected
    data["verified_calls_per_rank"] = len(expected)
    out.write_text(json.dumps(data) + "\n")
    print("PASS", len(expected), flush=True)


if __name__ == "__mp_main__" and "SCORE_REF" in os.environ:
    install_dispatch()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    main(args.model, args.out, args.base)
