"""Two-rank offline Engine.score comparison with Qwen/Qwen2.5-0.5B."""

import argparse
import hashlib
import inspect
import json
import statistics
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


def main(model_path, out, trials):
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
    batches = {n: inputs(model_path, n) for n in [1, 27, 28, 64, 128, 256, 512]}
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
                seconds = []
                kwargs = dict(
                    params, apply_softmax=soft, temperature=0.7 if soft else 1.0
                )
                reference = None
                for iteration in range(-3, trials):
                    start = time.perf_counter()
                    result = engine.score(**kwargs)
                    elapsed = time.perf_counter() - start
                    if iteration < 0:
                        continue
                    seconds.append(elapsed)
                    assert len(result.scores) == 1
                    top = torch.tensor(result.scores[0], dtype=torch.float64)
                    assert top.shape == (n, 2) and torch.isfinite(top).all()
                    assert (top >= 0).all() and (top <= 1).all()
                    if soft:
                        torch.testing.assert_close(
                            top.sum(1),
                            torch.ones(n, dtype=torch.float64),
                            atol=2e-6,
                            rtol=0,
                        )
                    if reference is None:
                        reference = top
                    else:
                        torch.testing.assert_close(reference, top, rtol=2e-5, atol=1e-9)
                length = len(params["query"]) + len(params["items"][0])
                print(
                    "ok",
                    n,
                    length,
                    soft,
                    round(1000 * statistics.median(seconds), 3),
                    flush=True,
                )
                data["cases"].append(
                    dict(
                        counts=[n],
                        softmax=soft,
                        seconds=seconds,
                        prompt_tokens=length,
                        scores=reference.tolist(),
                    )
                )
    finally:
        engine.shutdown()
    out.write_text(json.dumps(data) + "\n")
    print("PASS", len(data["cases"]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--trials", type=int, default=13)
    args = ap.parse_args()
    main(args.model, args.out, args.trials)
