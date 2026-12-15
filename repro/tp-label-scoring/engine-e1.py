"""Offline two-rank Engine.score correctness probe. Use a shared local checkpoint."""

import argparse
import hashlib
import json
import time
from pathlib import Path


def build(model_path):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    torch.manual_seed(34529)
    cfg = LlamaConfig(
        vocab_size=65536,
        hidden_size=256,
        intermediate_size=768,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        tie_word_embeddings=False,
    )
    net = LlamaForCausalLM(cfg).to(torch.bfloat16).eval()
    net.save_pretrained(model_path)
    voc = {f"word{i}": i for i in range(cfg.vocab_size)}
    tok = Tokenizer(models.WordLevel(voc, unk_token="word3"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="word0",
        bos_token="word1",
        eos_token="word2",
        unk_token="word3",
        model_max_length=2048,
    )
    tokenizer.save_pretrained(model_path)
    print("model ready", flush=True)


def run(args):
    import inspect

    import sglang as sgl
    import torch
    from sglang.srt.layers.logits_processor import LogitsProcessor

    if not (args.model / "config.json").exists():
        build(args.model)

    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    data = dict(
        logits=sha(inspect.getfile(LogitsProcessor)),
        weights=sha(args.model / "model.safetensors"),
        cases=[],
    )
    print("sources", data, flush=True)
    engine = sgl.Engine(
        model_path=str(args.model.resolve()),
        tp_size=2,
        disable_radix_cache=True,
        chunked_prefill_size=-1,
        cuda_graph_config={
            "decode": {"backend": "disabled"},
            "prefill": {"backend": "disabled"},
        },
        attention_backend="triton",
        sampling_backend="pytorch",
        grammar_backend="none",
        dtype="bfloat16",
        disable_custom_all_reduce=True,
        mem_fraction_static=0.35,
        max_total_tokens=8192,
        max_running_requests=16,
        random_seed=348,
        log_level="warning",
    )
    try:
        for counts in [[1], [63], [64], [127], [65, 72], [256], [512]]:
            query = [1, 118, 29]
            items = [
                [entry for i in range(n) for entry in (500 + 37 * j + i, 42)]
                for j, n in enumerate(counts)
            ]
            labels = [65535, 4, 32768, 17]
            for soft in (False, True):
                started = time.perf_counter()
                result = engine.score(
                    query=query,
                    items=items,
                    label_token_ids=labels,
                    apply_softmax=soft,
                    score_extraction_token_id=42,
                    temperature=0.7 if soft else 1.0,
                )
                dt = time.perf_counter() - started
                assert len(result.scores) == len(counts)
                assert all(
                    len(scores) == n
                    for scores, n in zip(result.scores, counts, strict=True)
                )
                flat = torch.tensor(
                    [row for seq in result.scores for row in seq], dtype=torch.float64
                )
                assert (
                    flat.shape == (sum(counts), len(labels)) and flat.isfinite().all()
                )
                assert (flat > 0).all() and (flat < 1).all()
                if soft:
                    torch.testing.assert_close(
                        flat.sum(-1),
                        torch.ones(len(flat), dtype=torch.float64),
                        atol=2e-6,
                        rtol=0,
                    )
                print("ok", counts, soft, flat[0].tolist(), flush=True)
                data["cases"].append(
                    dict(counts=counts, softmax=soft, seconds=dt, scores=flat.tolist())
                )
    finally:
        engine.shutdown()
    args.out.write_text(json.dumps(data) + "\n")
    print("PASS", len(data["cases"]), flush=True)


def compare(baseline, candidate):
    import torch

    b = json.loads(baseline.read_text())
    a = json.loads(candidate.read_text())
    assert b["weights"] == a["weights"] and b["logits"] != a["logits"]
    result = []
    for before, after in zip(b["cases"], a["cases"], strict=True):
        assert (
            before["counts"] == after["counts"]
            and before["softmax"] == after["softmax"]
        )
        x, y = (torch.tensor(z["scores"], dtype=torch.float64) for z in [before, after])
        torch.testing.assert_close(x, y, atol=1e-9, rtol=1e-5)
        result.append(
            dict(
                counts=after["counts"],
                softmax=after["softmax"],
                max_error=float((x - y).abs().max()),
                max_relative=float(((x - y) / x).abs().max()),
                top1_mismatches=int((x.argmax(-1) != y.argmax(-1)).sum()),
            )
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("fixture"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.compare:
        compare(args.compare, args.out)
    else:
        run(args)
