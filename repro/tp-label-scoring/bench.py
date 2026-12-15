"""Compare the two scoring paths inside SGLang with real vocab shards and NCCL.
Run under torchrun, in a SGLang environment. No checkpoint or serving process needed.
"""

import argparse
import faulthandler
import gc
import hashlib
import importlib.util
import inspect
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from sglang.srt.distributed import parallel_state as ps
from sglang.srt.layers.dp_attention import initialize_dp_attention
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.logprob_processor import get_sharded_score_logprobs
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel, get_server_args
from sglang.test.test_utils import publish_build_topology


def digest(t):
    return hashlib.sha256(
        t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


def filehash(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


parser = argparse.ArgumentParser()
parser.add_argument(
    "--base", type=Path, required=True, help="Unmodified upstream logits_processor.py"
)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--stage", choices=["check", "bench", "capacity"], default="check")
parser.add_argument("--rows", type=int, default=12288)
parser.add_argument("--trials", type=int, default=9)
args = parser.parse_args()
rank, world, device_id = map(
    lambda x: int(os.environ[x]), ("RANK", "WORLD_SIZE", "LOCAL_RANK")
)
torch.cuda.set_device(device_id)
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False
device = torch.device("cuda", device_id)
args.out.mkdir(exist_ok=True, parents=True)
log = (args.out / f"{args.stage}-rank{rank}.jsonl").open("x", buffering=1)


def emit(kind, **kw):
    record = dict(kind=kind, rank=rank, **kw)
    print(json.dumps(record), file=log, flush=True)
    if rank == 0:
        print(json.dumps(record)[:490], flush=True)


def upstream(path):
    spec = importlib.util.spec_from_file_location("score_reference", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.LogitsProcessor


faulthandler.dump_traceback_later(50, repeat=True)
Base = upstream(args.base)
publish_build_topology(
    world_rank=rank,
    tp_size=world,
    attn_dp_size=1,
    device="cuda",
    disable_custom_all_reduce=True,
)
ps.set_custom_all_reduce(False)
ps.init_distributed_environment(
    world_size=world,
    rank=rank,
    local_rank=device_id,
    distributed_init_method="env://",
    backend="nccl",
    timeout=150,
)
ps.initialize_model_parallel()
initialize_dp_attention(get_server_args())
faulthandler.cancel_dump_traceback_later()
pg = get_parallel().tp_group
assert world == pg.world_size and world >= 2
emit(
    "env",
    world=world,
    device=torch.cuda.get_device_name(device),
    total_mib=torch.cuda.get_device_properties(device).total_memory / 2**20,
    torch=torch.__version__,
    triton=__import__("triton").__version__,
    cuda=torch.version.cuda,
    nccl=torch.cuda.nccl.version(),
    base=filehash(args.base),
    patched=filehash(inspect.getfile(LogitsProcessor)),
    processor=filehash(inspect.getfile(get_sharded_score_logprobs)),
    group=type(pg).__name__,
    backend=dist.get_backend(pg.device_group),
)


def fixture(vocab, hidden, dtype, scale=None):
    with torch.device(device):
        head = ParallelLMHead(vocab, hidden, params_dtype=dtype)
    g = torch.Generator(device=device).manual_seed(1024 + rank)
    head.weight.normal_(std=hidden**-0.5, generator=g)
    head.weight[head.shard_indices.num_org_elements :].fill_(1e3)
    cfg = SimpleNamespace(vocab_size=vocab)
    base = Base(cfg, logit_scale=scale)
    new = LogitsProcessor(cfg, logit_scale=scale)
    assert head.tp_group is pg and new.do_tensor_parallel_all_gather
    assert new.input_logprob_processor.enable_fast_input_logprobs
    return head, base, new


def inputs(counts, labels, hidden, dtype, mode, top=0):
    # Score alternating positions within each sequence. The delimiter path scores one row earlier.
    lens = [2 * x + 1 for x in counts]
    nr = sum(lens)
    indices = [torch.arange(1, 2 * c + 1, 2, dtype=torch.long) for c in counts]
    chosen = torch.cat(
        [ix + sum(lens[:i]) - int(mode == "mis") for i, ix in enumerate(indices)]
    ).to(device)
    g = torch.Generator(device=device).manual_seed(23015 + nr)
    states = torch.randn((nr, hidden), dtype=dtype, device=device, generator=g)
    toks = torch.arange(nr, device=device, dtype=torch.long)
    seq = torch.tensor(lens, device=device, dtype=torch.int32)
    fb = ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=len(lens),
        input_ids=toks,
        req_pool_indices=torch.arange(len(lens), device=device),
        seq_lens=seq,
        out_cache_loc=toks,
        seq_lens_sum=nr,
        is_prefill_only=True,
        return_logprob=True,
        top_logprobs_nums=[top] * len(lens),
        token_ids_logprobs=labels,
        extend_seq_lens=seq,
        extend_seq_lens_cpu=lens,
        extend_logprob_start_lens_cpu=[0] * len(lens),
        extend_prefix_lens_cpu=[0] * len(lens),
        token_indices_to_pool=indices if mode == "anchor" else None,
        multi_item_delimiter_indices=indices if mode == "mis" else None,
    )
    return (toks, states, fb), chosen


def step(op, head, case):
    x, h, fb = case
    return op(x, h, head, fb)


def labels_of(out):
    return torch.cat(out.input_token_ids_logprobs_val)


def gather_ref(logits):
    parts = [torch.empty_like(logits) for _ in range(world)]
    dist.all_gather(parts, logits.contiguous())
    return torch.cat(parts, dim=-1)


def close(got, ref):
    torch.testing.assert_close(got.double(), ref.double(), atol=2e-5, rtol=1e-6)
    delta = (got.double() - ref.double()).abs()
    return torch.nan_to_num(delta, nan=0).max().item()


def check():
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        for vocab in [1009, 151933]:
            hidden = 128 if vocab == 1009 else 256
            head, base, new = fixture(vocab, hidden, dtype, scale=0.875)
            w = head.num_embeddings_per_partition
            ids = [vocab - 1, 0, w, w - 1, w, 5]
            for mode in ("mis", "anchor"):
                counts = [3, 1, 7] if vocab == 1009 else [13, 17, 35]
                case, picked = inputs(counts, [ids] * 3, hidden, dtype, mode)
                before = step(base, head, case)
                after = step(new, head, case)
                assert after.next_token_logits is None
                assert (
                    after.input_token_ids_logprobs_idx
                    == before.input_token_ids_logprobs_idx
                    == [[ids] * c for c in counts]
                )
                assert torch.equal(
                    before.input_token_logprobs, after.input_token_logprobs
                )
                assert all(
                    x.shape == (c, len(ids))
                    for x, c in zip(after.input_token_ids_logprobs_val, counts)
                )
                x = labels_of(after)
                y = labels_of(before)
                local = (case[1][picked] @ head.weight.T).mul_(0.875)
                ref = gather_ref(local)[:, :vocab].double().log_softmax(-1)[:, ids]
                emit(
                    "parity",
                    mode=mode,
                    dtype=str(dtype),
                    vocab=vocab,
                    rows=sum(counts),
                    max_vs_baseline=close(x, y),
                    max_vs_fp64=close(x, ref),
                    digest=digest(x),
                    top1_equal=bool(torch.equal(x.argmax(-1), ref.argmax(-1))),
                )
                del ref, after, before
            if vocab == 151933:
                for kind in [
                    "ragged",
                    "top",
                    "softcap",
                    "masked",
                    "optout",
                    "reordered",
                    "empty_rows",
                ]:
                    counts = [41, 23] if kind != "empty_rows" else [64, 0]
                    labels = (
                        [ids, ids[:3]]
                        if kind == "ragged"
                        else [ids, ids[::-1]]
                        if kind == "reordered"
                        else [ids, ids]
                    )
                    case, _ = inputs(
                        counts,
                        labels,
                        hidden,
                        dtype,
                        "anchor",
                        top=3 if kind == "top" else 0,
                    )
                    for proc in (base, new):
                        proc.final_logit_softcapping = (
                            3.0 if kind == "softcap" else None
                        )
                        proc.valid_vocab_size = w - 1 if kind == "masked" else None
                        proc.input_logprob_processor.enable_fast_input_logprobs = (
                            kind != "optout"
                        )
                    a = step(base, head, case)
                    b = step(new, head, case)
                    assert (
                        a.input_token_ids_logprobs_idx == b.input_token_ids_logprobs_idx
                    )
                    for left, right in zip(
                        a.input_token_ids_logprobs_val, b.input_token_ids_logprobs_val
                    ):
                        if isinstance(left, list):
                            assert right == left == []
                        elif kind == "masked":
                            close(left, right)
                        else:
                            assert torch.equal(left, right)
                    if kind == "top":
                        assert (
                            a.input_top_logprobs_idx == b.input_top_logprobs_idx
                            and a.input_top_logprobs_val == b.input_top_logprobs_val
                        )
                    emit(
                        "fallback" if kind != "masked" else "masked",
                        case=kind,
                        dtype=str(dtype),
                        ok=True,
                    )
            del head, base, new
    for mode in ["offset", "remote_max", "pad_rank", "masked_shard", "strided"]:
        width = 1111
        valid = (
            (0 if rank == world - 1 else width)
            if mode == "pad_rank"
            else (width - 3 if rank == world - 1 else width)
        )
        a = torch.randn(
            (9, 2 * width),
            generator=torch.Generator(device=device).manual_seed(54 + rank),
            device=device,
        )[:, ::2]
        if mode == "offset":
            a.fill_(1.0e8)
        if mode == "remote_max" and rank == 1:
            a[:, 35] = 42
        if mode == "masked_shard" and rank == 0:
            a[:] = -torch.inf
        a[:, valid:] = 1.0e12
        saved = a.clone()
        ids = [0, 17, 2, 17, width + 2]
        x = get_sharded_score_logprobs(
            a, label_ids=ids, start=rank * width, valid=valid, tp_group=pg
        )
        assert torch.equal(a, saved)
        saved[:, valid:] = -torch.inf
        ref = gather_ref(saved).double().log_softmax(-1)[:, ids]
        emit("edge", case=mode, error=close(x, ref), digest=digest(x))


def timing(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    result = fn()
    end.record()
    end.synchronize()
    elapsed = start.elapsed_time(end)
    peak = torch.cuda.max_memory_allocated() / 2**20
    return result, [elapsed, peak, peak - before / 2**20]


def record_exchange(op, head, case):
    calls = []
    orig = pg.all_gather

    def observe(x, *a, **kw):
        calls.append([list(x.shape), str(x.dtype), x.nbytes])
        return orig(x, *a, **kw)

    with patch.object(pg, "all_gather", observe):
        step(op, head, case)
    return calls


def bench():
    vocab = 151936
    hidden = 2048
    dtype = torch.bfloat16
    head, base, new = fixture(vocab, hidden, dtype)
    for mode, rows, k in [
        ("anchor", 1, 2),
        ("anchor", 8, 2),
        ("mis", 16, 2),
        ("anchor", 27, 2),
        ("anchor", 28, 2),
        ("anchor", 32, 2),
        ("mis", 64, 2),
        ("anchor", 128, 2),
        ("mis", 512, 2),
        ("anchor", 512, 2),
        ("anchor", 512, 32),
        ("mis", 2048, 2),
        ("anchor", 4096, 2),
    ]:
        ids = [37, vocab - 23] + list(range(k - 2))
        counts = [rows] if rows <= 64 else [64] * (rows // 64)
        case, _ = inputs(counts, [ids] * len(counts), hidden, dtype, mode)
        outputs = {}
        samples = {"base": [], "new": []}
        for trial in range(-3, args.trials):
            versions = [("base", base), ("new", new)]
            if trial % 2:
                versions.reverse()
            for ver, op in versions:
                dist.barrier()
                res, measure = timing(lambda: step(op, head, case))
                if trial >= 0:
                    samples[ver].append(measure)
                if trial == 0:
                    outputs[ver] = labels_of(res)
                del res
        delta = close(outputs["base"], outputs["new"])
        assert torch.equal(outputs["base"].argmax(-1), outputs["new"].argmax(-1))
        collectives = {
            key: record_exchange(proc, head, case)
            for key, proc in [("base", base), ("new", new)]
        }
        if world == 2:
            # The score shard is 75,968 columns, so 28 rows exceed 4 MiB.
            assert len(collectives["base"]) == len(collectives["new"]) == 1
            assert (
                collectives["base"][0][2]
                == rows * head.num_embeddings_per_partition * 2
            )
            if rows * head.num_embeddings_per_partition < 2**21:
                assert collectives["new"] == collectives["base"]
                assert delta == 0
            else:
                assert collectives["new"][0][2] == 4 * rows * (k + 2)
        emit(
            "bench",
            mode=mode,
            rows=rows,
            labels=k,
            vocab=vocab,
            hidden=hidden,
            collectives=collectives,
            samples=samples,
            error=delta,
            digest=digest(outputs["new"]),
            top1_equal=True,
            local_width=head.num_embeddings_per_partition,
        )
        del outputs
        torch.cuda.empty_cache()


def capacity():
    vocab = 151936
    hidden = 2048
    dtype = torch.bfloat16
    head, base, new = fixture(vocab, hidden, dtype)
    case, _ = inputs([args.rows], [[77, vocab - 17]], hidden, dtype, "anchor")
    results = {}
    # Start the dense reference with the entire allocator free.
    for ver, op in [("base", base), ("new", new)]:
        gc.collect()
        torch.cuda.empty_cache()
        dist.barrier()
        try:
            result, metrics = timing(lambda: step(op, head, case))
            vals = labels_of(result)
            assert vals.isfinite().all()
            results[ver] = vals.cpu()
            emit(
                "capacity",
                mode="anchor",
                rows=args.rows,
                ver=ver,
                peak_mib=metrics[1],
                result="success",
                finite=bool(vals.isfinite().all()),
                digest=digest(vals),
            )
            del vals, result
        except torch.cuda.OutOfMemoryError as exc:
            emit(
                "capacity",
                mode="anchor",
                rows=args.rows,
                ver=ver,
                result="oom",
                message=str(exc)[:220],
            )
        torch.cuda.empty_cache()
    dist.barrier()
    assert "new" in results
    if "base" not in results:
        # Same hidden states, weights and anchor indices as the failed call.
        fb = case[2]
        full_indices = fb.token_indices_to_pool
        parts = []
        for block in full_indices[0].split(512):
            fb.token_indices_to_pool = [block]
            parts.append(labels_of(step(base, head, case)).cpu())
        fb.token_indices_to_pool = full_indices
        results["chunked"] = torch.cat(parts)
    reference = "base" if "base" in results else "chunked"
    err = close(results["new"], results[reference])
    torch.testing.assert_close(results["new"].argmax(-1), results[reference].argmax(-1))
    emit(
        "capacity_parity",
        reference=reference,
        rows=args.rows,
        top1_equal=True,
        error=err,
        compared=results["new"].numel(),
    )


{"check": check, "bench": bench, "capacity": capacity}[args.stage]()
emit("complete", stage=args.stage)
dist.destroy_process_group()
