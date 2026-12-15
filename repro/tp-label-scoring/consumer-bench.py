"""Compare the two scoring paths inside SGLang with real vocab shards and NCCL.
Run under torchrun, in a SGLang environment. No checkpoint or serving process needed.
"""

import argparse
import asyncio
import faulthandler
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
parser.add_argument("--stage", choices=["consumer"], default="consumer")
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
    enable_mis=True,
    disable_radix_cache=True,
    chunked_prefill_size=-1,
    allow_auto_truncate=False,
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


def gather_ref(logits):
    parts = [torch.empty_like(logits) for _ in range(world)]
    dist.all_gather(parts, logits.contiguous())
    return torch.cat(parts, dim=-1)


def close(got, ref):
    torch.testing.assert_close(got.double(), ref.double(), atol=2e-5, rtol=1e-6)
    delta = (got.double() - ref.double()).abs()
    return torch.nan_to_num(delta, nan=0).max().item()


async def consumer():
    from sglang.srt.managers.tokenizer_manager_score_mixin import (
        TokenizerManagerScoreMixin,
    )

    vocab = 131071
    hidden = 256
    dtype = torch.bfloat16
    head, base, new = fixture(vocab, hidden, dtype, scale=0.75)
    items = [[12, 42] * (1 + i % 3) for i in range(65)]
    labels = [[vocab - 3, 4] if i % 2 else [10, 65536, 4] for i in range(len(items))]

    class Manager(TokenizerManagerScoreMixin):
        is_generation = True
        model_config = SimpleNamespace(
            token_id_vocab_size=vocab,
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
        )
        tokenizer = SimpleNamespace(vocab_size=vocab)
        server_args = get_server_args()

        async def generate_request(self, req, raw):
            req.normalize_batch_and_arguments()
            assert len(req.input_ids) == 1
            tokens = req.input_ids[0]
            delimiters = torch.tensor(req.multi_item_delimiter_indices[0])
            positions = (
                torch.tensor(req.token_indices_to_pool[0])
                if req.token_indices_to_pool is not None
                else None
            )
            assert req.token_ids_logprob == [
                list(dict.fromkeys(v for x in labels for v in x))
            ]
            g = torch.Generator(device=device).manual_seed(710)
            states = torch.randn(
                len(tokens), hidden, dtype=dtype, device=device, generator=g
            )
            (a, b, fb), _ = inputs([1], req.token_ids_logprob, hidden, dtype, "mis")
            fb.input_ids = torch.tensor(tokens, device=device)
            fb.seq_lens = fb.extend_seq_lens = torch.tensor(
                [len(tokens)], dtype=torch.int32, device=device
            )
            fb.extend_seq_lens_cpu = [len(tokens)]
            fb.out_cache_loc = torch.arange(len(tokens), device=device)
            fb.seq_lens_sum = len(tokens)
            fb.multi_item_delimiter_indices = [delimiters]
            fb.token_indices_to_pool = None if positions is None else [positions]
            sizes = []
            original = pg.all_gather

            def observe(x, *a, **kw):
                sizes.append(x.nbytes)
                return original(x, *a, **kw)

            with patch.object(pg, "all_gather", observe):
                out = self.op(fb.input_ids, states, head, fb)
            self.all_gather_input = sizes
            key = delimiters - 1 if positions is None else positions
            reference = gather_ref((states[key.to(device)] @ head.weight.T).mul_(0.75))[
                :, :vocab
            ]
            self.reference = (
                reference.double().log_softmax(-1)[:, req.token_ids_logprob[0]].cpu()
            )
            self.union = req.token_ids_logprob[0]
            values = out.input_token_ids_logprobs_val[0].tolist()
            indices = out.input_token_ids_logprobs_idx[0]
            assert len(values) == len(key) == len(indices)
            rows = [
                [(value, token, None) for value, token in zip(val, idx, strict=True)]
                for val, idx in zip(values, indices, strict=True)
            ]
            yield [
                {
                    "meta_info": {
                        "prompt_tokens": len(tokens),
                        "input_token_ids_logprobs": rows,
                    }
                }
            ]

    mgr = Manager()
    for anchor in (False, True):
        for softmax in (False, True):
            temp = 0.7 if softmax else 1.0
            outputs = {}
            for name, op in [("base", base), ("new", new)]:
                mgr.op = op
                out = await mgr.score_request(
                    query=[75, 12],
                    items=items,
                    label_token_ids=labels,
                    apply_softmax=softmax,
                    score_extraction_token_id=42 if anchor else None,
                    temperature=temp,
                    return_token_logprobs=not anchor,
                )
                assert len(out.scores) == len(items)
                offset = 0 if anchor else 1
                errs = []
                logerrs = []
                flat = []
                for i, ids in enumerate(labels):
                    n = 1 + i % 3 if anchor else 1
                    truth = mgr.reference[
                        offset : offset + n, [mgr.union.index(j) for j in ids]
                    ]
                    expected = (
                        torch.softmax(truth / temp, dim=-1) if softmax else truth.exp()
                    )
                    got = torch.tensor(out.scores[i], dtype=torch.float64).reshape(
                        n, len(ids)
                    )
                    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-9)
                    errs.append((expected - got).abs().max().item())
                    if not anchor:
                        logerrs.append(
                            close(torch.tensor(out.token_logprobs[i]), truth[0])
                        )
                    flat.extend(got.flatten().tolist())
                    offset += n
                assert offset == len(mgr.reference)
                outputs[name] = torch.tensor(flat, dtype=torch.float64)
                emit(
                    "consumer",
                    mode="anchor" if anchor else "mis",
                    items=len(items),
                    positions=offset,
                    softmax=softmax,
                    version=name,
                    temperature=temp,
                    all_gather_bytes=mgr.all_gather_input,
                    probability_error=max(errs),
                    token_logprob_error=max(logerrs, default=None),
                    digest=digest(outputs[name]),
                )
            torch.testing.assert_close(
                outputs["base"], outputs["new"], atol=2e-6, rtol=1e-5
            )


asyncio.run(consumer())
emit("complete", stage="consumer")
dist.destroy_process_group()
