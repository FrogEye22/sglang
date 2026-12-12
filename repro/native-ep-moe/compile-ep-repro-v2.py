#!/usr/bin/env python3
"""Native FusedMoE/EP torch.compile diagnostic for SGLang issue #56747.

No model download, import stubs, monkeypatched production functions, or CPU
simulation. Run from a compatible SGLang CUDA environment with torchrun.
Version 2 preserves the original strict verdict and adds independent numerical
diagnostics. It returns a clone of each actual partial before all-reduce and
gathers it after execution; diagnostics never run inside CUDA Graph capture.
This isolates routed experts and communication; it does not reproduce a full
Qwen3.6 model, its router, shared expert, attention, or GDN state updates.
"""

import argparse
import json
import hashlib
import math
import os
from pathlib import Path
import subprocess
import time


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="Fresh evidence directory")
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--intermediate", type=int, default=128)
    parser.add_argument("--experts", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 12])
    parser.add_argument("--replays", type=int, default=4)
    parser.add_argument("--seed", type=int, default=56747)
    parser.add_argument("--pair-atol", type=float, default=0.002)
    parser.add_argument("--pair-rtol", type=float, default=0.02)
    parser.add_argument("--oracle-atol", type=float, default=0.02)
    parser.add_argument("--oracle-rtol", type=float, default=0.05)
    parser.add_argument("--disable-custom-all-reduce", action="store_true")
    parser.add_argument("--skip-cuda-graph", action="store_true")
    parser.add_argument("--import-check", action="store_true", help="Import genuine dependencies and exit before distributed setup")
    return parser.parse_args()


def run(args):
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    import triton

    from sglang.srt.compilation.torch_compile_decoration import (
        patch_model,
        set_torch_compile_config,
    )
    from sglang.srt.distributed import parallel_state as ps
    from sglang.srt.distributed.communication_op import (
        tensor_model_parallel_all_reduce,
    )
    from sglang.srt.environ import envs
    from sglang.srt.layers.dp_attention import initialize_dp_attention
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.layers.moe.utils import initialize_moe_config
    from sglang.srt.runtime_context import get_parallel, get_server_args
    from sglang.test.test_utils import publish_build_topology

    if args.import_check:
        import inspect
        print(json.dumps({"torch": torch.__version__, "triton": triton.__version__,
                          "cuda": torch.version.cuda, "fused_moe_source": inspect.getfile(FusedMoE),
                          "compile_mode": envs.SGLANG_TORCH_COMPILE_MODE.get(),
                          "import_check": "passed; no numerical execution"}, sort_keys=True))
        return

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if world != 4:
        raise ValueError("Use torchrun --nproc_per_node=4: this diagnostic requires TP4/EP4")
    if not torch.cuda.is_available() or torch.cuda.device_count() < world:
        raise RuntimeError("Four visible CUDA GPUs are required")
    if args.experts % world or args.experts // world < args.top_k:
        raise ValueError("experts must divide by 4, with at least top-k experts per rank")
    if min(args.hidden, args.intermediate, args.top_k, *args.batch_sizes) <= 0:
        raise ValueError("All dimensions must be positive")
    if args.replays < 2:
        raise ValueError("At least two replays are needed to change expert ownership")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dtype = torch.bfloat16
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_grad_enabled(False)

    # This repository helper publishes real ServerArgs and the derived topology.
    # It does not stub configuration readers or process groups.
    publish_build_topology(
        world_rank=rank,
        tp_size=world,
        ep_size=world,
        attn_dp_size=1,
        moe_runner_backend="triton",
        moe_a2a_backend="none",
        device="cuda",
        disable_custom_all_reduce=args.disable_custom_all_reduce,
    )
    ps.set_custom_all_reduce(not args.disable_custom_all_reduce)
    ps.init_distributed_environment(
        world_size=world,
        rank=rank,
        local_rank=local_rank,
        distributed_init_method="env://",
        backend="nccl",
        timeout=300,
    )
    ps.initialize_model_parallel()
    initialize_dp_attention(get_server_args())
    initialize_moe_config()
    parallel = get_parallel()
    assert parallel.tp_size == parallel.moe_ep_size == 4
    assert parallel.moe_tp_size == 1
    group = parallel.tp_group
    set_torch_compile_config()
    torch._dynamo.config.suppress_errors = False

    outdir = Path(args.out).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    logfile = outdir / f"rank-{rank}.jsonl"
    if logfile.exists():
        raise FileExistsError(f"Refusing to overwrite {logfile}; use a fresh --out")
    failures = []

    diagnostic_counts = {"normalized_l2_checks": 0, "normalized_l2_failures": 0}
    forward_cache = {}
    forward_log = outdir / "forward-diagnostics-rank-0.jsonl"
    if rank == 0 and forward_log.exists():
        raise FileExistsError(forward_log)

    def emit(record):
        record = {"rank": rank, **record}
        with logfile.open("a") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
        if rank == 0:
            # Complete coordinates stay in rank-N.jsonl without flooding stdout.
            console_record = {k: v for k, v in record.items()
                              if k != "failing_coordinates"}
            print(json.dumps(console_record, sort_keys=True), flush=True)

    def norms(actual, expected):
        actual_d, expected_d = actual.double(), expected.double()
        difference_l2 = float((actual_d - expected_d).norm())
        reference_l2 = float(expected_d.norm())
        finite = bool(torch.isfinite(actual_d).all() and torch.isfinite(expected_d).all())
        relative_l2 = (difference_l2 / reference_l2 if reference_l2 > 0
                       else (0.0 if difference_l2 == 0 else None))
        # Upstream TestFusedMoeSumAllReduce._check uses relative L2 < 2e-2.
        # An all-zero reference requires exact zero; no denominator floor.
        l2_pass = finite and relative_l2 is not None and relative_l2 < 2e-2
        return {"difference_l2": difference_l2, "reference_l2": reference_l2,
                "reference_rms": reference_l2 / math.sqrt(expected.numel()),
                "relative_l2": relative_l2, "normalized_l2_threshold": 2e-2,
                "normalized_l2_passed": l2_pass}

    def compare(name, actual, expected, atol, rtol, **context):
        actual_f, expected_f = actual.float(), expected.float()
        if context.get("scope") == "local" and name.endswith("vs_oracle") and not bool(expected_f.any()):
            # A rank owning none of this token's experts owes exact zeros.
            atol = rtol = 0.0
        finite = bool(torch.isfinite(actual_f).all() and torch.isfinite(expected_f).all())
        delta = (actual_f - expected_f).abs()
        close = torch.isclose(actual_f, expected_f, atol=atol, rtol=rtol)
        passed = finite and bool(close.all())
        failing = (~close | ~torch.isfinite(actual_f) | ~torch.isfinite(expected_f))
        coordinates = []
        if bool(failing.any()):
            indices = failing.nonzero().cpu().tolist()
            actual_cpu, expected_cpu = actual_f.cpu(), expected_f.cpu()
            for index in indices:
                coordinate = tuple(index)
                value, reference = float(actual_cpu[coordinate]), float(expected_cpu[coordinate])
                coordinates.append({"index": index, "actual": value, "expected": reference,
                                    "abs_diff": abs(value - reference),
                                    "strict_limit": atol + rtol * abs(reference)})
        numerical_norms = norms(actual_f, expected_f)
        l2_gate_applies = context.get("scope") == "summed" and name in (
            "compiled_vs_eager", "graph_vs_eager")
        if l2_gate_applies:
            diagnostic_counts["normalized_l2_checks"] += 1
            diagnostic_counts["normalized_l2_failures"] += not numerical_norms["normalized_l2_passed"]
        record = {
            "kind": "comparison", "name": name, "passed": passed,
            "finite": finite, "exact": bool(torch.equal(actual, expected)),
            "max_abs": float(delta.max()),
            "rmse": float((actual_f - expected_f).square().mean().sqrt()),
            "reference_max_abs": float(expected_f.abs().max()),
            "atol": atol, "rtol": rtol, "strict_failing_elements": len(coordinates),
            "failing_coordinates": coordinates, "actual_dtype": str(actual.dtype),
            "expected_dtype": str(expected.dtype), **numerical_norms,
            "upstream_sum_l2_gate_applies": l2_gate_applies,
            "l2_diagnostic_changes_strict_verdict": False, **context,
        }
        emit(record)
        if not passed:
            failures.append({"name": name, **context})

    def record_forward(mode, context, hidden, weights, ids, output, partial):
        """Record actual summed-forward partials; no model or GPU result simulation."""
        if context["scope"] != "summed":
            return
        partials = [torch.empty_like(partial) for _ in range(world)]
        outputs = [torch.empty_like(output) for _ in range(world)]
        dist.all_gather(partials, partial.contiguous(), group=group.device_group)
        dist.all_gather(outputs, output.contiguous(), group=group.device_group)
        if rank != 0:
            return
        # BF16 values convert exactly. FP64 sums are an independent diagnostic
        # reference at the ordinary magnitudes in this fixture, not model math.
        p = torch.stack(partials).cpu().double()
        y = torch.stack(outputs).cpu().double()
        summed = p.sum(dim=0)
        absolute_sum = p.abs().sum(dim=0)
        residual = y[0] - summed
        unit_roundoff = 2.0 ** -8
        gamma = (world - 1) * unit_roundoff / (1.0 - (world - 1) * unit_roundoff)
        bound = gamma * absolute_sum
        reduction_finite = bool(torch.isfinite(p).all() and torch.isfinite(y).all())
        reduction_bound_passed = reduction_finite and bool((residual.abs() <= bound).all())
        key = (context["bs"], context["replay"])
        data = {"partials": p, "outputs": y, "sum": summed,
                "absolute_sum": absolute_sum, "residual": residual}
        packet = {
            "kind": "forward_diagnostic", "mode": mode, **context,
            "partial_source": "clone before all-reduce in the same actual forward",
            "rank_local_partials": p.tolist(), "rank_outputs": y.tolist(),
            "fp64_sum_of_partials": summed.tolist(),
            "sum_abs_partials": absolute_sum.tolist(),
            "reduction_residual_rank0": residual.tolist(),
            "reduction_residual_max_abs": float(residual.abs().max()),
            "reduction_finite": reduction_finite,
            "rank_outputs_exact": all(torch.equal(y[0], y[r]) for r in range(world)),
            "bf16_unit_roundoff": unit_roundoff, "reduction_gamma_n_minus_1": gamma,
            "reduction_bound_assumptions": "round-to-nearest; at most 3 BF16 addition roundings; normal finite intermediates; no overflow or underflow",
            "reduction_bound_passed": reduction_bound_passed,
            "hidden": hidden.cpu().float().tolist(),
            "topk_weights": weights.cpu().float().tolist(),
            "global_topk_ids": ids.cpu().tolist(),
        }
        baseline = forward_cache.get((key, "eager"))
        if baseline is not None:
            ep = baseline["partials"]
            ey = baseline["outputs"][0]
            local_delta = p - ep
            local_budget = args.pair_atol + args.pair_rtol * ep.abs()
            # Componentwise propagation through a four-rank reduction, including
            # the rounding residual of both branches. This is supplemental.
            reduction_allowance = gamma * (absolute_sum + baseline["absolute_sum"])
            propagated_budget = local_budget.sum(dim=0) + reduction_allowance
            observed_local_bound = local_delta.abs().sum(dim=0) + reduction_allowance
            strict_bad = ~torch.isclose(y[0], ey, atol=args.pair_atol, rtol=args.pair_rtol)
            strict_bad |= ~torch.isfinite(y[0]) | ~torch.isfinite(ey)
            details = []
            for index in strict_bad.nonzero().tolist():
                coord = tuple(index)
                rank_coord = (slice(None),) + coord
                exact_sum = float(baseline["sum"][coord])
                scale = float(baseline["absolute_sum"][coord])
                details.append({
                    "index": index, "actual": float(y[0][coord]), "eager": float(ey[coord]),
                    "eager_partials_by_rank": ep[rank_coord].tolist(),
                    "actual_partials_by_rank": p[rank_coord].tolist(),
                    "partial_deltas_by_rank": local_delta[rank_coord].tolist(),
                    "eager_sum_fp64": exact_sum, "actual_sum_fp64": float(summed[coord]),
                    "eager_reduction_residual": float(baseline["residual"][coord]),
                    "actual_reduction_residual": float(residual[coord]),
                    "eager_sum_abs_partials": scale,
                    "cancellation_ratio": scale / abs(exact_sum) if exact_sum != 0 else None,
                    "eager_sum_is_exact_zero": exact_sum == 0,
                    "strict_limit": args.pair_atol + args.pair_rtol * abs(float(ey[coord])),
                    "propagated_local_tolerance_bound": float(propagated_budget[coord]),
                    "observed_local_error_plus_reduction_bound": float(observed_local_bound[coord]),
                })
            packet["vs_eager"] = {
                **norms(y[0], ey), "max_abs": float((y[0] - ey).abs().max()),
                "local_strict_pair_gate_passed": bool(torch.isfinite(p).all()) and bool(
                    torch.isclose(p, ep, atol=args.pair_atol, rtol=args.pair_rtol).all()),
                "propagated_pair_gate_passed": reduction_finite and bool(
                    ((y[0] - ey).abs() <= propagated_budget).all()),
                "observed_local_error_bound_passed": reduction_finite and bool(
                    ((y[0] - ey).abs() <= observed_local_bound).all()),
                "strict_failure_details": details,
            }
        if mode.endswith("_graph"):
            direct_mode = mode.removesuffix("_graph")
            direct = forward_cache.get((key, direct_mode))
            if direct is not None:
                packet["vs_same_mode_direct"] = {
                    **norms(y[0], direct["outputs"][0]),
                    "output_exact": bool(torch.equal(y, direct["outputs"])),
                    "partials_exact": bool(torch.equal(p, direct["partials"])),
                }
        forward_cache[(key, mode)] = data
        with forward_log.open("a") as stream:
            stream.write(json.dumps(packet, sort_keys=True) + "\n")
        emit({"kind": "forward_diagnostic_summary", "mode": mode, **context,
              "reduction_residual_max_abs": packet["reduction_residual_max_abs"],
              "reduction_bound_passed": reduction_bound_passed,
              "rank_outputs_exact": packet["rank_outputs_exact"],
              "vs_eager_relative_l2": packet.get("vs_eager", {}).get("relative_l2"),
              "vs_eager_strict_failing_elements": len(packet.get("vs_eager", {}).get("strict_failure_details", [])),
              "full_diagnostics": str(forward_log)})

    import inspect
    source = Path(inspect.getfile(FusedMoE)).resolve()
    checkout = next((p for p in source.parents if (p / ".git").exists()), None)
    commit = None
    if checkout:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    emit({
        "kind": "provenance", "args": vars(args), "torch": torch.__version__,
        "triton": triton.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
        "source": str(source), "commit": commit,
        "tp_size": parallel.tp_size, "ep_size": parallel.moe_ep_size,
        "moe_tp_size": parallel.moe_tp_size, "ep_rank": parallel.moe_ep_rank,
        "custom_ar_available": group.ca_comm is not None and not group.ca_comm.disabled,
        "pynccl_available": group.get_available_pynccl_comm() is not None,
        "compile_mode": envs.SGLANG_TORCH_COMPILE_MODE.get(),
        "diagnostic_version": 2,
        "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "strict_verdict_policy": "original 0.002/0.02 pair and 0.02/0.05 oracle gates; additional diagnostics do not modify it",
    })

    torch.manual_seed(args.seed + rank)
    with torch.device(device):
        layer = FusedMoE(
            num_experts=args.experts, hidden_size=args.hidden,
            intermediate_size=args.intermediate, layer_id=0, top_k=args.top_k,
            params_dtype=dtype, reduce_results=False, quant_config=None,
            inplace=False, no_combine=False, uses_expert_location=False,
        )
    layer.eval()
    layer.w13_weight.normal_(std=1.0 / math.sqrt(args.hidden))
    layer.w2_weight.normal_(std=1.0 / math.sqrt(args.intermediate))
    # Save the logical unquantized layout before native post-load transforms.
    oracle_w13 = layer.w13_weight.detach().clone()
    oracle_w2 = layer.w2_weight.detach().clone()
    layer.quant_method.process_weights_after_loading(layer)
    layer.dispatcher.prebuild()
    assert layer.runner_backend.is_triton()
    assert not layer.moe_runner_config.inplace
    local_experts = args.experts // world

    class NativeMoE(torch.nn.Module):
        def __init__(self, reduce_output):
            super().__init__()
            self.experts = layer
            self.reduce_output = reduce_output

        def forward(self, hidden, weights, ids):
            partial = self.experts(hidden, StandardTopKOutput(weights, ids, None))
            # The native collective can mutate its argument. Capture the actual
            # pre-reduction values in this same forward, not a separate rerun.
            saved_partial = partial.clone()
            if self.reduce_output:
                return tensor_model_parallel_all_reduce(partial), saved_partial
            return partial, saved_partial

    def make_inputs(bs, replay):
        # All ranks generate the same token, probabilities, and global routes.
        generator = torch.Generator(device=device).manual_seed(args.seed + bs * 100 + replay)
        hidden = torch.randn(bs, args.hidden, dtype=dtype, device=device, generator=generator)
        weights = torch.rand(bs, args.top_k, device=device, generator=generator)
        weights /= weights.sum(dim=1, keepdim=True)
        if replay % 2 == 0:
            # All experts on one rank: three ranks must produce exact zero.
            owner = (replay // 2) % world
            ids = (torch.arange(args.top_k, device=device) + owner * local_experts).expand(bs, -1).clone()
            pattern = f"owner-{owner}"
        else:
            # Interleave expert ownership across all ranks.
            column = torch.arange(args.top_k, device=device)
            ids = ((column % world) * local_experts + column // world).expand(bs, -1).clone()
            pattern = "spread"
        return hidden, weights, ids.to(torch.int32), pattern

    def oracle(hidden, weights, ids, reduce_output):
        # Independent torch dense MLP formula, evaluated only for locally owned
        # global experts; NCCL sums the FP32 expert contributions for the oracle.
        result = torch.zeros(hidden.shape[0], args.hidden, device=device, dtype=torch.float32)
        first = parallel.moe_ep_rank * local_experts
        ids_cpu = ids.cpu().tolist()
        for row, row_ids in enumerate(ids_cpu):
            for column, expert in enumerate(row_ids):
                if first <= expert < first + local_experts:
                    e = expert - first
                    gate, up = F.linear(hidden[row].float(), oracle_w13[e].float()).chunk(2)
                    contribution = F.linear(F.silu(gate) * up, oracle_w2[e].float())
                    result[row] += weights[row, column] * contribution
        if reduce_output:
            dist.all_reduce(result, group=group.device_group)
        return result

    start = time.monotonic()
    for bs in args.batch_sizes:
        inputs = [make_inputs(bs, replay) for replay in range(args.replays)]
        for reduce_output in (False, True):
            scope = "summed" if reduce_output else "local"
            model = NativeMoE(reduce_output).eval()
            references = []
            for replay, (hidden, weights, ids, pattern) in enumerate(inputs):
                before = hidden.clone()
                output, partial = model(hidden, weights, ids)
                output = output.clone()
                references.append(output)
                context = {"bs": bs, "scope": scope, "replay": replay, "pattern": pattern}
                record_forward("eager", context, hidden, weights, ids, output, partial)
                compare("eager_vs_oracle", output, oracle(hidden, weights, ids, reduce_output),
                        args.oracle_atol, args.oracle_rtol, **context)
                compare("eager_input_unchanged", hidden, before, 0.0, 0.0, **context)

            def check_graph(forward, kind):
                if args.skip_cuda_graph:
                    return
                static = [tensor.clone() for tensor in inputs[0][:3]]
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        forward(*static)
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()
                dist.barrier(group=group.device_group)
                graph = torch.cuda.CUDAGraph()
                # Native communicator capture scope registers custom-AR
                # buffers and enables PyNccl exactly for CUDA capture.
                with ps.graph_capture(stream=stream):
                    with torch.cuda.graph(graph, stream=stream):
                        graph_output, graph_partial = forward(*static)
                torch.cuda.current_stream().wait_stream(stream)
                for replay, (hidden, weights, ids, pattern) in enumerate(inputs):
                    for destination, value in zip(static, (hidden, weights, ids)):
                        destination.copy_(value)
                    graph.replay()
                    output = graph_output.clone()
                    context = {"bs": bs, "scope": scope, "replay": replay,
                               "pattern": pattern, "graph_kind": kind}
                    record_forward(kind + "_graph", context, hidden, weights, ids, output, graph_partial)
                    compare("graph_vs_eager", output, references[replay], args.pair_atol, args.pair_rtol, **context)
                    compare("graph_vs_oracle", output, oracle(hidden, weights, ids, reduce_output),
                            args.oracle_atol, args.oracle_rtol, **context)
                    compare("graph_input_unchanged", static[0], hidden, 0.0, 0.0, **context)
                    if reduce_output:
                        gathered = [torch.empty_like(output) for _ in range(world)]
                        dist.all_gather(gathered, output, group=group.device_group)
                        for other_rank, other in enumerate(gathered):
                            compare("summed_rank_agreement", output, other, 0.0, 0.0,
                                    other_rank=other_rank, **context)
                torch.cuda.synchronize()

            # Keep the eager graph outside patch_model's BaseFusedOp mode scope.
            check_graph(model.forward, "eager")
            stats_before = dict(torch._dynamo.utils.counters["stats"])
            with patch_model(model, True, num_tokens=bs, tp_group=group) as compiled:
                for replay, (hidden, weights, ids, pattern) in enumerate(inputs):
                    before = hidden.clone()
                    output, partial = compiled(hidden, weights, ids)
                    output = output.clone()
                    context = {"bs": bs, "scope": scope, "replay": replay, "pattern": pattern}
                    record_forward("compiled", context, hidden, weights, ids, output, partial)
                    compare("compiled_vs_eager", output, references[replay], args.pair_atol, args.pair_rtol, **context)
                    compare("compiled_vs_oracle", output, oracle(hidden, weights, ids, reduce_output),
                            args.oracle_atol, args.oracle_rtol, **context)
                    compare("compiled_input_unchanged", hidden, before, 0.0, 0.0, **context)
                torch.cuda.synchronize()
                stats_after = dict(torch._dynamo.utils.counters["stats"])
                compiled_graphs = stats_after.get("unique_graphs", 0) - stats_before.get("unique_graphs", 0)
                emit({"kind": "compile", "bs": bs, "scope": scope,
                      "new_unique_graphs": compiled_graphs, "stats": stats_after})
                if stats_after.get("unique_graphs", 0) == 0:
                    raise RuntimeError("No Dynamo graph was compiled; refusing to claim torch.compile coverage")

                check_graph(compiled, "compiled")

    summary = {"rank": rank, "failures": failures, "elapsed_s": time.monotonic() - start,
               "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
               "supplemental_diagnostics": diagnostic_counts,
               "strict_verdict_unchanged": True}
    summaries = [None] * world
    dist.all_gather_object(summaries, summary, group=group.cpu_group)
    all_passed = all(not item["failures"] for item in summaries)
    emit({"kind": "summary", "all_passed": all_passed, "ranks": summaries,
          "coverage": "routed FusedMoE only; no full-model claim"})
    if rank == 0:
        (outdir / "summary.json").write_text(json.dumps({"all_passed": all_passed, "ranks": summaries}, indent=2) + "\n")
    ps.destroy_model_parallel()
    ps.destroy_distributed_environment()
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    run(parse_args())
