# Reproducing the single-token expert-parallel MoE checks

These scripts exercise SGLang’s unquantized routed `FusedMoE` on four CUDA GPUs with `TP=EP=4`. The run used four RTX 3080 Ti cards, PyTorch 2.14.0+cu130, Triton 3.8.0 and BF16. The layer has 32 global experts, top-k 8, hidden size 256 and intermediate size 128. It runs batch sizes 1 and 12 on eager, compiled and CUDA Graph paths with both single-owner and distributed routes.

Download the three scripts into a directory outside the SGLang checkout. In an installed SGLang environment, set `REPRO` to that directory and run these commands from each target checkout. Supply a fresh `RESULTS` directory for each revision. GPU and package details, the script digest, per-rank comparisons, and the partials before reduction are recorded with the diagnostics.

```sh
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
python -m torch.distributed.run --standalone --nproc_per_node=4 "$REPRO/compile-ep-repro-v2.py" --out "$RESULTS"
python "$REPRO/native-moe-latency.py" --out "$RESULTS/latency.json"
```

On the fixed checkout, `python "$REPRO/cuda-probe.py"` also checks finite, NaN and Inf routes in eager and full-graph compiled execution. The registered CPU suite on the test image ran with `SGLANG_USE_CPU_ENGINE=1 CUDA_VISIBLE_DEVICES=999 python test/registered/unit/layers/moe/test_fused_moe_native.py -v`. The unavailable device index selected CPU execution on this four-GPU host.

The four-rank diagnostic deliberately exits 1 if any original elementwise comparison fails. The recorded baseline failed 120 of 960 comparisons. The fix failed 8, all for the same output coordinate in one input across 4 ranks and 2 compiled modes. The local BF16 contributions and reduction rounding at that coordinate are recorded in `results.json`. Independent FP32 reference comparisons passed 196/256 before and 256/256 after, and exact zero-owner checks passed 36/48 before and 48/48 after. No tolerance was changed between revisions. The CPU regression, CUDA probe and latency check have their own exit statuses.

The latency measurement is a single-operator, all-local CUDA Graph replay with top-k 8, hidden size 2048 and intermediate size 512. It reports the median of 7 trial medians, each with 30 timed replays and 256 MiB evicted before each timed replay. The full Qwen checkpoint from the original issue was outside this component-level run.
