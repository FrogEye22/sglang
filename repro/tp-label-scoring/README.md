# Tensor-parallel scoring checks

The scripts compare [the base revision](https://github.com/sgl-project/sglang/commit/5cd87a12cb71d413754905c440c560dcaa811499) with [the scoring change](https://github.com/yanghao22/sglang/commit/6d11b88a95cfa6f1e6070fe559a08937828f4190). They exercise two separate paths in SGLang. Multi-item scoring reads the row before each delimiter. Setwise scoring reads the row at each anchor.

## Setup

Use a SGLang development environment with two visible GPUs. Run from a checkout of this reproduction branch. The scripts keep the original and changed source trees separate. The base tree needs the Python package and the test helpers. No external server is required.

```bash
set -eu
export REPRO="$PWD/repro/tp-label-scoring"
export WORK="$(mktemp -d)"
export BASE="5cd87a12cb71d413754905c440c560dcaa811499"
export HEAD_REV="6d11b88a95cfa6f1e6070fe559a08937828f4190"
for rev in "$BASE" "$HEAD_REV"; do
  mkdir -p "$WORK/$rev"
  git archive "$rev" python test/registered/unit/layers | tar -xf - -C "$WORK/$rev"
done
export PYTHONPATH="$WORK/$HEAD_REV/python"
export REF="$WORK/$BASE/python/sglang/srt/layers/logits_processor.py"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export SGLANG_USE_MESSAGE_QUEUE_BROADCASTER=false
```

The measurements here used two 16 GB RTX A4000s on a PCIe PXB link, Python 3.12.3, driver 595.71.05, PyTorch 2.14.1+cu130, NCCL 2.30.7, Triton 3.8.0, Transformers 5.19.0 and sglang-kernel 0.4.11. The PyTorch and kernel versions differ from the repository pins. The engine runs used `SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1` for that combination. Prefer the normal dependency checks with a matching installation. The initial default NCCL setup stalled on this host. All reported measurements set `NCCL_P2P_DISABLE=1` on both revisions and used NCCL shared memory. The results depend on the interconnect.

## Processor and capacity

```bash
export NCCL_P2P_DISABLE=1
python "$WORK/$HEAD_REV/test/registered/unit/layers/test_logits_layout.py" -v
for stage in check bench consumer capacity; do
  file=bench.py
  if [ "$stage" = consumer ]; then file=consumer-bench.py; fi
  torchrun --standalone --nproc-per-node=2 "$REPRO/$file" --base "$REF" \
    --out "$WORK/run1" --stage "$stage" --trials 19 --rows 16384
done
for stage in bench capacity; do
  torchrun --standalone --nproc-per-node=2 "$REPRO/bench.py" --base "$REF" \
    --out "$WORK/run2" --stage "$stage" --trials 25 --rows 12288
done
python "$REPRO/collect_scores.py" "$WORK/run1" "$WORK/run2" --out "$WORK/summary.json"
```

Both processors see the same synthetic hidden states, sharded LM head weights and forward batch. The reference loads the old logits processor in the same process. Independent FP64 log-softmax checks gather the projected logits first, trim padding and normalize across every valid column. The FP64 reference starts after projection. The consumer probe runs the score manager with an in-process adapter supplying the processor output in the expected response format. It exercises 65 items with different label lists, 66 delimiters or 129 anchors, raw scores and temperature 0.7.

The timing sweep uses BF16, hidden size 2048 and vocabulary size 151936. Each case warms up both versions three times, alternates their order, and times processor forward including projection with CUDA events. A barrier precedes each measurement. The reported time is the median over trials of the slower rank in each trial. Memory is the maximum increase in PyTorch peak allocated memory relative to the allocation before each call. The collective is observed in a separate untimed pass. Bytes refer to the input tensor per rank. Hardware link traffic depends on the collective algorithm.

The capacity probe tries the full dense computation first, then the candidate, releasing unused allocator blocks between them. It reports absolute peak allocated MiB. If the dense computation runs out of memory, it replays the same anchor indices in groups of 512 to check every candidate score. This test deliberately stresses memory. Use an idle node and adjust the row count for other cards.

## Full engines

The first check creates one seeded two-layer Llama checkpoint with a 65536-token vocabulary. Both processes use the exact same weights. The second check uses [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) with tied embeddings. Set `QWEN` to a local copy of that snapshot. The script validates the SHA-256 of its weights.

```bash
export HF_HUB_OFFLINE=1
for rev in "$HEAD_REV" "$BASE"; do
  PYTHONPATH="$WORK/$rev/python" python "$REPRO/engine-e1.py" \
    --model "$WORK/fixture" --out "$WORK/$rev.json"
done
python "$REPRO/compare_engine.py" "$WORK/$BASE.json" "$WORK/$HEAD_REV.json" \
  --out "$WORK/llama.csv"

qwen_run() {
  PYTHONPATH="$WORK/$1/python" python "$REPRO/qwen-score.py" \
    --model "$QWEN" --out "$WORK/$2.json" --trials 13
}
qwen_run "$BASE" qbase1
qwen_run "$HEAD_REV" qnew1
qwen_run "$HEAD_REV" qnew2
qwen_run "$BASE" qbase2
for i in 1 2; do
  python "$REPRO/compare_engine.py" "$WORK/qbase$i.json" "$WORK/qnew$i.json" \
    --out "$WORK/qwen-$i.csv"
done
```

The Qwen benchmark uses synchronous `Engine.score` with pretokenized inputs, TP=2, BF16, Triton attention, CUDA graphs and radix caching disabled. It reads two labels on opposite shards (88991 and 32100). Each request contains one prompt with 1–512 anchor positions. The 512-position prompt has 4620 input tokens. Each configuration has three warmups followed by 13 wall-clock samples per process. Tokenization, model startup and HTTP are outside the timer. The checks compare scores and top labels across revisions. They do not evaluate the model's arithmetic ability. Full engine coverage is for anchors. The delimiter path is covered at the processor and score-manager levels.

See [processor timings](scoring-summary.csv), [all paired timing samples and capacity checks](scoring-summary.json), [Llama parity](llama-parity.csv), [Qwen first pass](qwen-1.csv) and [Qwen reverse order](qwen-2.csv).

## Interleaved engine diagnostic

The independent launches show considerable variation on short inputs. The additional diagnostic keeps the same two Qwen workers alive and alternates the two `compute_logprobs_at_positions` methods in base, candidate, candidate, base order. This is an instrumented run. The dispatcher lives only in the diagnostic script. It reuses the candidate's unchanged output dataclass for both methods so that runtime type checks agree. It records the actual order and row counts on each rank and checks them against the submitted requests.

```bash
PYTHONPATH="$WORK/$HEAD_REV/python" python "$REPRO/paired-engine.py" \
  --model "$QWEN" --base "$REF" --out "$WORK/paired.json"
python "$REPRO/paired_summary.py" "$WORK/paired.json" \
  "$WORK/qbase1.json" "$WORK/qnew1.json" --out "$WORK/qwen-paired.csv"
```

Two warmup blocks precede nine measured blocks for each combination of size and normalization. The diagnostic recorded 616 calls on each rank. The per-case score vectors matched the corresponding independent processes exactly. Each median below uses 18 synchronous calls per method with raw probabilities. The last column counts blocks in which the two candidate calls averaged less time than the two reference calls.

| Anchors | Prompt tokens | Base (ms) | Candidate (ms) | Faster blocks |
| ---: | ---: | ---: | ---: | ---: |
| 27 | 255 | 42.75 | 43.80 | 2/9 |
| 28 | 264 | 46.19 | 46.00 | 5/9 |
| 64 | 588 | 44.93 | 45.92 | 1/9 |
| 128 | 1164 | 50.47 | 48.24 | 5/9 |
| 256 | 2316 | 73.14 | 64.82 | 9/9 |
| 512 | 4620 | 139.17 | 123.75 | 9/9 |

The largest prompts improved in both process orders and in the interleaved run. Shorter requests gave mixed results. Even the 27-anchor control uses the dense path on both revisions and varied between runs. The 4 MiB threshold is a processor heuristic. It does not guarantee lower end-to-end latency. The [paired results](qwen-paired.csv) include all seven sizes and both normalization settings.
