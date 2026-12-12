"""Cold-L2 single-rank latency guard for the real compiled native MoE."""
import argparse
import hashlib
import inspect
import json
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch

from sglang.srt.layers.moe.fused_moe_native import fused_moe_forward_native
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput

parser = argparse.ArgumentParser()
parser.add_argument('--out', required=True)
args = parser.parse_args()
torch.set_grad_enabled(False)
torch.manual_seed(56747)
torch._dynamo.config.suppress_errors = False
layer = SimpleNamespace(
    w13_weight=torch.randn(64, 1024, 2048, device='cuda', dtype=torch.bfloat16) / 2048**0.5,
    w2_weight=torch.randn(64, 2048, 512, device='cuda', dtype=torch.bfloat16) / 512**0.5,
    moe_runner_config=MoeRunnerConfig(),
)
hidden = torch.randn(1, 2048, device='cuda', dtype=torch.bfloat16)
weights = torch.rand(1, 8, device='cuda'); weights /= weights.sum(dim=-1, keepdim=True)
ids = torch.arange(8, device='cuda').view(1, 8)

def forward(hidden, weights, ids):
    return fused_moe_forward_native(layer, StandardDispatchOutput(hidden, None, StandardTopKOutput(weights, ids, None))).hidden_states

compiled = torch.compile(forward, fullgraph=True)
expected = forward(hidden, weights, ids)
for _ in range(8):
    output = compiled(hidden, weights, ids)
torch.testing.assert_close(output, expected, atol=0.01, rtol=0.02)
assert torch._dynamo.utils.counters['stats']['unique_graphs'] > 0
stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
    for _ in range(3): compiled(hidden, weights, ids)
torch.cuda.current_stream().wait_stream(stream)
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph, stream=stream):
    graph_output = compiled(hidden, weights, ids)
torch.cuda.current_stream().wait_stream(stream)
torch.cuda.synchronize()
# Eviction is outside each event interval; allocation is >40x this GPU's L2.
evict = torch.empty(256 * 1024 * 1024, device='cuda', dtype=torch.uint8)
trials = []
for _ in range(7):
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(30)]
    for start, end in events:
        evict.zero_()
        start.record()
        graph.replay()
        end.record()
    torch.cuda.synchronize()
    trials.append(statistics.median(start.elapsed_time(end)*1000 for start, end in events))
source = Path(inspect.getfile(fused_moe_forward_native))
result = {'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(), 'source': str(source),
          'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
          'shape': {'tokens': 1, 'local_experts': 64, 'hidden': 2048, 'intermediate': 512, 'top_k': 8},
          'dtype': 'bfloat16', 'routing': 'all local; valid output on both revisions',
          'cache_mode': '256 MiB eviction before every timed CUDA graph replay',
          'trials_us': trials, 'median_us': statistics.median(trials),
          'scope': 'single native operator; excludes TP/EP communication and full-model serving',
          'compiled_graphs': dict(torch._dynamo.utils.counters['stats'])}
Path(args.out).write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result, indent=2))
