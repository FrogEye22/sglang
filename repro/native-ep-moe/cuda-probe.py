"""Native CUDA eager/compile sentinel controls, without production substitution."""
import json
from types import SimpleNamespace

import torch

from sglang.srt.layers.moe.fused_moe_native import fused_moe_forward_native
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput

torch.set_grad_enabled(False)
torch._dynamo.config.suppress_errors = False
records = []
for dtype in (torch.float32, torch.bfloat16):
    layer = SimpleNamespace(
        w13_weight=torch.ones(3, 4, 2, device="cuda", dtype=dtype),
        w2_weight=torch.ones(3, 2, 2, device="cuda", dtype=dtype),
        moe_runner_config=MoeRunnerConfig(),
    )

    def forward(hidden, weights, ids):
        return fused_moe_forward_native(
            layer, StandardDispatchOutput(hidden, None, StandardTopKOutput(weights, ids, None))
        ).hidden_states

    compiled = torch.compile(forward, fullgraph=True)
    for value in (0.0, float("nan"), float("inf")):
        layer.w13_weight[[0, 2]] = value
        hidden = torch.ones(2, 2, device="cuda", dtype=dtype)
        hidden[1] = value
        weights = torch.tensor([[value, 0.25], [value, value]], device="cuda")
        ids = torch.tensor([[-1, 1], [-1, -1]], device="cuda")
        expected = torch.zeros_like(hidden)
        expected[0] = torch.nn.functional.silu(torch.tensor(2.0, device="cuda", dtype=dtype))
        for name, fn in (("eager", forward), ("compiled", compiled)):
            before_weights, before_ids = weights.clone(), ids.clone()
            actual = fn(hidden, weights, ids)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(weights, before_weights, equal_nan=True)
            torch.testing.assert_close(ids, before_ids)
            assert torch.count_nonzero(actual[1]).item() == 0
            records.append({"dtype": str(dtype), "value": str(value), "mode": name, "passed": True})
assert torch._dynamo.utils.counters["stats"]["unique_graphs"] > 0
print(json.dumps({"records": records, "compiled_graphs": dict(torch._dynamo.utils.counters["stats"]), "torch": torch.__version__}, indent=2))
