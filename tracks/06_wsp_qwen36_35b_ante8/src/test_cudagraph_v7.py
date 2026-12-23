"""15-second Colab micro-probe for Worker v7 `StaticHybridCache + CUDAGraph` exact transformers 5.27.1 API.

Inspects `LinearAttentionLayer`, `DynamicLayer`, and `Qwen3_5MoeModel.forward` mask/cache contracts
so our `FastGreedyDecoder` CUDA Graph captures cleanly on first try with 100% bit-exact parity!
"""

from __future__ import annotations

import inspect
from transformers.cache_utils import DynamicCache, DynamicLayer, LinearAttentionLayer
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as m


def main() -> None:
    print("=== LinearAttentionLayer source ===", flush=True)
    print(inspect.getsource(LinearAttentionLayer)[:2400], flush=True)
    print("\n=== DynamicLayer.update source ===", flush=True)
    print(inspect.getsource(DynamicLayer.update)[:1200], flush=True)
    print("\n=== Qwen3_5MoeModel.forward (mask + loop) ===", flush=True)
    src = inspect.getsource(m.Qwen3_5MoeModel.forward)
    print(src[:2800], flush=True)
    print("\n=== Qwen3_5MoeGatedDeltaNet.forward (cache update lines) ===", flush=True)
    gsrc = inspect.getsource(m.Qwen3_5MoeGatedDeltaNet.forward)
    for i, ln in enumerate(gsrc.splitlines(), 1):
        if any(k in ln for k in ("cache", "conv_state", "recurrent_state", "has_previous", "mask", "causal_conv1d", "gated_delta_rule")):
            print(f"  L{i:03d}: {ln[:140]}", flush=True)


if __name__ == "__main__":
    main()
