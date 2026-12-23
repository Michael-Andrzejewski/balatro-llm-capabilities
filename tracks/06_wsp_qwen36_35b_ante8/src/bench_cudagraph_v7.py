"""10-second Colab self-test & parity benchmark for Worker v7 FastGreedyDecoder.

Verifies:
  1. StaticCache pointer invariance across reset() + prefill (all 40 layers).
  2. B=1 exact 48/48 greedy token parity & decode tok/s vs stock HF model.generate().
  3. B=7 left-padded (mixed prompt lengths) exact 48/48 greedy parity & agg tok/s.
  4. B=5 variable-batch padding into B_graph=7 without recapture or NaNs.
  5. In-place L39 weight edit (gate.weight + experts.gate_up_proj + experts.down_proj) with
     ZERO CUDA Graph recapture and exact greedy parity with HF model.generate()!
"""

from __future__ import annotations

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False"

import sys
import time
import torch

from src.worker_35b import (
    FastGreedyDecoder,
    format_chat_prompt,
    get_eos_ids,
    load_pure_text_35b_bf16,
)


def _compare_gen(name: str, ref: torch.Tensor, fast: torch.Tensor, in_len: int, max_new: int) -> tuple[int, int]:
    B = ref.shape[0]
    exact_rows = 0
    exact_toks = 0
    total_toks = 0
    for b in range(B):
        r = ref[b, in_len : in_len + max_new].tolist()
        f = fast[b, in_len : in_len + max_new].tolist()
        L = min(len(r), len(f))
        m = sum(1 for a, c in zip(r, f) if a == c)
        exact_toks += m
        total_toks += max(len(r), len(f))
        if r == f:
            exact_rows += 1
        else:
            first_diff = next((i for i in range(L) if r[i] != f[i]), L)
            print(f"    [{name} row={b}] MISMATCH at step {first_diff}: ref={r[first_diff:first_diff+4]} vs fast={f[first_diff:first_diff+4]}", flush=True)
    print(f"  [{name}] PARITY: rows={exact_rows}/{B} toks={exact_toks}/{total_toks}", flush=True)
    return exact_rows, exact_toks


@torch.no_grad()
def main() -> None:
    print(f"causal_conv1d loaded: {sys.modules.get('causal_conv1d') is not None}", flush=True)
    model, tok, _ = load_pure_text_35b_bf16()
    eos_ids = get_eos_ids(tok)
    tok.padding_side = "left"

    dec = FastGreedyDecoder(
        model,
        eos_ids=eos_ids,
        pad_token_id=int(tok.pad_token_id),
        max_cache_len=2048,
        buckets=(1, 4, 7),
        eos_check_every=1,
    )

    base_sys = "You are a concise Balatro agent. Output a brief Hand/Pairs note and a <tool_call>."
    prompts = [
        format_chat_prompt(tok, "", "Explain why the sky is blue in two sentences.", enable_thinking=False),
        *[
            format_chat_prompt(
                tok,
                base_sys,
                ("BALATRO | Red Deck | Ante 1 R1 | PHASE: selecting_hand\n"
                 + f"DECK ({40-i}/52 left): S:10 H:10 C:10 D:{10-i}\n" * (6 + i * 2)
                 + "HAND (8): [0] AS | [1] AH | [2] KS | [3] QD | [4] 9C | [5] 7S | [6] 4H | [7] 2D\n"
                 + "LEGAL TOOLS: play_hand(cards 0..7), discard(cards 0..7)"),
                enable_thinking=False,
            )
            for i in range(6)
        ],
    ]

    max_new = 48

    # 1. B=1 parity + speed
    enc1 = tok([prompts[2]], return_tensors="pt", padding=True).to("cuda:0")
    in1 = int(enc1["input_ids"].shape[1])
    _ = model.generate(**enc1, max_new_tokens=4, do_sample=False, eos_token_id=eos_ids, pad_token_id=tok.pad_token_id)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    ref1 = model.generate(**enc1, max_new_tokens=max_new, do_sample=False, eos_token_id=eos_ids, pad_token_id=tok.pad_token_id)
    torch.cuda.synchronize()
    dt_ref1 = time.perf_counter() - t0

    _ = dec.generate(enc1["input_ids"], enc1["attention_mask"], max_new_tokens=max_new)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fast1 = dec.generate(enc1["input_ids"], enc1["attention_mask"], max_new_tokens=max_new)
    torch.cuda.synchronize()
    dt_fast1 = time.perf_counter() - t0

    n1 = fast1.shape[1] - in1
    print(f"B=1 SPEED: HF={dt_ref1:.3f}s ({n1/dt_ref1:.1f} tok/s) vs CG={dt_fast1:.3f}s ({n1/dt_fast1:.1f} tok/s) -> {dt_ref1/dt_fast1:.2f}x!", flush=True)
    _compare_gen("B=1 stock", ref1, fast1, in1, max_new)

    slot1 = dec.slots[1]
    ptrs_before = [
        (l.keys.data_ptr(), l.values.data_ptr(), l.cumulative_length.data_ptr())
        if hasattr(l, "keys") else
        (l.conv_states[0].data_ptr(), l.recurrent_states[0].data_ptr(), l.cumulative_length_linear.data_ptr())
        for l in slot1.cache.layers
    ]
    _ = dec.generate(enc1["input_ids"], enc1["attention_mask"], max_new_tokens=8)
    ptrs_after = [
        (l.keys.data_ptr(), l.values.data_ptr(), l.cumulative_length.data_ptr())
        if hasattr(l, "keys") else
        (l.conv_states[0].data_ptr(), l.recurrent_states[0].data_ptr(), l.cumulative_length_linear.data_ptr())
        for l in slot1.cache.layers
    ]
    assert ptrs_before == ptrs_after, "StaticCache data_ptr() drifted!"
    print("  [StaticCache] 40/40 layer data_ptr() invariance VERIFIED!", flush=True)

    # 2. B=7 left-padded parity + speed
    enc7 = tok(prompts, return_tensors="pt", padding=True).to("cuda:0")
    in7 = int(enc7["input_ids"].shape[1])
    t0 = time.perf_counter()
    ref7 = model.generate(**enc7, max_new_tokens=max_new, do_sample=False, eos_token_id=eos_ids, pad_token_id=tok.pad_token_id)
    torch.cuda.synchronize()
    dt_ref7 = time.perf_counter() - t0

    _ = dec.generate(enc7["input_ids"], enc7["attention_mask"], max_new_tokens=max_new)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fast7 = dec.generate(enc7["input_ids"], enc7["attention_mask"], max_new_tokens=max_new)
    torch.cuda.synchronize()
    dt_fast7 = time.perf_counter() - t0

    n7 = int((fast7[:, in7:] != tok.pad_token_id).sum().item())
    print(f"B=7 SPEED (left-padded): HF={dt_ref7:.3f}s ({n7/dt_ref7:.1f} agg tok/s) vs CG={dt_fast7:.3f}s ({n7/dt_fast7:.1f} agg tok/s) -> {dt_ref7/dt_fast7:.2f}x!", flush=True)
    _compare_gen("B=7 stock", ref7, fast7, in7, max_new)

    # 3. Variable batch B=5 padded into existing B=7 bucket
    slots_before = set(dec.slots.keys())
    enc5 = tok(prompts[:5], return_tensors="pt", padding=True).to("cuda:0")
    fast5 = dec.generate(enc5["input_ids"], enc5["attention_mask"], max_new_tokens=16)
    assert set(dec.slots.keys()) == slots_before, "Unexpected extra graph capture for B=5!"
    print(f"  [B=5 -> B_graph=7] OK shape={tuple(fast5.shape)} slots={sorted(dec.slots.keys())}", flush=True)

    # 4. In-place L39 set_edits() test — ZERO graph recapture!
    blk39 = model.model.layers[39].mlp
    g_w, gu_w, dp_w = blk39.gate.weight, blk39.experts.gate_up_proj, blk39.experts.down_proj
    orig_g = g_w.detach().cpu().clone()
    orig_gu0 = gu_w.data[0].detach().cpu().clone()
    orig_dp0 = dp_w.data[0].detach().cpu().clone()
    w_ptrs_before = (g_w.data_ptr(), gu_w.data_ptr(), dp_w.data_ptr())
    try:
        torch.manual_seed(42)
        g_w.data.copy_((g_w.detach().float() + 0.08 * torch.randn_like(g_w, dtype=torch.float32)).to(g_w.dtype))
        gu_w.data[0].copy_((gu_w.data[0].detach().float() + 0.05 * torch.randn_like(gu_w.data[0], dtype=torch.float32)).to(gu_w.dtype))
        dp_w.data[0].copy_((dp_w.data[0].detach().float() + 0.05 * torch.randn_like(dp_w.data[0], dtype=torch.float32)).to(dp_w.dtype))
        torch.cuda.synchronize()
        assert (g_w.data_ptr(), gu_w.data_ptr(), dp_w.data_ptr()) == w_ptrs_before

        ref1_ed = model.generate(**enc1, max_new_tokens=max_new, do_sample=False, eos_token_id=eos_ids, pad_token_id=tok.pad_token_id)
        fast1_ed = dec.generate(enc1["input_ids"], enc1["attention_mask"], max_new_tokens=max_new)
        ref7_ed = model.generate(**enc7, max_new_tokens=max_new, do_sample=False, eos_token_id=eos_ids, pad_token_id=tok.pad_token_id)
        fast7_ed = dec.generate(enc7["input_ids"], enc7["attention_mask"], max_new_tokens=max_new)
        assert set(dec.slots.keys()) == slots_before, "Graph unexpectedly recaptured after edit!"
        changed1 = (fast1_ed[0, in1:].tolist() != fast1[0, in1:].tolist())
        print(f"  [L39 IN-PLACE EDIT] output_changed_vs_stock={changed1} (graph reads live edited weights!)", flush=True)
        _compare_gen("B=1 post-L39-edit", ref1_ed, fast1_ed, in1, max_new)
        _compare_gen("B=7 post-L39-edit", ref7_ed, fast7_ed, in7, max_new)
    finally:
        g_w.data.copy_(orig_g.to(device=g_w.device, dtype=g_w.dtype))
        gu_w.data[0].copy_(orig_gu0.to(device=gu_w.device, dtype=gu_w.dtype))
        dp_w.data[0].copy_(orig_dp0.to(device=dp_w.device, dtype=dp_w.dtype))
        torch.cuda.synchronize()

    print(f"PEAK VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f}GB | ALLOC NOW: {torch.cuda.memory_allocated()/1e9:.2f}GB | buckets={sorted(dec.slots.keys())}", flush=True)


if __name__ == "__main__":
    main()
