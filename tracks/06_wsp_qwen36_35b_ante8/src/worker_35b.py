"""Single-load native BF16 resident GPU worker for Qwen/Qwen3.6-35B-A3B 0-SGD WSP.

Runs persistently on Colab (RTX PRO 6000 95GB Blackwell) over local NVMe file RPC
(`/content/wsp_work/rpc/req.json` -> `resp.json`), keeping stock BF16 weights immutable
via on-demand CPU backups of only edited tensors/expert slices (~0.02s edit swap).
"""

from __future__ import annotations

import gc
import json
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any

# Triton 3.9.0 on Blackwell sm_120 unlocks native `fla 0.6.2` GDN2 kernels (~3x prefill, ~5.5x less GDN state traffic)!
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
os.environ.setdefault("USE_TORCHVISION", "0")
sys.modules["torchvision"] = None  # Pure-text Qwen3_5MoeForCausalLM never uses torchvision; avoids Colab wheel mismatch!
try:
    import causal_conv1d  # noqa: F401
except Exception:
    sys.modules["causal_conv1d"] = None  # type: ignore[assignment]
if os.environ.get("WSP_DISABLE_CUDAGRAPH", "0") == "1":
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
else:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/content/wsp_work/cache/inductor")

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.cache_utils import StaticCache
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

from src.human_balatro_env import HumanBalatroEnv, parse_tool_call

WORK_DIR = Path("/content/wsp_work")
RPC_DIR = WORK_DIR / "rpc"
REQ_PATH = RPC_DIR / "req.json"
RESP_PATH = RPC_DIR / "resp.json"
READY_PATH = RPC_DIR / "ready.json"
ABORT_PATH = RPC_DIR / "abort.flag"
RESULTS_DIR = WORK_DIR / "results"
SNAP_DIR = RESULTS_DIR / "snapshots"
LOG_DIR = RESULTS_DIR / "logs"
EP_DIR = RESULTS_DIR / "episodes"
CACHE_DIR = WORK_DIR / "cache"
CKPT_DIR = WORK_DIR / "checkpoints"

DEFAULT_MODEL_DIR = "/content/hf_cache/hub/models--Qwen--Qwen3.6-35B-A3B/snapshots/345d467b117d1fd5eda9b879a5988de9ae5f47a7"

FULL_ATTN_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}
NULLSPACE_ATTN_LAYERS = [23, 27, 31, 35, 39]
NULLSPACE_GDN_LAYERS = [28, 29, 30, 32, 33, 34, 36, 37, 38]
NULLSPACE_SHARED_LAYERS = list(range(20, 40))
NULLSPACE_ROUTER_LAYERS = list(range(20, 40))
NULLSPACE_ROUTED_LAYERS = [35, 36, 37, 38, 39]

ENGLISH_CALIBRATION_CORPUS: list[str] = [
    "Quantum mechanics describes physical phenomena at atomic and subatomic scales using wave functions and probability amplitudes.",
    "The Silk Road connected East Asia and the Mediterranean world through overland trade routes carrying silk, spices, and ideas.",
    "In linear algebra, the singular value decomposition factorizes any real matrix into orthogonal basis matrices and nonnegative singular values.",
    "Mitochondria generate most of the cell's supply of adenosine triphosphate through oxidative phosphorylation.",
    "The printing press invented by Johannes Gutenberg around 1440 dramatically lowered the cost of reproducing written knowledge.",
    "A hash table maps keys to values with average constant-time lookup by computing an array index from a hash function.",
    "Plate tectonics explains how Earth's lithosphere is divided into moving plates that form mountains, trenches, and volcanic arcs.",
    "Compound interest accelerates the growth of savings because each period's interest is calculated on both principal and accumulated interest.",
    "In statistics, the central limit theorem states that the sum of independent random variables tends toward a normal distribution.",
    "Photosynthetic algae and cyanobacteria in the oceans produce a substantial fraction of the oxygen in Earth's atmosphere.",
    "The Renaissance began in fourteenth-century Italy and fostered renewed interest in classical literature, perspective painting, and anatomy.",
    "A relational database organizes structured records into tables linked by primary and foreign keys to maintain referential integrity.",
    "Superconductors exhibit zero electrical resistance and expel magnetic fields below a material-dependent critical temperature.",
    "When roasting coffee beans, Maillard reactions and caramelization create hundreds of aromatic compounds that define the final cup.",
    "Convex optimization guarantees that any local minimum of a convex objective over a convex feasible set is also a global minimum.",
    "The immune system distinguishes self from foreign pathogens using specialized receptors on T cells, B cells, and antibodies.",
    "Archimedes formulated the principle of buoyancy, stating that an immersed body experiences an upward force equal to the displaced fluid's weight.",
    "Version control systems such as Git track snapshots of source code in a directed acyclic graph of commits and branches.",
    "Estuaries where freshwater rivers meet saltwater tides act as nutrient-rich nurseries for juvenile fish and crustaceans.",
    "Supply and demand curves intersect at an equilibrium price where the quantity consumers want to buy equals the quantity producers offer.",
    "Fourier analysis decomposes a periodic or time-domain signal into a sum of sinusoidal frequency components.",
    "The Magna Carta of 1215 limited the arbitrary power of the English crown and laid early groundwork for constitutional law.",
    "In operating systems, virtual memory maps process-local addresses to physical RAM pages through hardware page tables and a TLB.",
    "Glaciers shape valleys into U-shaped troughs by plucking and abrading bedrock as ice flows slowly downhill under gravity.",
    "Enzymes accelerate biochemical reactions by stabilizing the transition state and lowering the activation energy barrier.",
    "The metric system uses decimal prefixes such as kilo, centi, and milli to make unit conversions straightforward.",
    "A spanning tree of a connected undirected graph includes every vertex with the minimum possible number of edges and no cycles.",
    "Atmospheric pressure decreases roughly exponentially with altitude because less air lies above higher elevations.",
    "During cellular mitosis, replicated chromosomes align along the metaphase plate before sister chromatids separate to opposite poles.",
    "Classical architecture in ancient Greece developed the Doric, Ionic, and Corinthian orders characterized by distinct column capitals.",
    "Floating-point arithmetic represents real numbers with finite precision, which can introduce rounding error in iterative computations.",
    "Earthquakes occur when accumulated tectonic stress along a geological fault exceeds friction and releases seismic waves.",
    "Supply chains coordinate raw material extraction, manufacturing, warehousing, and logistics to deliver finished goods to customers.",
    "In organic chemistry, carbon's ability to form four covalent bonds enables diverse chains, rings, and functional groups.",
    "The Rosetta Stone bore the same decree in three scripts, allowing scholars to decipher Egyptian hieroglyphs.",
    "Dynamic programming solves overlapping subproblems once and stores their results in a table to avoid redundant recursion.",
    "Mangrove forests stabilize tropical coastlines against storm surges while sequestering large amounts of organic carbon in sediment.",
    "Monetary policy and fiscal policy represent two distinct levers governments and central banks use to moderate business cycles.",
    "Bayes' theorem updates the prior probability of a hypothesis given new evidence using the likelihood ratio.",
    "Antibiotics target bacterial cell wall synthesis or protein translation without harming eukaryotic host cells.",
    "The compass, gunpowder, papermaking, and movable type are traditionally celebrated as four great inventions of ancient China.",
    "HTTP is a stateless request-response protocol that powers communication between web browsers and application servers.",
    "Volcanic soils derived from weathered basalt and ash are often exceptionally fertile for agriculture.",
    "Game theory models strategic interactions among rational decision-makers using concepts such as Nash equilibrium and dominant strategies.",
    "RNA polymerase transcribes genetic instructions from a DNA template strand into messenger RNA inside the cell nucleus.",
    "The Panama Canal uses a series of locks to lift ships over the Continental Divide between the Atlantic and Pacific oceans.",
    "QuickSort partitions an array around a pivot element and recursively sorts the resulting subarrays in expected O(n log n) time.",
    "Deserts form where atmospheric circulation, rain shadows, or cold ocean currents limit annual precipitation.",
    "Fermentation allows organisms to regenerate NAD+ and produce ATP from glucose under anaerobic conditions.",
    "The Enlightenment emphasized reason, empirical science, religious tolerance, and individual liberty across eighteenth-century Europe.",
    "Public-key cryptography uses a mathematically linked pair of keys so anyone can encrypt a message that only the private key holder can decrypt.",
    "Tidal forces arise from the gravitational gradient exerted by the Moon and Sun across Earth's oceans.",
    "In thermodynamics, entropy measures the number of microscopic configurations consistent with a system's macroscopic state.",
    "Urban transit networks reduce traffic congestion and per-capita emissions by moving high passenger volumes along dedicated corridors.",
    "DNA replication is semiconservative, meaning each daughter double helix contains one original strand and one newly synthesized strand.",
    "The Inca Empire built an extensive mountain road network and recorded administrative data using knotted cords called quipu.",
    "Garbage collection automatically reclaims heap memory occupied by objects that are no longer reachable from program roots.",
    "Permafrost stores vast reserves of frozen organic matter across Arctic tundra regions.",
    "In acoustics, pitch corresponds primarily to the fundamental frequency of a sound wave while timbre reflects its overtone spectrum.",
    "Portfolio diversification lowers unsystematic risk by combining assets whose returns are not perfectly correlated.",
    "def fibonacci(n: int) -> list[int]:\n    a, b = 0, 1\n    out = []\n    for _ in range(n):\n        out.append(a)\n        a, b = b, a + b\n    return out",
    "SELECT department, COUNT(*) AS headcount, AVG(salary) AS avg_salary FROM employees WHERE active = 1 GROUP BY department ORDER BY avg_salary DESC;",
    '{"status": "ok", "items": [{"id": 101, "name": "widget", "price": 19.99}], "total": 19.99}',
    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Seattle", "units": "celsius"}}\n</tool_call>',
    "To solve 3x + 7 = 22, subtract 7 from both sides to obtain 3x = 15, then divide by 3 to find x = 5.",
    "If a right triangle has legs of length 5 and 12, the Pythagorean theorem gives a hypotenuse of sqrt(25 + 144) = 13.",
    "Chlorophyll absorbs red and blue wavelengths of visible light most strongly while reflecting green wavelengths.",
    "Regular expressions match text patterns using metacharacters for character classes, quantifiers, anchors, and capturing groups.",
    "The ozone layer in Earth's stratosphere absorbs most incoming ultraviolet-B radiation from the Sun.",
    "Geothermal power plants tap underground reservoirs of hot water or steam to drive electricity-generating turbines.",
    "The Doppler effect shifts the observed frequency of waves when the source and observer move relative to one another.",
    "Honeybees communicate the direction and distance of nectar sources through the orientation and duration of their waggle dance.",
]

ENGLISH_CONTROL_PROMPTS = [
    "Explain in 2 concise sentences why the sky appears blue during the day.",
    "In 2 sentences, describe how photosynthesis works in green plants.",
]


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _decode_tok(tok: Any, tid: int) -> str:
    return repr(tok.decode([int(tid)], skip_special_tokens=False))


def _resolve_single_token_id(tok: Any, text: str) -> int:
    ids = tok.encode(text, add_special_tokens=False)
    if not ids:
        raise ValueError(f"Empty tokenization for {text!r}")
    return int(ids[0])


def format_chat_prompt(tok: Any, system_prompt: str, user_prompt: str, enable_thinking: bool = False) -> str:
    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": user_prompt})
    return tok.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=bool(enable_thinking),
    )


def get_eos_ids(tok: Any) -> list[int]:
    return sorted({
        int(x)
        for x in (tok.eos_token_id, tok.pad_token_id, tok.convert_tokens_to_ids("<|im_end|>"))
        if isinstance(x, int) and x >= 0
    })


def load_pure_text_35b_bf16(local_dir: str = DEFAULT_MODEL_DIR, device: str = "cuda:0") -> tuple[Any, Any, float]:
    """Load pure-text Qwen3_5MoeForCausalLM in native BF16 straight onto GPU (0 MB vision overhead)."""
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    cfg = AutoConfig.from_pretrained(local_dir, local_files_only=True)
    text_cfg = cfg.text_config if hasattr(cfg, "text_config") else cfg
    # Optional zero-install torch.compile on shared GDN recurrent decode kernel BEFORE model init (binds all 30 GDN layers!)
    if os.environ.get("WSP_COMPILE_GDN", "0") == "1":
        try:
            from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as _qm
            if hasattr(_qm, "torch_recurrent_gated_delta_rule") and not getattr(_qm, "_wsp_gdn_compiled", False):
                _qm.torch_recurrent_gated_delta_rule = torch.compile(
                    _qm.torch_recurrent_gated_delta_rule, dynamic=True, mode="default"
                )
                _qm._wsp_gdn_compiled = True
                print("  GDN torch_recurrent_gated_delta_rule torch.compile(dynamic=True) ENABLED (pre-init!)", flush=True)
        except Exception as _ce:
            print(f"  GDN torch.compile skipped ({_ce})", flush=True)

    with init_empty_weights():
        model = Qwen3_5MoeForCausalLM(text_cfg)

    idx_path = os.path.join(local_dir, "model.safetensors.index.json")
    with open(idx_path, "r", encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]

    shard_to_keys: dict[str, list[str]] = {}
    for k, sh in weight_map.items():
        shard_to_keys.setdefault(sh, []).append(k)

    dev = torch.device(device)

    def normalize_key(k: str) -> str | None:
        if k.startswith("model.visual.") or k.startswith("visual.") or k.startswith("mtp."):
            return None
        if k.startswith("model.language_model."):
            return "model." + k[len("model.language_model."):]
        if k.startswith("language_model."):
            return k[len("language_model."):]
        return k

    def set_tensor(root: nn.Module, dotted: str, t: torch.Tensor) -> None:
        parts = dotted.split(".")
        mod = root
        for p in parts[:-1]:
            mod = getattr(mod, p)
        leaf = parts[-1]
        if leaf in mod._parameters:
            mod._parameters[leaf] = nn.Parameter(t, requires_grad=False)
        elif leaf in mod._buffers:
            mod._buffers[leaf] = t
        else:
            setattr(mod, leaf, nn.Parameter(t, requires_grad=False))

    use_fp8_routed = os.environ.get("WSP_FP8_ROUTED", "1") == "1"
    fp8_cutoff_layer = int(os.environ.get("WSP_FP8_CUTOFF_LAYER", "35"))  # L0..34 FP8, L35..39 native BF16!
    _fp8_exp_re = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$")

    loaded = 0
    fp8_quantized = 0
    for s_idx, sh in enumerate(sorted(shard_to_keys.keys()), 1):
        with safe_open(os.path.join(local_dir, sh), framework="pt", device="cpu") as f_sh:
            for raw_key in shard_to_keys[sh]:
                nk = normalize_key(raw_key)
                if nk is None:
                    continue
                t = f_sh.get_tensor(raw_key)
                if t.dtype in (torch.float16, torch.float32, torch.bfloat16):
                    if t.dtype == torch.float16:
                        t = t.to(torch.bfloat16)
                t_gpu = t.to(device=dev, non_blocking=True)
                m_fp8 = _fp8_exp_re.match(nk) if use_fp8_routed else None
                if m_fp8 is not None and int(m_fp8.group(1)) < fp8_cutoff_layer and int(m_fp8.group(1)) not in (20, 31) and t_gpu.ndim == 3:
                    li_q = int(m_fp8.group(1))
                    leaf_q = m_fp8.group(2)
                    exp_mod = model.model.layers[li_q].mlp.experts
                    # Per-row FP8 e4m3fn quantization (zero extra download, native Blackwell conversion, frees ~28 GB!)
                    sc = t_gpu.abs().amax(dim=-1).clamp(min=1e-6).float() / 448.0  # [E, out] fp32
                    q_fp8 = (t_gpu.float() / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                    pref = "gu" if leaf_q == "gate_up_proj" else "dp"
                    exp_mod.register_buffer(f"{pref}_fp8", q_fp8, persistent=False)
                    exp_mod.register_buffer(f"{pref}_scale", sc.contiguous(), persistent=False)
                    # Replace meta param with tiny 0-element dummy so meta_left check passes & VRAM is freed!
                    exp_mod._parameters[leaf_q] = nn.Parameter(torch.empty(0, dtype=torch.bfloat16, device=dev), requires_grad=False)
                    del t_gpu
                    fp8_quantized += 1
                else:
                    set_tensor(model, nk, t_gpu)
                loaded += 1
        if s_idx % 4 == 0 or s_idx == len(shard_to_keys):
            print(f"  Shard {s_idx}/{len(shard_to_keys)} loaded ({loaded} tensors, fp8_exp={fp8_quantized}) | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    # Materialize non-persistent buffers (rotary inv_freq etc.)
    for mod in model.modules():
        if hasattr(mod, "inv_freq") and mod.inv_freq.device.type == "meta":
            if hasattr(mod, "rope_init_fn"):
                inv_freq, attn_scale = mod.rope_init_fn(mod.config, device=dev)
                mod.register_buffer("inv_freq", inv_freq, persistent=False)
                if hasattr(mod, "attention_scaling"):
                    mod.attention_scaling = attn_scale
            else:
                fresh = type(mod)(mod.config, device=dev)
                mod.register_buffer("inv_freq", fresh.inv_freq.to(dev), persistent=False)
                if hasattr(fresh, "attention_scaling"):
                    mod.attention_scaling = fresh.attention_scaling
    for name, buf in list(model.named_buffers()):
        if buf.device.type == "meta":
            mod_path, leaf = name.rsplit(".", 1)
            mod = model.get_submodule(mod_path)
            mod.register_buffer(leaf, torch.zeros(buf.shape, dtype=buf.dtype, device=dev), persistent=False)
        elif buf.device != dev:
            mod_path, leaf = name.rsplit(".", 1)
            mod = model.get_submodule(mod_path)
            mod.register_buffer(leaf, buf.to(dev), persistent=False)

    meta_left = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    assert not meta_left, f"Unexpected meta params left: {meta_left[:10]}"

    # Fast zero-copy Triton MoE Gather-GEMV for decode (N<=16) + torch._grouped_mm for prefill (N>16) + fused Triton RMSNorm!
    import types as _types
    _triton_moe_fn = None
    _triton_rmsnorm_fn = None
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _moe_gu_silu_kernel(
            x_ptr, w_ptr, sc_ptr, idx_ptr, act_ptr,
            sx_t, swe, swn, ssce, sidx_t,
            K_EX: tl.constexpr, H: tl.constexpr, I: tl.constexpr,
            BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
            IS_FP8: tl.constexpr,
        ):
            tok = tl.program_id(0)
            ki = tl.program_id(1)
            n_offs = tl.program_id(2) * BLOCK_N + tl.arange(0, BLOCK_N)
            e_id = tl.load(idx_ptr + tok * sidx_t + ki).to(tl.int64)
            w_base = w_ptr + e_id * swe
            acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
            acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for k0 in range(0, H, BLOCK_K):
                k_offs = k0 + tl.arange(0, BLOCK_K)
                x = tl.load(x_ptr + tok * sx_t + k_offs).to(tl.float32)
                wg = tl.load(w_base + n_offs[:, None] * swn + k_offs[None, :], eviction_policy="evict_first").to(tl.float32)
                wu = tl.load(w_base + (n_offs[:, None] + I) * swn + k_offs[None, :], eviction_policy="evict_first").to(tl.float32)
                acc_g += tl.sum(wg * x[None, :], axis=1)
                acc_u += tl.sum(wu * x[None, :], axis=1)
            if IS_FP8:
                sg = tl.load(sc_ptr + e_id * ssce + n_offs).to(tl.float32)
                su = tl.load(sc_ptr + e_id * ssce + n_offs + I).to(tl.float32)
                acc_g = acc_g * sg
                acc_u = acc_u * su
            act = (acc_g * tl.sigmoid(acc_g)) * acc_u
            tl.store(act_ptr + (tok * K_EX + ki) * I + n_offs, act.to(tl.bfloat16))

        @triton.jit
        def _moe_down_fused_kernel(
            act_ptr, w_ptr, sc_ptr, idx_ptr, wt_ptr, out_ptr,
            sde, sdh, ssce, sidx_t, swt_t,
            K_EX: tl.constexpr, H: tl.constexpr, I: tl.constexpr,
            BLOCK_H: tl.constexpr, BLOCK_I: tl.constexpr,
            IS_FP8: tl.constexpr,
        ):
            # Register-accumulating down_proj for N >= 4: 256..1024 blocks >= 188 Blackwell SMs, ZERO atomics, ZERO memset, ZERO bf16 cast!
            tok = tl.program_id(0)
            h_offs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
            acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for ki in range(K_EX):
                e_id = tl.load(idx_ptr + tok * sidx_t + ki).to(tl.int64)
                wk = tl.load(wt_ptr + tok * swt_t + ki).to(tl.float32)
                w_base = w_ptr + e_id * sde + h_offs[:, None] * sdh
                acc_e = tl.zeros((BLOCK_H,), dtype=tl.float32)
                for i0 in range(0, I, BLOCK_I):
                    i_offs = i0 + tl.arange(0, BLOCK_I)
                    a = tl.load(act_ptr + (tok * K_EX + ki) * I + i_offs).to(tl.float32)
                    wd = tl.load(w_base + i_offs[None, :], eviction_policy="evict_first").to(tl.float32)
                    acc_e += tl.sum(wd * a[None, :], axis=1)
                if IS_FP8:
                    sd = tl.load(sc_ptr + e_id * ssce + h_offs).to(tl.float32)
                    acc_e = acc_e * sd
                acc += acc_e * wk
            tl.store(out_ptr + tok * H + h_offs, acc.to(tl.bfloat16))

        @triton.jit
        def _moe_down_atomic_kernel(
            act_ptr, w_ptr, sc_ptr, idx_ptr, wt_ptr, out_ptr,
            sde, sdh, ssce, sidx_t, swt_t,
            K_EX: tl.constexpr, H: tl.constexpr, I: tl.constexpr,
            BLOCK_H: tl.constexpr, BLOCK_I: tl.constexpr,
            IS_FP8: tl.constexpr,
        ):
            # High-occupancy parallel grid (N, K_EX, H // BLOCK_H) for N < 4 (512 blocks @ B=1)
            tok = tl.program_id(0)
            ki = tl.program_id(1)
            h_offs = tl.program_id(2) * BLOCK_H + tl.arange(0, BLOCK_H)
            e_id = tl.load(idx_ptr + tok * sidx_t + ki).to(tl.int64)
            wk = tl.load(wt_ptr + tok * swt_t + ki).to(tl.float32)
            w_base = w_ptr + e_id * sde + h_offs[:, None] * sdh
            acc_e = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for i0 in range(0, I, BLOCK_I):
                i_offs = i0 + tl.arange(0, BLOCK_I)
                a = tl.load(act_ptr + (tok * K_EX + ki) * I + i_offs).to(tl.float32)
                wd = tl.load(w_base + i_offs[None, :], eviction_policy="evict_first").to(tl.float32)
                acc_e += tl.sum(wd * a[None, :], axis=1)
            if IS_FP8:
                sd = tl.load(sc_ptr + e_id * ssce + h_offs).to(tl.float32)
                acc_e = acc_e * sd
            tl.atomic_add(out_ptr + tok * H + h_offs, acc_e * wk)

        def _triton_moe_decode(
            h: torch.Tensor, gu: torch.Tensor, dp: torch.Tensor, idx: torch.Tensor, wt: torch.Tensor,
            gu_sc: torch.Tensor | None = None, dp_sc: torch.Tensor | None = None,
        ) -> torch.Tensor:
            h_c = h.contiguous()
            idx_c = idx.contiguous()
            wt_c = wt.contiguous()
            N, H = h_c.shape
            K_EX, I = idx_c.shape[1], dp.shape[2]
            act = torch.empty((N, K_EX, I), dtype=torch.bfloat16, device=h_c.device)
            gu_fp8 = gu_sc is not None
            dp_fp8 = dp_sc is not None
            _moe_gu_silu_kernel[(N, K_EX, I // 16)](
                h_c, gu, gu_sc if gu_fp8 else h_c, idx_c, act,
                h_c.stride(0), gu.stride(0), gu.stride(1), gu_sc.stride(0) if gu_fp8 else 0, idx_c.stride(0),
                K_EX=K_EX, H=H, I=I, BLOCK_N=16, BLOCK_K=128, IS_FP8=gu_fp8, num_warps=4, num_stages=3,
            )
            if N >= 4:
                out_bf16 = torch.empty((N, H), dtype=torch.bfloat16, device=h_c.device)
                _moe_down_fused_kernel[(N, H // 32)](
                    act, dp, dp_sc if dp_fp8 else h_c, idx_c, wt_c, out_bf16,
                    dp.stride(0), dp.stride(1), dp_sc.stride(0) if dp_fp8 else 0, idx_c.stride(0), wt_c.stride(0),
                    K_EX=K_EX, H=H, I=I, BLOCK_H=32, BLOCK_I=128, IS_FP8=dp_fp8, num_warps=4, num_stages=3,
                )
                return out_bf16
            out_fp32 = torch.zeros((N, H), dtype=torch.float32, device=h_c.device)
            _moe_down_atomic_kernel[(N, K_EX, H // 32)](
                act, dp, dp_sc if dp_fp8 else h_c, idx_c, wt_c, out_fp32,
                dp.stride(0), dp.stride(1), dp_sc.stride(0) if dp_fp8 else 0, idx_c.stride(0), wt_c.stride(0),
                K_EX=K_EX, H=H, I=I, BLOCK_H=32, BLOCK_I=128, IS_FP8=dp_fp8, num_warps=4, num_stages=3,
            )
            return out_fp32.to(torch.bfloat16)

        @triton.jit
        def _qwen35_rmsnorm_kernel(x_ptr, w_ptr, y_ptr, sx, D: tl.constexpr, eps: tl.constexpr, BLOCK: tl.constexpr):
            row = tl.program_id(0)
            offs = tl.arange(0, BLOCK)
            m = offs < D
            x = tl.load(x_ptr + row * sx + offs, mask=m, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
            y = (x * rstd) * (1.0 + w)
            tl.store(y_ptr + row * sx + offs, y.to(tl.bfloat16), mask=m)

        def _triton_qwen35_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
            orig_shape = x.shape
            D = orig_shape[-1]
            x2 = x.reshape(-1, D).contiguous()
            y2 = torch.empty_like(x2, dtype=torch.bfloat16)
            BLOCK = triton.next_power_of_2(D)
            _qwen35_rmsnorm_kernel[(x2.shape[0],)](x2, weight, y2, x2.stride(0), D=D, eps=eps, BLOCK=BLOCK, num_warps=4 if BLOCK <= 2048 else 8)
            return y2.view(orig_shape)

        # Self-test Triton MoE Gather-GEMV (B=7 BF16 on native L39 + FP8 parity on L0)!
        _exp_bf = model.model.layers[-1].mlp.experts
        _hx1 = torch.randn(7, 2048, device=dev, dtype=torch.bfloat16)
        _ti1 = torch.randint(0, 256, (7, 8), device=dev)
        _tw1 = torch.softmax(torch.randn(7, 8, device=dev, dtype=torch.float32), dim=-1).to(torch.bfloat16)
        _ref1 = _exp_bf.forward(_hx1, _ti1, _tw1)
        _tri1 = _triton_moe_decode(_hx1, _exp_bf.gate_up_proj, _exp_bf.down_proj, _ti1, _tw1)
        _terr = float((_ref1 - _tri1).abs().max().item())
        assert _terr < 0.02, f"triton_moe_decode BF16 err={_terr}"
        _exp0 = model.model.layers[0].mlp.experts
        if hasattr(_exp0, "gu_fp8") and hasattr(_exp0, "dp_fp8"):
            _tri_fp8 = _triton_moe_decode(_hx1, _exp0.gu_fp8, _exp0.dp_fp8, _ti1, _tw1, gu_sc=_exp0.gu_scale, dp_sc=_exp0.dp_scale)
            _gu0_bf = _exp0.gu_fp8.to(torch.bfloat16) * _exp0.gu_scale.unsqueeze(-1).to(torch.bfloat16)
            _dp0_bf = _exp0.dp_fp8.to(torch.bfloat16) * _exp0.dp_scale.unsqueeze(-1).to(torch.bfloat16)
            _ref_fp8 = _triton_moe_decode(_hx1, _gu0_bf, _dp0_bf, _ti1, _tw1)
            _ferr = float((_ref_fp8 - _tri_fp8).abs().max().item())
            del _gu0_bf, _dp0_bf
            assert _ferr < 0.05, f"triton_moe_decode FP8 err={_ferr}"
            print(f"  Triton Zero-Copy MoE Gather-GEMV ENABLED (L39 BF16 diff={_terr:.5f}, L0 FP8 diff={_ferr:.5f})", flush=True)
        else:
            print(f"  Triton Zero-Copy MoE Gather-GEMV ENABLED for N<=16 (max_abs_diff={_terr:.5f})", flush=True)
        _triton_moe_fn = _triton_moe_decode
    except Exception as _tri_exc:
        print(f"  Triton MoE kernel unavailable ({_tri_exc}); keeping PyTorch fallback", flush=True)

    # Independent try/except for Triton zero-centered RMSNorm!
    try:
        if "_triton_qwen35_rmsnorm" in locals():
            _n0 = model.model.norm
            _rx = torch.randn(4, 2048, device=dev, dtype=torch.bfloat16)
            _rref = _n0(_rx)
            _rtri = _triton_qwen35_rmsnorm(_rx, _n0.weight, float(_n0.eps))
            _rerr = float((_rref - _rtri).abs().max().item())
            assert _rerr < 0.02, f"triton_rmsnorm err={_rerr}"
            _triton_rmsnorm_fn = _triton_qwen35_rmsnorm
            print(f"  Triton Fused Qwen3_5MoeRMSNorm ENABLED (max_abs_diff={_rerr:.5f})", flush=True)
    except Exception as _rms_exc:
        print(f"  Triton RMSNorm unavailable ({_rms_exc}); keeping PyTorch fallback", flush=True)

    # Patch all D>=1024 Qwen3_5MoeRMSNorm (skip D=256 non-contiguous q_norm/k_norm to avoid 1GB copy at B=16!)
    if _triton_rmsnorm_fn is not None:
        _n_patched = 0
        for _mod in model.modules():
            if type(_mod).__name__ == "Qwen3_5MoeRMSNorm" and _mod.weight.numel() >= 1024:
                def _fast_rms_fwd(self_n, hidden_states, _fn=_triton_rmsnorm_fn):
                    if hidden_states.dtype == torch.bfloat16 and hidden_states.is_cuda:
                        return _fn(hidden_states, self_n.weight, float(self_n.eps))
                    x = hidden_states.float()
                    v = x.pow(2).mean(-1, keepdim=True)
                    x = x * torch.rsqrt(v + self_n.eps)
                    return (x * (1.0 + self_n.weight.float())).to(hidden_states.dtype)
                _mod.forward = _types.MethodType(_fast_rms_fwd, _mod)
                _n_patched += 1
        print(f"  Patched {_n_patched} D>=1024 Qwen3_5MoeRMSNorm modules with fused Triton kernel!", flush=True)

    # P3b: Fused Triton Qwen3_5MoeRMSNormGated for all 30 GDN layers (standard 1-centered w, self-tested!)
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _qwen35_rmsnorm_gated_kernel(x_ptr, z_ptr, w_ptr, y_ptr, sx, sz, D: tl.constexpr, eps: tl.constexpr, BLOCK: tl.constexpr):
            row = tl.program_id(0)
            offs = tl.arange(0, BLOCK)
            m = offs < D
            x = tl.load(x_ptr + row * sx + offs, mask=m, other=0.0).to(tl.float32)
            z = tl.load(z_ptr + row * sz + offs, mask=m, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
            y = (x * rstd * w) * (z * tl.sigmoid(z))
            tl.store(y_ptr + row * sx + offs, y.to(tl.bfloat16), mask=m)

        def _triton_rmsnorm_gated(x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
            orig_shape = x.shape
            D = orig_shape[-1]
            x2 = x.reshape(-1, D).contiguous()
            z2 = z.reshape(-1, D).contiguous()
            y2 = torch.empty_like(x2, dtype=torch.bfloat16)
            BLOCK = triton.next_power_of_2(D)
            _qwen35_rmsnorm_gated_kernel[(x2.shape[0],)](x2, z2, weight, y2, x2.stride(0), z2.stride(0), D=D, eps=eps, BLOCK=BLOCK, num_warps=4)
            return y2.view(orig_shape)

        _gn0 = model.model.layers[0].linear_attn.norm
        _gd = int(_gn0.weight.numel())
        _geps = float(getattr(_gn0, "eps", getattr(_gn0, "variance_epsilon", 1e-6)))
        _gx = torch.randn(4, _gd, device=dev, dtype=torch.bfloat16)
        _gz = torch.randn(4, _gd, device=dev, dtype=torch.bfloat16)
        _gref = _gn0(_gx, _gz)
        _gtri = _triton_rmsnorm_gated(_gx, _gz, _gn0.weight, _geps)
        _gerr = float((_gref - _gtri).abs().max().item())
        assert _gerr < 0.02, f"triton_rmsnorm_gated err={_gerr}"
        _n_gpatched = 0
        for _mod in model.modules():
            if type(_mod).__name__ == "Qwen3_5MoeRMSNormGated":
                _mod._orig_forward = _mod.forward
                _meps = float(getattr(_mod, "eps", getattr(_mod, "variance_epsilon", 1e-6)))
                def _fast_grms_fwd(self_gn, hidden_states, gate, _fn=_triton_rmsnorm_gated, _eps=_meps):
                    if hidden_states.dtype == torch.bfloat16 and gate.dtype == torch.bfloat16 and hidden_states.is_cuda:
                        return _fn(hidden_states, gate, self_gn.weight, _eps)
                    return self_gn._orig_forward(hidden_states, gate)
                _mod.forward = _types.MethodType(_fast_grms_fwd, _mod)
                _n_gpatched += 1
        print(f"  Patched {_n_gpatched} Qwen3_5MoeRMSNormGated modules with fused Triton kernel (diff={_gerr:.5f})!", flush=True)
    except Exception as _grms_exc:
        print(f"  Triton RMSNormGated unavailable ({_grms_exc}); keeping PyTorch fallback", flush=True)

    _has_gmm = hasattr(torch, "_grouped_mm")
    if _has_gmm:
        try:
            _exp_bf = model.model.layers[-1].mlp.experts
            _hx = torch.randn(4, 2048, device=dev, dtype=torch.bfloat16)
            _ti = torch.randint(0, 256, (4, 8), device=dev)
            _tw = torch.softmax(torch.randn(4, 8, device=dev, dtype=torch.float32), dim=-1).to(torch.bfloat16)
            _ref = _exp_bf.forward(_hx, _ti, _tw)
            _se, _perm = torch.sort(_ti.reshape(-1))
            _tok = _perm // _ti.shape[-1]
            _cnt = torch.zeros(_exp_bf.num_experts, device=dev, dtype=torch.int32)
            _cnt.scatter_add_(0, _se, torch.ones_like(_se, dtype=torch.int32))
            _offs = torch.cumsum(_cnt, dim=0, dtype=torch.int32)
            _gu = torch._grouped_mm(_hx[_tok], _exp_bf.gate_up_proj.transpose(-2, -1), offs=_offs)
            _g, _u = _gu.chunk(2, dim=-1)
            _act = _exp_bf.act_fn(_g) * _u
            _o = torch._grouped_mm(_act, _exp_bf.down_proj.transpose(-2, -1), offs=_offs)
            _out = torch.zeros_like(_hx)
            _out.index_add_(0, _tok, (_o * _tw.reshape(-1)[_perm].unsqueeze(-1)).to(_out.dtype))
            _err = float((_ref - _out).abs().max().item())
            assert _err < 0.05, f"grouped_mm parity err={_err}"
            print(f"  MoE grouped_mm ENABLED for N>16 (L39 sm_120 self-test max_abs_diff={_err:.5f})", flush=True)
        except Exception as _gmm_exc:
            print(f"  MoE grouped_mm unavailable ({_gmm_exc}); keeping eager N>1 fallback", flush=True)
            _has_gmm = False

    for _blk in model.model.layers:
        _exp = _blk.mlp.experts
        _exp._orig_forward = _exp.forward
        def _fast_exp_fwd(self_exp, hidden_states, top_k_index, top_k_weights, _use_gmm=_has_gmm, _tri=_triton_moe_fn):
            n_tok = hidden_states.shape[0]
            has_gu_fp8 = hasattr(self_exp, "gu_fp8")
            has_dp_fp8 = hasattr(self_exp, "dp_fp8")
            gu_w = self_exp.gu_fp8 if has_gu_fp8 else self_exp.gate_up_proj
            dp_w = self_exp.dp_fp8 if has_dp_fp8 else self_exp.down_proj
            gu_sc = self_exp.gu_scale if has_gu_fp8 else None
            dp_sc = self_exp.dp_scale if has_dp_fp8 else None
            if _tri is not None and n_tok <= 16 and hidden_states.dtype == torch.bfloat16 and hidden_states.is_cuda:
                return _tri(hidden_states, gu_w, dp_w, top_k_index, top_k_weights, gu_sc=gu_sc, dp_sc=dp_sc)
            if _use_gmm and hidden_states.dtype == torch.bfloat16:
                k = top_k_index.shape[-1]
                se, perm = torch.sort(top_k_index.reshape(-1))
                tok_ids = perm // k
                counts = torch.zeros(self_exp.num_experts, device=hidden_states.device, dtype=torch.int32)
                counts.scatter_add_(0, se, torch.ones_like(se, dtype=torch.int32))
                offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
                gu_bf = (gu_w.to(torch.bfloat16) * gu_sc.unsqueeze(-1).to(torch.bfloat16)) if has_gu_fp8 else gu_w
                gu = torch._grouped_mm(hidden_states[tok_ids], gu_bf.transpose(-2, -1), offs=offs)
                if has_gu_fp8:
                    del gu_bf
                gate, up = gu.chunk(2, dim=-1)
                act = self_exp.act_fn(gate) * up
                del gu, gate, up
                dp_bf = (dp_w.to(torch.bfloat16) * dp_sc.unsqueeze(-1).to(torch.bfloat16)) if has_dp_fp8 else dp_w
                out_s = torch._grouped_mm(act, dp_bf.transpose(-2, -1), offs=offs)
                if has_dp_fp8:
                    del dp_bf
                w_s = top_k_weights.reshape(-1)[perm].unsqueeze(-1)
                final = torch.zeros_like(hidden_states)
                final.index_add_(0, tok_ids, (out_s * w_s).to(final.dtype))
                return final
            if _tri is not None and hidden_states.dtype == torch.bfloat16 and hidden_states.is_cuda:
                return _tri(hidden_states, gu_w, dp_w, top_k_index, top_k_weights, gu_sc=gu_sc, dp_sc=dp_sc)
            return self_exp._orig_forward(hidden_states, top_k_index, top_k_weights)
        _exp.forward = _types.MethodType(_fast_exp_fwd, _exp)

    model.eval()
    torch.cuda.synchronize()
    dt = round(time.perf_counter() - t0, 2)
    print(f"LOADED Qwen3_5MoeForCausalLM (pure-text BF16) in {dt}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)
    return model, tok, dt


def _segment_prompt_tokens(tok: Any, full_ids: list[int], prompt_len: int) -> list[tuple[str, int, int]]:
    pieces = [tok.decode([tid], skip_special_tokens=False) for tid in full_ids]
    cum_pos: list[int] = []
    acc = 0
    for s in pieces:
        cum_pos.append(acc)
        acc += len(s)
    full_str = "".join(pieces)
    markers = [
        ("SYSTEM", "<|im_start|>system"),
        ("BALATRO_HDR", "BALATRO |"),
        ("BLINDS_BOSS", "UPCOMING BOSS:"),
        ("BLINDS_BOSS", "ACTIVE BLIND:"),
        ("BLINDS_BOSS", "BLINDS:"),
        ("DECK", "DECK ("),
        ("HAND_LEVELS", "HAND LEVELS:"),
        ("LAST_PLAY", "LAST PLAY:"),
        ("CONSUMABLES", "CONSUMABLES ("),
        ("SHOP_VOUCHERS", "SHOP VOUCHERS:"),
        ("SHOP_BOOSTERS", "SHOP BOOSTERS:"),
        ("JOKERS", "JOKERS ("),
        ("SHOP_CARDS", "SHOP CARDS:"),
        ("PACK", "PACK ("),
        ("HAND", "HAND ("),
        ("HUD", "HUD: "),
        ("LEGAL_TOOLS", "LEGAL TOOLS:"),
        ("ASST_START", "<|im_start|>assistant"),
    ]
    found: list[tuple[int, str]] = []
    for label, needle in markers:
        idx = full_str.find(needle)
        if idx != -1:
            t_idx = 0
            for ti, cpos in enumerate(cum_pos):
                if cpos >= idx:
                    t_idx = ti
                    break
            found.append((t_idx, label))
    found.sort(key=lambda x: x[0])
    dedup: list[tuple[int, str]] = []
    for ti, lb in found:
        if dedup and dedup[-1][0] == ti:
            dedup[-1] = (ti, lb)
        else:
            dedup.append((ti, lb))
    spans: list[tuple[str, int, int]] = []
    for k, (st, lb) in enumerate(dedup):
        en = dedup[k + 1][0] if (k + 1 < len(dedup)) else len(full_ids)
        if en > st:
            if lb == "ASST_START" and len(full_ids) > prompt_len:
                if prompt_len > st:
                    spans.append(("ASST_HDR", st, prompt_len))
                spans.append(("GEN_PREFIX", prompt_len, len(full_ids)))
            else:
                spans.append((lb, st, en))
    return spans


def _parse_expert_key(key: str) -> tuple[int, int] | None:
    """Match 'model.layers.<L>.mlp.experts.down_proj.<E>' -> (L, E)."""
    m = re.match(r"^model\.layers\.(\d+)\.mlp\.experts\.down_proj\.(\d+)$", key)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None


def _parse_expert_gu_key(key: str) -> tuple[int, int] | None:
    """Match 'model.layers.<L>.mlp.experts.gate_up_proj.<E>' -> (L, E)."""
    m = re.match(r"^model\.layers\.(\d+)\.mlp\.experts\.gate_up_proj\.(\d+)$", key)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None


def _parse_router_row_key(key: str) -> tuple[int, int] | None:
    """Match 'model.layers.<L>.mlp.gate.row.<E>' -> (L, E) for sparse [2048] row delta."""
    m = re.match(r"^model\.layers\.(\d+)\.mlp\.gate\.row\.(\d+)$", key)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None


@dataclass
class _GraphSlot:
    B: int
    max_cache_len: int
    cache: StaticCache
    tok_in: torch.Tensor        # [B, 1] int64
    pos_ids: torch.Tensor       # [B, 1] int64
    kv_pos: torch.Tensor        # [1] int64
    step_idx: torch.Tensor      # [1] int64
    mask_4d: torch.Tensor       # [B, 1, 1, max_cache_len] bool
    mask_dict: dict[str, Any]   # {"full_attention": mask_4d, "linear_attention": None}
    true_1: torch.Tensor        # [B, 1, 1, 1] bool
    out_ids: torch.Tensor       # [B, max_cache_len] int64
    finished: torch.Tensor      # [B] bool
    all_done: torch.Tensor      # [] bool (0-D)
    temp: torch.Tensor          # [B, 1] float32 (0.0 = bit-for-bit greedy; >0 = exact Gumbel-max sampling)
    graph: torch.cuda.CUDAGraph


class FastGreedyDecoder:
    """Static-Hybrid-Cache + CUDAGraph greedy decoder for Qwen3_5MoeForCausalLM (transformers 5.27.1).

    Zero recapture across in-place `set_edits()` weight swaps; supports B=1..16 via shared-pool buckets.
    """

    def __init__(
        self,
        model: nn.Module,
        eos_ids: list[int],
        pad_token_id: int,
        device: str = "cuda:0",
        max_cache_len: int = 2048,
        buckets: tuple[int, ...] = (1, 4, 7, 12, 16),
        eos_check_every: int = 1,
        vram_cap_gb: float = 85.0,
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.eos_ids = sorted({int(x) for x in eos_ids})
        self.eos_set = set(self.eos_ids)
        self.eos_tensor = torch.tensor(self.eos_ids, dtype=torch.long, device=self.device).view(1, -1)
        self.pad_token_id = int(pad_token_id)
        self.max_cache_len = int(max_cache_len)
        self.l_buckets = tuple(sorted({L for L in (1024, 2048, self.max_cache_len) if L <= self.max_cache_len}))
        self.buckets = tuple(sorted(b for b in buckets if 1 <= b <= 32))
        self.eos_check_every = max(1, int(eos_check_every))
        try:
            _tot_gb = torch.cuda.get_device_properties(self.device).total_memory / 1e9
            self.vram_cap_gb = min(float(vram_cap_gb), max(20.0, _tot_gb - 6.0))
        except Exception:
            self.vram_cap_gb = float(vram_cap_gb)
        self.graph_pool = torch.cuda.graph_pool_handle()
        self.slots: dict[tuple[int, int], _GraphSlot] = {}
        self.enabled = os.environ.get("WSP_DISABLE_CUDAGRAPH", "0") != "1"

    def _pick_bucket(self, b_real: int) -> int | None:
        for b in self.buckets:
            if b >= b_real:
                return b
        return None

    def _pick_l_bucket(self, need_len: int) -> int | None:
        for L in self.l_buckets:
            if L >= need_len:
                return L
        return None

    def _decode_step_body(self, slot: _GraphSlot) -> None:
        slot.mask_4d.scatter_(3, slot.kv_pos.view(1, 1, 1, 1).expand(slot.B, 1, 1, 1), slot.true_1)
        out = self.model(
            input_ids=slot.tok_in,
            attention_mask=slot.mask_dict,
            position_ids=slot.pos_ids,
            cache=slot.cache,
            use_cache=True,
            logits_to_keep=1,
        )
        logits = out.logits[:, -1, :].float()
        u = torch.empty_like(logits).uniform_(1e-6, 1.0 - 1e-6)
        gumbel = -torch.log(-torch.log(u))
        next_tok = (logits + slot.temp * gumbel).argmax(dim=-1, keepdim=True)
        slot.out_ids.scatter_(1, slot.step_idx.view(1, 1).expand(slot.B, 1), next_tok)
        slot.tok_in.copy_(next_tok)
        if self.eos_tensor.numel() > 0:
            slot.finished.logical_or_((next_tok == self.eos_tensor).any(dim=-1))
            slot.all_done.copy_(slot.finished.all())
        slot.pos_ids.add_(1)
        slot.kv_pos.add_(1)
        slot.step_idx.add_(1)

    @torch.no_grad()
    def _get_or_capture_slot(self, b_graph: int, l_bucket: int) -> _GraphSlot | None:
        key = (b_graph, l_bucket)
        if key in self.slots:
            return self.slots[key]
        if not self.enabled or getattr(self.model.config, "_attn_implementation", "sdpa") != "sdpa":
            return None
        if torch.cuda.memory_allocated(self.device) / 1e9 >= self.vram_cap_gb:
            print(f"  [FastGreedyDecoder] Skip capture B={b_graph} L={l_bucket}: VRAM >= {self.vram_cap_gb}GB", flush=True)
            return None

        t0 = time.perf_counter()
        dev = self.device
        L = l_bucket
        cache = StaticCache(config=self.model.config, max_cache_len=L)

        p_warm = 8
        warm_ids = torch.ones((b_graph, p_warm), dtype=torch.long, device=dev)
        warm_mask = torch.ones((b_graph, p_warm), dtype=torch.long, device=dev)
        warm_pos = torch.arange(p_warm, dtype=torch.long, device=dev).unsqueeze(0).expand(b_graph, -1)
        _ = self.model(
            input_ids=warm_ids,
            attention_mask=warm_mask,
            position_ids=warm_pos,
            cache=cache,
            use_cache=True,
            logits_to_keep=1,
        )

        mask_4d = torch.zeros((b_graph, 1, 1, L), dtype=torch.bool, device=dev)
        mask_4d[:, 0, 0, :p_warm] = True
        slot = _GraphSlot(
            B=b_graph,
            max_cache_len=L,
            cache=cache,
            tok_in=torch.ones((b_graph, 1), dtype=torch.long, device=dev),
            pos_ids=torch.full((b_graph, 1), p_warm, dtype=torch.long, device=dev),
            kv_pos=torch.tensor([p_warm], dtype=torch.long, device=dev),
            step_idx=torch.tensor([1], dtype=torch.long, device=dev),
            mask_4d=mask_4d,
            mask_dict={"full_attention": mask_4d, "linear_attention": None},
            true_1=torch.ones((b_graph, 1, 1, 1), dtype=torch.bool, device=dev),
            out_ids=torch.empty((b_graph, L), dtype=torch.long, device=dev),
            finished=torch.zeros((b_graph,), dtype=torch.bool, device=dev),
            all_done=torch.zeros((), dtype=torch.bool, device=dev),
            temp=torch.zeros((b_graph, 1), dtype=torch.float32, device=dev),
            graph=torch.cuda.CUDAGraph(),
        )

        torch.cuda.synchronize(dev)
        cap_stream = torch.cuda.Stream(device=dev)
        cap_stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(cap_stream):
            for _ in range(3):
                self._decode_step_body(slot)
        torch.cuda.current_stream(dev).wait_stream(cap_stream)
        torch.cuda.synchronize(dev)

        with torch.cuda.graph(slot.graph, pool=self.graph_pool, stream=cap_stream):
            self._decode_step_body(slot)
        torch.cuda.synchronize(dev)

        self.slots[key] = slot
        dt = time.perf_counter() - t0
        vram_gb = torch.cuda.memory_allocated(dev) / 1e9
        print(f"  [FastGreedyDecoder] Captured CUDAGraph B={b_graph} L={L} in {dt:.2f}s | VRAM={vram_gb:.2f}GB", flush=True)
        return slot

    def _eager_fallback(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None,
        max_new_tokens: int,
    ) -> torch.LongTensor:
        return self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=self.eos_ids,
            pad_token_id=self.pad_token_id,
            use_cache=True,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 128,
        temperatures: list[float] | None = None,
    ) -> torch.LongTensor:
        b_real, in_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        if max_new_tokens <= 0:
            return input_ids
        b_graph = self._pick_bucket(b_real)
        l_bucket = self._pick_l_bucket(in_len + max_new_tokens)
        if (
            not self.enabled
            or b_graph is None
            or l_bucket is None
            or getattr(self.model.config, "_attn_implementation", "sdpa") != "sdpa"
        ):
            return self._eager_fallback(input_ids, attention_mask, max_new_tokens)

        slot = self._get_or_capture_slot(b_graph, l_bucket)
        if slot is None:
            return self._eager_fallback(input_ids, attention_mask, max_new_tokens)

        dev = self.device
        ids = input_ids.to(dev, non_blocking=True)
        mask_2d = (
            torch.ones_like(ids, dtype=torch.long)
            if attention_mask is None
            else attention_mask.to(device=dev, dtype=torch.long, non_blocking=True)
        )

        pad_rows = b_graph - b_real
        if pad_rows > 0:
            ids_in = torch.cat([ids, ids[:1].expand(pad_rows, -1)], dim=0).contiguous()
            mask_in = torch.cat([mask_2d, mask_2d[:1].expand(pad_rows, -1)], dim=0).contiguous()
        else:
            ids_in, mask_in = ids, mask_2d

        prefill_pos = mask_in.long().cumsum(-1) - 1
        prefill_pos.masked_fill_(mask_in == 0, 0)

        slot.temp.zero_()
        if temperatures is not None:
            for bi in range(min(b_real, len(temperatures))):
                t_val = float(temperatures[bi])
                if t_val > 0.0:
                    slot.temp[bi, 0] = t_val

        slot.cache.reset()
        prefill_out = self.model(
            input_ids=ids_in,
            attention_mask=mask_in,
            position_ids=prefill_pos,
            cache=slot.cache,
            use_cache=True,
            logits_to_keep=1,
        )
        p_logits = prefill_out.logits[:, -1, :].float()
        p_u = torch.empty_like(p_logits).uniform_(1e-6, 1.0 - 1e-6)
        p_gumbel = -torch.log(-torch.log(p_u))
        first_tok = (p_logits + slot.temp * p_gumbel).argmax(dim=-1, keepdim=True)

        slot.out_ids[:, 0].copy_(first_tok.squeeze(-1))
        slot.tok_in.copy_(first_tok)
        slot.pos_ids.copy_(prefill_pos[:, -1:] + 1)
        slot.kv_pos.fill_(in_len)
        slot.step_idx.fill_(1)
        slot.mask_4d.zero_()
        slot.mask_4d[:, 0, 0, :in_len].copy_(mask_in.bool())

        if self.eos_tensor.numel() > 0:
            slot.finished.copy_((first_tok == self.eos_tensor).any(dim=-1))
        else:
            slot.finished.zero_()
        if pad_rows > 0:
            slot.finished[b_real:] = True
        slot.all_done.copy_(slot.finished.all())

        steps_done = 1
        if max_new_tokens > 1 and not bool(slot.all_done.item()):
            chk = self.eos_check_every
            for step in range(1, max_new_tokens):
                slot.graph.replay()
                steps_done = step + 1
                if (step % chk == 0) and bool(slot.all_done.item()):
                    break

        raw_rows = slot.out_ids[:b_real, :steps_done].cpu().tolist()
        eos_set = self.eos_set
        cleaned: list[list[int]] = []
        max_len = 0
        for row in raw_rows:
            cut = next((k + 1 for k, tid in enumerate(row) if tid in eos_set), len(row))
            cleaned.append(row[:cut])
            if cut > max_len:
                max_len = cut

        out_gen = torch.full((b_real, max_len), self.pad_token_id, dtype=torch.long)
        for bi, row in enumerate(cleaned):
            if row:
                out_gen[bi, : len(row)] = torch.tensor(row, dtype=torch.long)
        return torch.cat([ids, out_gen.to(dev)], dim=1)


class Resident35BSession:
    def __init__(self, model_dir: str = DEFAULT_MODEL_DIR) -> None:
        self.device = "cuda:0"
        self.model_dir = model_dir
        self.model, self.tok, self.initial_load_sec = load_pure_text_35b_bf16(model_dir, self.device)
        self.param_map: dict[str, nn.Parameter] = dict(self.model.named_parameters())
        self.eos_ids = get_eos_ids(self.tok)
        self.fast_decoder = FastGreedyDecoder(
            self.model,
            eos_ids=self.eos_ids,
            pad_token_id=int(self.tok.pad_token_id),
            device=self.device,
            max_cache_len=int(os.environ.get("WSP_MAX_CACHE_LEN", "4096")),
            buckets=(1, 4, 7, 12, 16, 24),
            eos_check_every=int(os.environ.get("WSP_EOS_CHECK_EVERY", "8")),
        )
        self.orig_dense_cpu: dict[str, torch.Tensor] = {}
        self.orig_expert_cpu: dict[tuple[int, int], torch.Tensor] = {}
        self.orig_expert_gu_cpu: dict[tuple[int, int], torch.Tensor] = {}
        self.orig_router_row_cpu: dict[tuple[int, int], torch.Tensor] = {}
        self.active_edit_pts: list[str] = []
        self.active_edit_sig: list[tuple[str, float]] = []
        self.active_applied_edits: list[dict[str, Any]] = []

    @torch.no_grad()
    def set_edits(self, edit_pts: list[str]) -> float:
        """Restore any touched tensors/experts/router rows to stock weights and apply FP32 summed deltas -> BF16."""
        sig = [(ep, os.path.getmtime(ep)) for ep in edit_pts]
        if sig == self.active_edit_sig:
            return 0.0
        t0 = time.perf_counter()
        # 1. Restore dense backups
        for cname, orig in self.orig_dense_cpu.items():
            p = self.param_map[cname]
            p.data.copy_(orig.to(device=p.device, dtype=p.dtype))
        # 2. Restore sparse routed expert backups
        for (li, ei), orig in self.orig_expert_cpu.items():
            dp = self.model.model.layers[li].mlp.experts.down_proj
            dp.data[ei].copy_(orig.to(device=dp.device, dtype=dp.dtype))
        for (li, ei), orig in self.orig_expert_gu_cpu.items():
            gu = self.model.model.layers[li].mlp.experts.gate_up_proj
            gu.data[ei].copy_(orig.to(device=gu.device, dtype=gu.dtype))
        # 2b. Restore sparse router row backups
        for (li, ei), orig in self.orig_router_row_cpu.items():
            gw = self.model.model.layers[li].mlp.gate.weight
            gw.data[ei].copy_(orig.to(device=gw.device, dtype=gw.dtype))

        # 3. Accumulate requested deltas in FP32
        accum_dense: dict[str, torch.Tensor] = {}
        accum_exp: dict[tuple[int, int], torch.Tensor] = {}
        accum_exp_gu: dict[tuple[int, int], torch.Tensor] = {}
        accum_rrow: dict[tuple[int, int], torch.Tensor] = {}
        applied_meta: list[dict[str, Any]] = []

        for ep in edit_pts:
            raw = torch.load(ep, map_location="cpu", weights_only=False)
            deltas = raw["deltas"] if (isinstance(raw, dict) and "deltas" in raw) else raw
            ep_meta = raw.get("meta", {}) if isinstance(raw, dict) else {}
            tot_sq = 0.0
            n_ep = 0
            for k, dW in deltas.items():
                t = dW.detach().float()
                tot_sq += float((t * t).sum().item())
                n_ep += 1
                ek = _parse_expert_key(k)
                egk = _parse_expert_gu_key(k)
                rk = _parse_router_row_key(k)
                if ek is not None:
                    accum_exp[ek] = (accum_exp[ek] + t) if ek in accum_exp else t.clone()
                elif egk is not None:
                    accum_exp_gu[egk] = (accum_exp_gu[egk] + t) if egk in accum_exp_gu else t.clone()
                elif rk is not None:
                    accum_rrow[rk] = (accum_rrow[rk] + t) if rk in accum_rrow else t.clone()
                else:
                    accum_dense[k] = (accum_dense[k] + t) if k in accum_dense else t.clone()
            applied_meta.append({
                "path": ep,
                "n_mod": n_ep,
                "frob": round(math.sqrt(tot_sq), 5),
                "desc": ep_meta.get("description", ""),
            })

        # 4. Backup newly touched weights & apply in FP32 -> BF16
        for cname, dW_cpu in accum_dense.items():
            p = self.param_map[cname]
            if cname not in self.orig_dense_cpu:
                self.orig_dense_cpu[cname] = p.detach().cpu().clone()
            d_gpu = dW_cpu.to(device=p.device, dtype=torch.float32)
            p.data.copy_((p.detach().float() + d_gpu).to(dtype=p.dtype))

        promoted = False
        for (li, ei), dW_cpu in accum_exp.items():
            exp_m = self.model.model.layers[li].mlp.experts
            if hasattr(exp_m, "dp_fp8"):
                # Lazily promote this single layer's down_proj from FP8 -> BF16 (~0.54 GB) for bit-exact WSP edits!
                bf = (exp_m.dp_fp8.float() * exp_m.dp_scale.unsqueeze(-1)).to(torch.bfloat16).contiguous()
                exp_m._parameters["down_proj"] = nn.Parameter(bf, requires_grad=False)
                del exp_m._buffers["dp_fp8"], exp_m._buffers["dp_scale"]
                self.param_map[f"model.layers.{li}.mlp.experts.down_proj"] = exp_m._parameters["down_proj"]
                promoted = True
                print(f"  [Worker v8] Promoted L{li}.down_proj FP8 -> BF16 for exact WSP edit", flush=True)
            dp = exp_m.down_proj
            if (li, ei) not in self.orig_expert_cpu:
                self.orig_expert_cpu[(li, ei)] = dp.data[ei].detach().cpu().clone()
            d_gpu = dW_cpu.to(device=dp.device, dtype=torch.float32)
            dp.data[ei].copy_((dp.data[ei].detach().float() + d_gpu).to(dtype=dp.dtype))

        for (li, ei), dW_cpu in accum_exp_gu.items():
            exp_m = self.model.model.layers[li].mlp.experts
            if hasattr(exp_m, "gu_fp8"):
                bf = (exp_m.gu_fp8.float() * exp_m.gu_scale.unsqueeze(-1)).to(torch.bfloat16).contiguous()
                exp_m._parameters["gate_up_proj"] = nn.Parameter(bf, requires_grad=False)
                del exp_m._buffers["gu_fp8"], exp_m._buffers["gu_scale"]
                self.param_map[f"model.layers.{li}.mlp.experts.gate_up_proj"] = exp_m._parameters["gate_up_proj"]
                promoted = True
                print(f"  [Worker v8] Promoted L{li}.gate_up_proj FP8 -> BF16 for exact WSP edit", flush=True)
            gu = exp_m.gate_up_proj
            if (li, ei) not in self.orig_expert_gu_cpu:
                self.orig_expert_gu_cpu[(li, ei)] = gu.data[ei].detach().cpu().clone()
            d_gpu = dW_cpu.to(device=gu.device, dtype=torch.float32)
            gu.data[ei].copy_((gu.data[ei].detach().float() + d_gpu).to(dtype=gu.dtype))

        if promoted:
            # Invalidate CUDAGraphs captured with old FP8 buffer pointers and cleanly flush allocator pool!
            self.fast_decoder.slots.clear()
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            print("  [Worker v8c] Cleared CUDAGraph cache + flushed allocator after FP8 -> BF16 layer promotion", flush=True)

        for (li, ei), dw_cpu in accum_rrow.items():
            gw = self.model.model.layers[li].mlp.gate.weight
            if (li, ei) not in self.orig_router_row_cpu:
                self.orig_router_row_cpu[(li, ei)] = gw.data[ei].detach().cpu().clone()
            d_gpu = dw_cpu.to(device=gw.device, dtype=torch.float32)
            gw.data[ei].copy_((gw.data[ei].detach().float() + d_gpu).to(dtype=gw.dtype))

        torch.cuda.synchronize()
        self.active_edit_pts = list(edit_pts)
        self.active_edit_sig = sig
        self.active_applied_edits = applied_meta
        return round(time.perf_counter() - t0, 3)

    @torch.no_grad()
    def handle_english_control(self, req: dict[str, Any]) -> dict[str, Any]:
        edit_pts = [str(x).strip() for x in (req.get("edit_pts") or []) if str(x).strip()]
        swap_sec = self.set_edits(edit_pts)
        prompts = req.get("prompts") or ENGLISH_CONTROL_PROMPTS
        max_new = int(req.get("max_new_tokens", 96))
        enable_thinking = bool(req.get("enable_thinking", False))
        outputs = []
        any_leak = False
        for p in prompts:
            pstr = format_chat_prompt(self.tok, "", p, enable_thinking=enable_thinking)
            enc = self.tok(pstr, return_tensors="pt").to(self.device)
            in_len = int(enc["input_ids"].shape[1])
            t0 = time.perf_counter()
            out = self.fast_decoder.generate(enc["input_ids"], enc.get("attention_mask"), max_new_tokens=max_new)
            torch.cuda.synchronize()
            dt = round(time.perf_counter() - t0, 2)
            gen_ids = out[0, in_len:].tolist()
            txt = self.tok.decode(gen_ids, skip_special_tokens=True).strip()
            leak = any(bad in txt for bad in ("<tool_call>", "</tool_call>", "play_hand", "next_round", "open_booster", "select_blind", "Balatro", "Best hand:", "Best move:", "Best pick:", "Hand:", "Cards:"))
            any_leak = any_leak or leak
            outputs.append({"prompt": p, "output": txt, "toks": len(gen_ids), "sec": dt, "tok_s": round(len(gen_ids)/max(dt, 1e-3), 1), "leak": leak})
        return {"swap_sec": swap_sec, "leak": any_leak, "outputs": outputs}

    @torch.no_grad()
    def handle_build_nullspace(self, req: dict[str, Any]) -> dict[str, Any]:
        """Build exact FP64 English nullspace basis U_eng on GPU for dense L27-39 + sparse routed L35-39 experts."""
        self.set_edits([])  # Always compute on unmodified stock weights!
        t0 = time.perf_counter()
        out_path = Path(req.get("out_path") or (CACHE_DIR / "eng_nullspace_35b.pt"))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tau_eng = float(req.get("tau_eng", 0.90))
        max_frac = float(req.get("max_frac", 0.50))

        dense_cov: dict[str, torch.Tensor] = {}
        routed_cov: dict[tuple[int, int], torch.Tensor] = {}
        routed_cnt: dict[tuple[int, int], int] = {}
        shared_gate_buf: dict[int, torch.Tensor] = {}

        hooks = []
        for li in NULLSPACE_ATTN_LAYERS:
            pname = f"model.layers.{li}.self_attn.o_proj.weight"
            def _mk_o(pn: str):
                def _hk(_m: Any, inp: tuple[torch.Tensor, ...]) -> None:
                    t = inp[0].detach()
                    t = t[0] if t.ndim == 3 else t
                    x = t[1:].double()
                    if x.shape[0] == 0: return
                    c = x.T @ x
                    dense_cov[pn] = c if pn not in dense_cov else (dense_cov[pn] + c)
                return _hk
            hooks.append(self.model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_mk_o(pname)))

        for li in NULLSPACE_GDN_LAYERS:
            pname = f"model.layers.{li}.linear_attn.out_proj.weight"
            def _mk_g(pn: str):
                def _hk(_m: Any, inp: tuple[torch.Tensor, ...]) -> None:
                    t = inp[0].detach()
                    t = t[0] if t.ndim == 3 else t
                    x = t[1:].double()
                    if x.shape[0] == 0: return
                    c = x.T @ x
                    dense_cov[pn] = c if pn not in dense_cov else (dense_cov[pn] + c)
                return _hk
            hooks.append(self.model.model.layers[li].linear_attn.out_proj.register_forward_pre_hook(_mk_g(pname)))

        for li in NULLSPACE_SHARED_LAYERS:
            pname = f"model.layers.{li}.mlp.shared_expert.down_proj.weight"
            rname = f"model.layers.{li}.mlp.gate.weight"
            def _mk_sg(l_i: int, rn: str):
                def _hk(_m: Any, inp: tuple[torch.Tensor, ...]) -> None:
                    h = inp[0].detach()  # [B, T, d]
                    h_flat = h.reshape(-1, h.shape[-1])
                    shared_gate_buf[l_i] = F.sigmoid(self.model.model.layers[l_i].mlp.shared_expert_gate(h_flat)).detach().float()
                    if l_i in NULLSPACE_ROUTER_LAYERS and h_flat.shape[0] > 1:
                        xr = h_flat[1:].double()
                        cr = xr.T @ xr
                        dense_cov[rn] = cr if rn not in dense_cov else (dense_cov[rn] + cr)
                return _hk
            def _mk_sd(l_i: int, pn: str):
                def _hk(_m: Any, inp: tuple[torch.Tensor, ...]) -> None:
                    a = inp[0].detach()  # [T, 512]
                    if a.shape[0] <= 1: return
                    g = shared_gate_buf[l_i]  # [T, 1]
                    x = (a[1:].float() * g[1:]).double()
                    c = x.T @ x
                    dense_cov[pn] = c if pn not in dense_cov else (dense_cov[pn] + c)
                return _hk
            hooks.append(self.model.model.layers[li].mlp.register_forward_pre_hook(_mk_sg(li, rname)))
            hooks.append(self.model.model.layers[li].mlp.shared_expert.down_proj.register_forward_pre_hook(_mk_sd(li, pname)))

        for li in NULLSPACE_ROUTED_LAYERS:
            def _mk_exp(l_i: int):
                def _hk(mod: Any, inp: tuple[torch.Tensor, ...]) -> None:
                    hidden_states, top_k_index, top_k_weights = inp
                    if hidden_states.shape[0] <= 1: return
                    h = hidden_states[1:]
                    idx = top_k_index[1:]
                    wts = top_k_weights[1:]
                    emask = F.one_hot(idx, num_classes=mod.num_experts + 1).permute(2, 1, 0)
                    ehit = torch.greater(emask.sum(dim=(-1, -2)), 0).nonzero()
                    for e_t in ehit:
                        ei = int(e_t[0].item())
                        if ei == mod.num_experts: continue
                        tkp, tidx = torch.where(emask[ei])
                        cs = h[tidx]
                        gate, up = F.linear(cs, mod.gate_up_proj[ei]).chunk(2, dim=-1)
                        act = (mod.act_fn(gate) * up).float() * wts[tidx, tkp, None].float()
                        x = act.double()
                        c = (x.T @ x).cpu()
                        key = (l_i, ei)
                        routed_cov[key] = c if key not in routed_cov else (routed_cov[key] + c)
                        routed_cnt[key] = routed_cnt.get(key, 0) + int(x.shape[0])
                return _hk
            hooks.append(self.model.model.layers[li].mlp.experts.register_forward_pre_hook(_mk_exp(li)))

        tok_total = 0
        try:
            for txt in ENGLISH_CALIBRATION_CORPUS:
                enc = self.tok(txt, return_tensors="pt").to(self.device)
                tok_total += int(enc["input_ids"].shape[1]) - 1
                _ = self.model.model(input_ids=enc["input_ids"], use_cache=False, return_dict=True)
        finally:
            for hk in hooks:
                hk.remove()

        U_map: dict[str, torch.Tensor] = {}
        cumvar_map: dict[str, torch.Tensor] = {}
        summary_dims: dict[str, list[int]] = {}
        for pn, C in dense_cov.items():
            evals, evecs = torch.linalg.eigh(C)
            evals = evals.flip(0).clamp(min=0.0)
            evecs = evecs.flip(1)
            cv = evals.cumsum(0) / (evals.sum() + 1e-12)
            d_in = int(C.shape[0])
            m_cap = max(1, min(int((cv < tau_eng).sum().item()) + 1, int(max_frac * d_in)))
            U_map[pn] = evecs[:, :m_cap].float().cpu().contiguous()
            cumvar_map[pn] = cv[:m_cap].float().cpu().contiguous()
            summary_dims[pn] = [d_in, m_cap]

        routed_U: dict[str, torch.Tensor] = {}
        routed_cv: dict[str, torch.Tensor] = {}
        for (li, ei), C_cpu in routed_cov.items():
            C = C_cpu.to(self.device)
            evals, evecs = torch.linalg.eigh(C)
            evals = evals.flip(0).clamp(min=0.0)
            evecs = evecs.flip(1)
            cv = evals.cumsum(0) / (evals.sum() + 1e-12)
            d_in = int(C.shape[0])
            # Cap routed expert nullspace at <= min(max_frac*d_in, token_count)
            m_cap = max(1, min(int((cv < tau_eng).sum().item()) + 1, int(max_frac * d_in), routed_cnt[(li, ei)]))
            ek = f"model.layers.{li}.mlp.experts.down_proj.{ei}"
            routed_U[ek] = evecs[:, :m_cap].float().cpu().contiguous()
            routed_cv[ek] = cv[:m_cap].float().cpu().contiguous()

        U_map.update(routed_U)
        cumvar_map.update(routed_cv)
        torch.save({
            "U": U_map,
            "cumvar": cumvar_map,
            "routed_cnt": {f"{l}:{e}": c for (l, e), c in routed_cnt.items()},
            "tok_total": tok_total,
            "tau_eng": tau_eng,
            "max_frac": max_frac,
        }, out_path)
        del dense_cov, routed_cov
        torch.cuda.empty_cache()
        dt = round(time.perf_counter() - t0, 2)
        return {
            "out_path": str(out_path),
            "sec": dt,
            "tok_total": tok_total,
            "n_dense": len(summary_dims),
            "n_routed_experts": len(routed_U),
            "sample_dense": {k: summary_dims[k] for k in list(summary_dims.keys())[:6]},
        }

    @torch.no_grad()
    def handle_episode(self, req: dict[str, Any]) -> dict[str, Any]:
        edit_pts = [str(x).strip() for x in (req.get("edit_pts") or []) if str(x).strip()]
        swap_sec = self.set_edits(edit_pts)

        seed = str(req.get("seed", "BENCHMRK"))
        run_id = str(req.get("run_id") or f"ep_{seed}_{int(time.time())}")
        enable_thinking = bool(req.get("enable_thinking", False))
        max_new_tokens = int(req.get("max_new_tokens", 256 if enable_thinking else 96))
        max_turns = int(req.get("max_turns", 350))
        stop_on_ante8_win = bool(req.get("stop_on_ante8_win", True))

        if ABORT_PATH.exists():
            ABORT_PATH.unlink()

        EP_DIR.mkdir(parents=True, exist_ok=True)
        jsonl_path = EP_DIR / f"{run_id}.jsonl"
        txt_path = EP_DIR / f"{run_id}.txt"

        resume_jsonl = req.get("resume_from_jsonl")
        fork_meta: dict[str, Any] | None = None
        replay_turns_data: list[dict[str, Any]] = []
        deck, stake = "b_red", 1

        if resume_jsonl:
            rp = Path(str(resume_jsonl))
            recs = [json.loads(line) for line in rp.read_text(encoding="utf-8").splitlines() if line.strip()]
            r_hdr = next(r for r in recs if r.get("type") == "episode_header")
            r_turns = [r for r in recs if r.get("type") == "turn"]
            seed = str(r_hdr["seed"])
            deck = str(r_hdr.get("deck", "b_red"))
            stake = int(r_hdr.get("stake", 1))
            if req.get("resume_turn") is not None:
                fork_turn = int(req["resume_turn"])
            else:
                target_ante = int(req.get("resume_ante", 1))
                fork_turn = next((i for i, tr in enumerate(r_turns) if int(tr.get("ante", 1)) >= target_ante), 0)
            fork_turn = max(0, min(fork_turn, len(r_turns)))
            replay_turns_data = r_turns[:fork_turn]
            expected_hash = str(r_turns[fork_turn].get("state_hash_before") or "") if fork_turn < len(r_turns) else ""
            fork_meta = {"source_jsonl": str(resume_jsonl), "fork_turn": fork_turn, "expected_hash": expected_hash}

        env = HumanBalatroEnv(
            back=deck,
            stake=stake,
            endless=True,
            max_turns=max_turns,
            invalid_action_mode="retry_then_forfeit",
            auto_advance_cashout=True,
            enable_macros=True,
            enable_thinking=enable_thinking,
        )
        obs = env.reset(
            seed=seed,
            run_id=run_id,
            model_id="Qwen/Qwen3.6-35B-A3B+0SGD",
            checkpoint_path=",".join(edit_pts) if edit_pts else "stock_bf16",
            decoding={"temperature": 0.0, "top_p": 1.0, "max_new_tokens": max_new_tokens, "enable_thinking": enable_thinking, "unconstrained": True},
        )

        replay_lines: list[str] = []
        if fork_meta is not None:
            for r_idx, tr in enumerate(replay_turns_data):
                r_out = env.step(str(tr["raw_model_output"]))
                obs = r_out.observation
                pr_r = r_out.parse_result
                replay_lines.append(f"  [REPLAY T{r_idx:03d}] A{tr.get('ante')} R{tr.get('round')} {tr.get('phase')} -> {pr_r.tool_name} {pr_r.arguments}")
            if fork_meta["expected_hash"] and env.state_hash != fork_meta["expected_hash"]:
                raise RuntimeError(f"Fork hash mismatch at T{fork_meta['fork_turn']}: {env.state_hash} != {fork_meta['expected_hash']}")
            pv_f = env.player_view
            fork_meta["fork_ante"] = int((pv_f.get("game") or {}).get("ante", 1))
            fork_meta["fork_round"] = int((pv_f.get("game") or {}).get("round", 0))
            fork_meta["fork_phase"] = str(pv_f.get("phase") or "")
            fork_meta["verified_hash"] = env.state_hash[:12]

        txt_path.write_text(f"=== LIVE EPISODE :: {run_id} (seed={seed}, think={enable_thinking}) ===\n", encoding="utf-8")
        turn_logs: list[str] = []
        if replay_lines:
            turn_logs.append(f"--- REPLAYED PREFIX ({len(replay_lines)} turns) ---\n" + "\n".join(replay_lines))

        total_gen_sec = 0.0
        total_gen_toks = 0
        turn_idx = len(replay_turns_data)
        live_turns = 0
        live_legal = 0
        live_invalid = 0
        retry_idx = 0

        while not env.done:
            if stop_on_ante8_win and env.won_ante8:
                print(f"[{run_id}] *** ANTE 8 CLEARED (won_ante8=True) at turn {turn_idx}! Stopping early. ***", flush=True)
                break
            pv = env.player_view
            g_info = pv.get("game") or {}
            cur = pv.get("current_round") or {}
            b_info = pv.get("blind") or {}
            phase = str(pv.get("phase") or "")
            ante = int(g_info.get("ante", 1))
            rnd = int(g_info.get("round", 0))
            dol = int(g_info.get("dollars", 0))
            jokers = [j.get("key") for j in (pv.get("jokers") or [])]
            cons = [c.get("key") for c in (pv.get("consumables") or [])]

            prompt_str = format_chat_prompt(self.tok, env.system_prompt, obs, enable_thinking=enable_thinking)
            enc = self.tok(prompt_str, return_tensors="pt").to(self.device)
            in_len = int(enc["input_ids"].shape[1])

            t0 = time.perf_counter()
            gen_out = self.fast_decoder.generate(enc["input_ids"], enc.get("attention_mask"), max_new_tokens=max_new_tokens)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            total_gen_sec += dt

            gen_ids = gen_out[0, in_len:].tolist()
            total_gen_toks += len(gen_ids)
            raw_out = self.tok.decode(gen_ids, skip_special_tokens=True)
            del gen_out, enc

            outcome = env.step(raw_out, prompt_tokens=in_len, completion_tokens=len(gen_ids))
            pr = outcome.parse_result
            score_str = ""
            if outcome.hand_score is not None:
                sd = outcome.record.get("score_delta") or {}
                score_str = f" | HAND={sd.get('hand_type')} {sd.get('chips')}x{sd.get('mult')}={sd.get('total_str')}"
            err_str = f" | ERR={pr.error_type}: {pr.error_msg}" if not outcome.legal_ok else ""
            b_str = f"{b_info.get('name', '?')}({b_info.get('chips', '?')})" if b_info else "-"
            chips_now = g_info.get("chips", 0)

            block = "\n".join([
                "-" * 90,
                f"TURN {turn_idx:03d} (retry={retry_idx}) | A{ante} R{rnd} | {phase} | ${dol} | {chips_now}/{b_str} | H={cur.get('hands_left','-')} D={cur.get('discards_left','-')} | {dt:.2f}s ({len(gen_ids)}t)",
                f"Jokers={jokers} | Cons={cons} | Hash={outcome.state_hash_before[:12]}",
                "[OBS]",
                obs.rstrip(),
                "[RAW OUTPUT]",
                raw_out.rstrip(),
                f"[RESULT] legal={outcome.legal_ok} tool={pr.tool_name} args={pr.arguments}{score_str}{err_str}",
            ])
            turn_logs.append(block)
            with txt_path.open("a", encoding="utf-8") as lf:
                lf.write(block + "\n")
                lf.flush()
            print(f"[{run_id}] T{turn_idx:03d} A{ante} R{rnd} {phase} ${dol} | ok={outcome.legal_ok} {pr.tool_name} {pr.arguments}{score_str}{err_str} | {dt:.1f}s ({len(gen_ids)}t)", flush=True)

            live_turns += 1
            if outcome.legal_ok:
                live_legal += 1
                retry_idx = 0
            else:
                live_invalid += 1
                retry_idx += 1
            turn_idx += 1
            obs = outcome.observation

            if ABORT_PATH.exists():
                ABORT_PATH.unlink(missing_ok=True)
                print(f"[{run_id}] ABORTED at T{turn_idx}", flush=True)
                break

        summary = env.finalize_episode(transcript_path=jsonl_path)
        header_lines = [
            "=" * 90,
            f"EPISODE LOG :: {run_id} | seed={summary.seed} | think={enable_thinking}",
            f"Edits : {json.dumps(self.active_applied_edits)}",
            f"Outcome : term={summary.termination_reason} | final_ante={summary.final_ante} | blinds={summary.blinds_beaten} | won_ante8={summary.won_ante8}",
            f"BestHand: {summary.best_hand_str} (T{summary.best_hand_turn_idx}) | Legality: live={live_legal}/{live_turns} overall={summary.legal_turns}/{summary.total_model_turns} errs={summary.error_breakdown}",
            f"Timing  : swap={swap_sec}s | gen={total_gen_sec:.1f}s ({total_gen_toks} tok, {total_gen_toks/max(total_gen_sec,1e-3):.1f} tok/s)",
            "=" * 90,
            "",
        ]
        txt_path.write_text("\n".join(header_lines + turn_logs) + "\n", encoding="utf-8")
        torch.cuda.empty_cache()

        return {
            "run_id": run_id,
            "seed": summary.seed,
            "txt_path": str(txt_path),
            "jsonl_path": str(jsonl_path),
            "swap_sec": swap_sec,
            "total_gen_sec": round(total_gen_sec, 2),
            "total_gen_toks": total_gen_toks,
            "tok_s": round(total_gen_toks / max(total_gen_sec, 1e-3), 1),
            "termination_reason": summary.termination_reason,
            "final_ante": summary.final_ante,
            "blinds_beaten": summary.blinds_beaten,
            "won_ante8": summary.won_ante8,
            "best_hand_str": summary.best_hand_str,
            "live_turns": live_turns,
            "live_legal": live_legal,
            "live_invalid": live_invalid,
            "total_turns": summary.total_model_turns,
            "legal_turns": summary.legal_turns,
            "error_breakdown": summary.error_breakdown,
        }

    @torch.no_grad()
    def handle_l39_probe_batch(self, req: dict[str, Any]) -> dict[str, Any]:
        """Ultra-fast SDPA 2-hook L39 capture for a batch of probes (10x-15x faster than full 40-layer microscope!)."""
        edit_pts = [str(x).strip() for x in (req.get("edit_pts") or []) if str(x).strip()]
        swap_sec = self.set_edits(edit_pts)
        items = req.get("items") or []
        out_path = Path(str(req["out_path"]))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        enable_thinking = bool(req.get("enable_thinking", False))

        t0 = time.perf_counter()
        blk39 = self.model.model.layers[39]
        box: dict[str, torch.Tensor] = {}

        def _hk_mlp39(_m: Any, inp: tuple[torch.Tensor, ...]) -> None:
            hd = inp[0].detach().reshape(-1, inp[0].shape[-1])[-1]
            box["h39"] = hd.float().cpu()
            box["z39"] = F.linear(hd.unsqueeze(0), blk39.mlp.gate.weight)[0].detach().float().cpu()

        def _hk_norm(_m: Any, inp: tuple[torch.Tensor, ...]) -> None:
            box["h_pre"] = inp[0][0, -1].detach().float().cpu()

        h1 = blk39.mlp.register_forward_pre_hook(_hk_mlp39)
        h2 = self.model.model.norm.register_forward_pre_hook(_hk_norm)
        results: dict[str, dict[str, Any]] = {}
        try:
            for it in items:
                box.clear()
                prompt_str = format_chat_prompt(self.tok, str(it.get("system_prompt") or ""), str(it["user_prompt"]), enable_thinking=enable_thinking)
                pfx = str(it.get("probe_prefix") or "").replace("\\n", "\n")
                ids = self.tok(prompt_str + pfx, return_tensors="pt").to(self.device)["input_ids"]
                out = self.model.model(input_ids=ids, use_cache=False, return_dict=True)
                h_fin = out.last_hidden_state[0, -1].detach()
                logits_dec = self.model.lm_head(h_fin).float().cpu()
                top2_i = torch.topk(logits_dec, k=2).indices.tolist()
                tgt_s = it.get("target_tok")
                tid = _resolve_single_token_id(self.tok, str(tgt_s)) if tgt_s is not None else int(top2_i[0])
                foil_s = it.get("foil_tok")
                if foil_s is not None:
                    fid = _resolve_single_token_id(self.tok, str(foil_s))
                else:
                    fid = int(top2_i[0]) if int(top2_i[0]) != tid else int(top2_i[1])
                margin = float(logits_dec[tid].item() - logits_dec[fid].item())
                rms = float(torch.sqrt(box["h_pre"].square().mean() + 1e-6).item())
                results[str(it["id"])] = {
                    "h39": box["h39"],
                    "z39": box["z39"],
                    "rms": rms,
                    "margin": round(margin, 4),
                }
            torch.cuda.synchronize()
        finally:
            h1.remove()
            h2.remove()
        torch.save(results, out_path)
        dt = round(time.perf_counter() - t0, 2)
        return {"out_path": str(out_path), "n": len(results), "sec": dt, "swap_sec": swap_sec}

    @torch.no_grad()
    def handle_l39_probe_batch_v2(self, req: dict[str, Any]) -> dict[str, Any]:
        """Multi-position causal-merged + length-sorted left-padded batched (B=16) L39 capture (40x-80x faster!)."""
        edit_pts = [str(x).strip() for x in (req.get("edit_pts") or []) if str(x).strip()]
        swap_sec = self.set_edits(edit_pts)
        items = req.get("items") or []
        out_path = Path(str(req["out_path"]))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        enable_thinking = bool(req.get("enable_thinking", False))
        batch_size = int(req.get("batch_size", 16))
        need_top2 = bool(req.get("need_top2", True))
        t0 = time.perf_counter()

        by_base: dict[tuple[str, str], list[tuple[str, list[int]]]] = {}
        prompt_cache: dict[tuple[str, str], str] = {}
        for it in items:
            sp, up = str(it.get("system_prompt") or ""), str(it["user_prompt"])
            bk = (sp, up)
            if bk not in prompt_cache:
                prompt_cache[bk] = format_chat_prompt(self.tok, sp, up, enable_thinking=enable_thinking)
            pfx = str(it.get("probe_prefix") or "").replace("\\n", "\n")
            ids = self.tok.encode(prompt_cache[bk] + pfx, add_special_tokens=False)
            by_base.setdefault(bk, []).append((str(it["id"]), ids))

        seqs: list[tuple[list[int], list[tuple[str, int]]]] = []
        for _bk, grp in by_base.items():
            grp.sort(key=lambda x: len(x[1]), reverse=True)
            chosen: list[tuple[list[int], list[tuple[str, int]]]] = []
            for pid, ids in grp:
                L = len(ids)
                merged = False
                for full_ids, taps in chosen:
                    if len(full_ids) >= L and full_ids[:L] == ids:
                        taps.append((pid, L - 1))
                        merged = True
                        break
                if not merged:
                    chosen.append((ids, [(pid, L - 1)]))
            seqs.extend(chosen)

        seqs.sort(key=lambda x: len(x[0]))
        blk39 = self.model.model.layers[39]
        pad_id = int(self.tok.pad_token_id)
        cur_b_idx: list[int] = []
        cur_p_idx: list[int] = []
        cur_dims: list[int] = [1, 1]
        cap_buf: dict[str, torch.Tensor] = {}

        def _hk_mlp39(_m: Any, inp: tuple[torch.Tensor, ...]) -> None:
            x = inp[0].detach()
            if x.ndim == 2:
                x = x.view(cur_dims[0], cur_dims[1], -1)
            h_sel = x[cur_b_idx, cur_p_idx]
            # Keep BF16 for h39 (zero FP16 overflow, exact native precision!) and FP32 for z39 (only 256 dims = 1KB!)
            cap_buf["h39"] = h_sel.bfloat16().cpu()
            cap_buf["z39"] = F.linear(h_sel, blk39.mlp.gate.weight).detach().float().cpu()

        def _hk_norm(_m: Any, inp: tuple[torch.Tensor, ...]) -> None:
            x = inp[0].detach()
            if x.ndim == 2:
                x = x.view(cur_dims[0], cur_dims[1], -1)
            h_pre = x[cur_b_idx, cur_p_idx].float()
            cap_buf["rms"] = torch.sqrt(h_pre.square().mean(dim=-1) + 1e-6).cpu()

        h1 = blk39.mlp.register_forward_pre_hook(_hk_mlp39)
        h2 = self.model.model.norm.register_forward_pre_hook(_hk_norm)
        results: dict[str, dict[str, Any]] = {}
        try:
            for st in range(0, len(seqs), batch_size):
                chunk = seqs[st : st + batch_size]
                B = len(chunk)
                max_len = max(len(x[0]) for x in chunk)
                cur_dims[0], cur_dims[1] = B, max_len
                input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=self.device)
                attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=self.device)
                tap_pids: list[str] = []
                cur_b_idx, cur_p_idx = [], []
                # RIGHT-PADDING for pure causal prefill: ZERO pad tokens ever precede any real token (0% GDN/conv1d left-pad drift!)
                for bi, (ids, taps) in enumerate(chunk):
                    L = len(ids)
                    input_ids[bi, :L] = torch.tensor(ids, dtype=torch.long, device=self.device)
                    attn_mask[bi, :L] = 1
                    for pid, pos in taps:
                        tap_pids.append(pid)
                        cur_b_idx.append(bi)
                        cur_p_idx.append(pos)

                pos_ids = torch.arange(max_len, dtype=torch.long, device=self.device).unsqueeze(0).expand(B, -1)
                cap_buf.clear()
                out = self.model.model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    use_cache=False,
                    return_dict=True,
                )
                h_fin = out.last_hidden_state[cur_b_idx, cur_p_idx].detach()
                h_fin_cpu = h_fin.cpu()
                top2_i_cpu = top2_v_cpu = None
                if need_top2:
                    logits = self.model.lm_head(h_fin)
                    tv, ti = torch.topk(logits.float(), k=2, dim=-1)
                    top2_i_cpu = ti.to(torch.int32).cpu()
                    top2_v_cpu = tv.cpu()
                h39_c, z39_c, rms_c = cap_buf["h39"], cap_buf["z39"], cap_buf["rms"]
                for k_i, pid in enumerate(tap_pids):
                    rec: dict[str, Any] = {
                        "h39": h39_c[k_i],
                        "z39": z39_c[k_i],
                        "rms": float(rms_c[k_i].item()),
                        "h_fin": h_fin_cpu[k_i],
                    }
                    if top2_i_cpu is not None:
                        rec["top2_ids"] = top2_i_cpu[k_i].tolist()
                        rec["top2_vals"] = top2_v_cpu[k_i].tolist()
                    results[pid] = rec
                del out, input_ids, attn_mask, pos_ids, h_fin
            torch.cuda.synchronize()
        finally:
            h1.remove()
            h2.remove()
        torch.save(results, out_path)
        dt = round(time.perf_counter() - t0, 2)
        return {
            "out_path": str(out_path),
            "n_probes": len(results),
            "n_seqs": len(seqs),
            "sec": dt,
            "ms_per_probe": round(1000.0 * dt / max(1, len(results)), 1),
            "swap_sec": swap_sec,
        }

    @torch.no_grad()
    def handle_generate_batch(self, req: dict[str, Any]) -> dict[str, Any]:
        """Left-padded batched greedy generation for rollouts, bake-offs, and live VAL checks (10x faster!)."""
        edit_pts = [str(x).strip() for x in (req.get("edit_pts") or []) if str(x).strip()]
        swap_sec = self.set_edits(edit_pts)
        items = req.get("items") or []
        enable_thinking = bool(req.get("enable_thinking", False))
        max_new_tokens = int(req.get("max_new_tokens", 128))
        batch_size = int(req.get("batch_size", 12))
        t0 = time.perf_counter()

        prev_pad = self.tok.padding_side
        self.tok.padding_side = "left"
        eos_set = set(self.eos_ids)
        outs: dict[str, str] = {}
        total_toks = 0
        try:
            # Sort by prompt length to minimize pad waste
            prepared = []
            for it in items:
                pstr = format_chat_prompt(self.tok, str(it.get("system_prompt") or ""), str(it["user_prompt"]), enable_thinking=enable_thinking)
                fp = str(it.get("force_prefix") or "").replace("\\n", "\n")
                temp = float(it.get("temperature", 0.0))
                prepared.append((str(it["id"]), pstr + fp, fp, temp))
            prepared.sort(key=lambda x: len(x[1]))

            for st in range(0, len(prepared), batch_size):
                chunk = prepared[st : st + batch_size]
                enc = self.tok([x[1] for x in chunk], return_tensors="pt", padding=True).to(self.device)
                in_len = int(enc["input_ids"].shape[1])
                temps = [x[3] for x in chunk]
                gen_out = self.fast_decoder.generate(
                    enc["input_ids"],
                    enc.get("attention_mask"),
                    max_new_tokens=max_new_tokens,
                    temperatures=temps if any(t > 0.0 for t in temps) else None,
                )
                for bi, (pid, _fullp, fp, _t) in enumerate(chunk):
                    seq = gen_out[bi, in_len:].tolist()
                    cut = next((k for k, tid in enumerate(seq) if tid in eos_set), len(seq))
                    gen_ids = seq[: cut + (1 if cut < len(seq) else 0)]
                    total_toks += len(gen_ids)
                    outs[pid] = fp + self.tok.decode(gen_ids, skip_special_tokens=True)
                del gen_out, enc
            torch.cuda.synchronize()
        finally:
            self.tok.padding_side = prev_pad
        dt = round(time.perf_counter() - t0, 2)
        return {"swap_sec": swap_sec, "sec": dt, "n": len(outs), "total_toks": total_toks, "outputs": outs}

    @torch.no_grad()
    def handle_episode_batch(self, req: dict[str, Any]) -> dict[str, Any]:
        """Run B=6..7 cold Turn-0 Balatro episodes in lockstep batched greedy generation (6x-15x faster!)."""
        edit_pts = [str(x).strip() for x in (req.get("edit_pts") or []) if str(x).strip()]
        swap_sec = self.set_edits(edit_pts)
        seeds = [str(s) for s in (req.get("seeds") or [])]
        run_prefix = str(req.get("run_prefix") or f"batch_{int(time.time())}")
        enable_thinking = bool(req.get("enable_thinking", False))
        max_new_tokens = int(req.get("max_new_tokens", 192))
        max_turns = int(req.get("max_turns", 500))
        stop_on_ante8_win = bool(req.get("stop_on_ante8_win", False))
        if ABORT_PATH.exists():
            ABORT_PATH.unlink()
        EP_DIR.mkdir(parents=True, exist_ok=True)

        prev_pad_side = self.tok.padding_side
        self.tok.padding_side = "left"
        slots = []
        for s in seeds:
            rid = f"{run_prefix}_{s.lower()}"
            env = HumanBalatroEnv(
                back="b_red", stake=1, endless=True, max_turns=max_turns,
                invalid_action_mode="retry_then_forfeit", auto_advance_cashout=True,
                enable_macros=True, enable_thinking=enable_thinking,
            )
            obs = env.reset(
                seed=s, run_id=rid, model_id="Qwen/Qwen3.6-35B-A3B+0SGD",
                checkpoint_path=",".join(edit_pts) if edit_pts else "stock_bf16",
                decoding={"temperature": 0.0, "top_p": 1.0, "max_new_tokens": max_new_tokens,
                          "enable_thinking": enable_thinking, "unconstrained": True, "batched": True},
            )
            slots.append({"seed": s, "run_id": rid, "env": env, "obs": obs, "toks": 0, "turns": 0, "logs": []})

        t_all = time.perf_counter()
        total_gen_toks = 0
        eos_set = set(self.eos_ids)
        step_round = 0
        try:
            while True:
                active = [
                    sl for sl in slots
                    if (not sl["env"].done) and not (stop_on_ante8_win and sl["env"].won_ante8)
                ]
                if not active:
                    break
                if ABORT_PATH.exists():
                    ABORT_PATH.unlink(missing_ok=True)
                    break
                step_round += 1
                prompts = [
                    format_chat_prompt(self.tok, sl["env"].system_prompt, sl["obs"], enable_thinking=enable_thinking)
                    for sl in active
                ]
                enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.device)
                in_len = int(enc["input_ids"].shape[1])
                t_step = time.perf_counter()
                gen_out = self.fast_decoder.generate(enc["input_ids"], enc.get("attention_mask"), max_new_tokens=max_new_tokens)
                dt_step = time.perf_counter() - t_step
                for bi, sl in enumerate(active):
                    pv = sl["env"].player_view
                    g_info = pv.get("game") or {}
                    cur = pv.get("current_round") or {}
                    b_info = pv.get("blind") or {}
                    seq = gen_out[bi, in_len:].tolist()
                    cut = next((k for k, tid in enumerate(seq) if tid in eos_set), len(seq))
                    gen_ids = seq[: cut + (1 if cut < len(seq) else 0)]
                    raw_out = self.tok.decode(gen_ids, skip_special_tokens=True)
                    prompt_toks = int(enc["attention_mask"][bi].sum().item())
                    out = sl["env"].step(raw_out, prompt_tokens=prompt_toks, completion_tokens=len(gen_ids))
                    pr = out.parse_result
                    sd_s = ""
                    if out.hand_score is not None:
                        sd = out.record.get("score_delta") or {}
                        sd_s = f" | HAND={sd.get('hand_type')} {sd.get('chips')}x{sd.get('mult')}={sd.get('total_str')}"
                    err_s = f" | ERR={pr.error_type}: {pr.error_msg}" if not out.legal_ok else ""
                    b_str = f"{b_info.get('name', '?')}({b_info.get('chips', '?')})" if b_info else "-"
                    sl["logs"].append("\n".join([
                        "-" * 90,
                        f"TURN {sl['turns']:03d} | A{g_info.get('ante',1)} R{g_info.get('round',0)} | {pv.get('phase','')} | ${g_info.get('dollars',0)} | {g_info.get('chips',0)}/{b_str} | H={cur.get('hands_left','-')} D={cur.get('discards_left','-')} | {dt_step:.2f}s ({len(gen_ids)}t)",
                        f"Jokers={[j.get('key') for j in (pv.get('jokers') or [])]} | Cons={[c.get('key') for c in (pv.get('consumables') or [])]}",
                        "[OBS]", sl["obs"].rstrip(),
                        "[RAW OUTPUT]", raw_out.rstrip(),
                        f"[RESULT] legal={out.legal_ok} tool={pr.tool_name} args={pr.arguments}{sd_s}{err_s}",
                    ]))
                    sl["obs"] = out.observation
                    sl["toks"] += len(gen_ids)
                    sl["turns"] += 1
                    total_gen_toks += len(gen_ids)
                del gen_out, enc
                if step_round % 10 == 0:
                    st_str = " ".join(f"{sl['seed']}:A{(sl['env'].player_view.get('game') or {}).get('ante',1)}({'D' if sl['env'].done else sl['turns']})" for sl in slots)
                    print(f"  [BATCH {run_prefix} r={step_round}] active={len(active)}/{len(slots)} tok={total_gen_toks} ({total_gen_toks/max(time.perf_counter()-t_all,1e-3):.1f} tok/s) | {st_str}", flush=True)
        finally:
            self.tok.padding_side = prev_pad_side

        torch.cuda.synchronize()
        wall_sec = round(time.perf_counter() - t_all, 2)
        episodes = []
        for sl in slots:
            jp = EP_DIR / f"{sl['run_id']}.jsonl"
            tp = EP_DIR / f"{sl['run_id']}.txt"
            sm = sl["env"].finalize_episode(transcript_path=jp)
            hdr = [
                "=" * 90,
                f"EPISODE LOG (BATCHED) :: {sl['run_id']} | seed={sm.seed} | wall={wall_sec}s",
                f"Outcome : term={sm.termination_reason} | final_ante={sm.final_ante} | blinds={sm.blinds_beaten} | won_ante8={sm.won_ante8}",
                f"BestHand: {sm.best_hand_str} | Legality: {sm.legal_turns}/{sm.total_model_turns} errs={sm.error_breakdown}",
                "=" * 90, "",
            ]
            tp.write_text("\n".join(hdr + sl["logs"]) + "\n", encoding="utf-8")
            episodes.append({
                "run_id": sl["run_id"], "seed": sm.seed, "jsonl_path": str(jp), "txt_path": str(tp),
                "final_ante": sm.final_ante, "blinds_beaten": sm.blinds_beaten, "won_ante8": sm.won_ante8,
                "best_hand_str": sm.best_hand_str, "legal_turns": sm.legal_turns,
                "total_turns": sm.total_model_turns, "error_breakdown": sm.error_breakdown,
                "termination_reason": sm.termination_reason,
            })
        torch.cuda.empty_cache()
        print(f"EPISODE_BATCH [{run_prefix}] {len(seeds)} seeds finished in {wall_sec}s ({total_gen_toks} tok, {total_gen_toks/max(wall_sec,1e-3):.1f} agg tok/s)", flush=True)
        return {
            "swap_sec": swap_sec, "wall_sec": wall_sec, "total_gen_toks": total_gen_toks,
            "agg_tok_s": round(total_gen_toks / max(wall_sec, 1e-3), 1),
            "episodes": episodes,
        }

    @torch.no_grad()
    def handle_microscope(self, req: dict[str, Any]) -> dict[str, Any]:
        """Single-sample (n=1) 40-layer MoE white-box microscope + compact activation snapshot."""
        edit_pts = [str(x).strip() for x in (req.get("edit_pts") or []) if str(x).strip()]
        swap_sec = self.set_edits(edit_pts)
        enable_thinking = bool(req.get("enable_thinking", False))
        skip_gen = bool(req.get("skip_gen", False))
        max_new_tokens = int(req.get("max_new_tokens", 128))

        # Reconstruct scenario from replay_jsonl + replay_turn OR direct system_prompt/user_prompt
        game_obj = None
        ep_key = 1
        pv = None
        legal_actions = None
        sc_name = str(req.get("name") or "custom")
        if req.get("replay_jsonl"):
            rp = Path(str(req["replay_jsonl"]))
            rturn = int(req["replay_turn"])
            recs = [json.loads(line) for line in rp.read_text(encoding="utf-8").splitlines() if line.strip()]
            hdr = next(r for r in recs if r.get("type") == "episode_header")
            turns = [r for r in recs if r.get("type") == "turn"]
            env_replay_thk = bool((hdr.get("decoding") or {}).get("enable_thinking", False))
            env = HumanBalatroEnv(
                back=str(hdr.get("deck", "b_red")),
                stake=int(hdr.get("stake", 1)),
                endless=True,
                invalid_action_mode="retry_then_forfeit",
                auto_advance_cashout=True,
                enable_macros=True,
                enable_thinking=env_replay_thk,
            )
            env.reset(seed=str(hdr["seed"]), run_id=f"mic_{rp.stem}_t{rturn}")
            for idx, tr in enumerate(turns):
                if idx >= rturn:
                    break
                env.step(str(tr["raw_model_output"]))
            system_prompt = env.system_prompt
            user_prompt = str(req.get("override_user_prompt") or env.observation)
            game_obj = env._game
            ep_key = env._episode_key
            pv = env.player_view
            legal_actions = env.legal_actions
            sc_name = f"{rp.stem}_t{rturn:03d}"
        else:
            system_prompt = str(req.get("system_prompt") or "")
            user_prompt = str(req["user_prompt"])

        prompt_str = format_chat_prompt(self.tok, system_prompt, user_prompt, enable_thinking=enable_thinking)
        want_skip_probe = bool(req.get("skip_probe", False))
        want_l39_fast = bool(req.get("l39_fast", False) and skip_gen)
        enc = None if (want_skip_probe or want_l39_fast) else self.tok(prompt_str, return_tensors="pt").to(self.device)
        prompt_len = int(enc["input_ids"].shape[1]) if enc is not None else 0

        # PHASE 1: Unconstrained Greedy Generation + Per-Token Trace
        gen_sec = 0.0
        gen_ids: list[int] = []
        raw_output = ""
        tok_trace_lines: list[str] = []
        high_ent: list[tuple[int, str, float, str]] = []
        force_prefix = req.get("force_prefix")
        force_append_toks = req.get("force_append_toks")

        if not skip_gen:
            fp_str = force_prefix.replace("\\n", "\n") if force_prefix else ""
            gen_enc = self.tok(prompt_str + fp_str, return_tensors="pt").to(self.device)
            fa_str = ""
            if force_append_toks:
                f_pieces = [x for x in force_append_toks.split("|") if x != ""]
                f_ids = [_resolve_single_token_id(self.tok, pc) for pc in f_pieces]
                gen_enc["input_ids"] = torch.cat([gen_enc["input_ids"], torch.tensor([f_ids], dtype=torch.long, device=self.device)], dim=1)
                gen_enc["attention_mask"] = torch.ones_like(gen_enc["input_ids"])
                fa_str = "".join(f_pieces)
            gen_in_len = int(gen_enc["input_ids"].shape[1])
            t0 = time.perf_counter()
            if want_skip_probe:
                gen_seq = self.fast_decoder.generate(gen_enc["input_ids"], gen_enc.get("attention_mask"), max_new_tokens=max_new_tokens)
                torch.cuda.synchronize()
                gen_sec = round(time.perf_counter() - t0, 2)
                gen_ids = gen_seq[0, gen_in_len:].tolist()
                raw_output = fp_str + fa_str + self.tok.decode(gen_ids, skip_special_tokens=True)
                del gen_seq
            else:
                gen_out = self.model.generate(
                    **gen_enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    eos_token_id=self.eos_ids,
                    pad_token_id=self.tok.pad_token_id,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
                torch.cuda.synchronize()
                gen_sec = round(time.perf_counter() - t0, 2)
                gen_ids = gen_out.sequences[0, gen_in_len:].tolist()
                raw_output = fp_str + fa_str + self.tok.decode(gen_ids, skip_special_tokens=True)

                for step_i, (tid, svec) in enumerate(zip(gen_ids, gen_out.scores)):
                    lg = svec[0].float()
                    prb = F.softmax(lg, dim=-1)
                    lp = F.log_softmax(lg, dim=-1)
                    ent = float(-(prb * lp).sum().item())
                    tv, ti = torch.topk(lg, k=6)
                    tp = prb[ti]
                    cp = float(prb[tid].item())
                    cl = float(lg[tid].item())
                    comps = [f"{_decode_tok(self.tok, rid)}({rp:.3f},dL={rv-cl:+.2f})" for rv, rp, rid in zip(tv.tolist(), tp.tolist(), ti.tolist()) if int(rid) != int(tid)]
                    ts = _decode_tok(self.tok, tid)
                    tok_trace_lines.append(f"  t={step_i:03d} id={tid:6d} {ts:16s} p={cp:.3f} H={ent:.2f} | " + " ".join(comps[:4]))
                    if ent >= 0.35:
                        high_ent.append((step_i, ts, ent, comps[0] if comps else ""))
                del gen_out

        parse_summary = "SKIPPED"
        step_outcome = ""
        if (not skip_gen) and game_obj is not None and pv is not None and legal_actions is not None:
            pr = parse_tool_call(raw_output, pv, legal_actions, enable_macros=True, expect_thinking=enable_thinking)
            parse_summary = f"format_ok={pr.format_ok} legal_ok={pr.legal_ok} tool={pr.tool_name} args={pr.arguments} err={pr.error_type} ({pr.error_msg})"
            if pr.legal_ok and pr.vanilla_actions and not req.get("override_user_prompt"):
                try:
                    for va in pr.vanilla_actions:
                        game_obj.step(va)
                    pv2 = game_obj.player_view(ep_key)
                    ls2 = pv2.get("last_score")
                    step_outcome = f"STEPPED_OK -> phase={pv2.get('phase')} $={(pv2.get('game') or {}).get('dollars')} last_score={ls2}"
                except Exception as exc:
                    step_outcome = f"STEP_ERR: {exc}"

        if req.get("skip_probe"):
            return {
                "run_id": str(req.get("run_id") or f"gen_{int(time.time()*1000)}"),
                "raw_output": raw_output,
                "gen_sec": gen_sec,
                "swap_sec": swap_sec,
                "parse_summary": parse_summary,
                "step_outcome": step_outcome,
            }

        # PHASE 2: Build exact probe_ids
        probe_prefix = req.get("probe_prefix")
        probe_step = req.get("probe_step")
        probe_append_toks = req.get("probe_append_toks")
        if probe_step is not None and gen_ids:
            k_step = max(0, min(int(probe_step), len(gen_ids)))
            prefix_ids = gen_ids[:k_step]
            probe_prefix_str = self.tok.decode(prefix_ids, skip_special_tokens=False)
            probe_mode = f"gen_step:{k_step}"
            probe_ids = torch.cat([enc["input_ids"], torch.tensor([prefix_ids], dtype=torch.long, device=self.device)], dim=1) if prefix_ids else enc["input_ids"]
        else:
            probe_prefix_str = probe_prefix.replace("\\n", "\n") if probe_prefix is not None else ""
            probe_mode = "explicit" if probe_prefix is not None else "tok0"
            matched = None
            if gen_ids and (not force_prefix) and probe_prefix_str:
                for k in range(1, len(gen_ids) + 1):
                    if self.tok.decode(gen_ids[:k], skip_special_tokens=True) == probe_prefix_str:
                        matched = gen_ids[:k]
                        probe_mode += f":exact_gen[:{k}]"
                        break
            if matched is not None:
                probe_ids = torch.cat([enc["input_ids"], torch.tensor([matched], dtype=torch.long, device=self.device)], dim=1)
            else:
                probe_ids = self.tok(prompt_str + probe_prefix_str, return_tensors="pt").to(self.device)["input_ids"]

        if probe_append_toks:
            a_pieces = [x for x in probe_append_toks.split("|") if x != ""]
            a_ids = [_resolve_single_token_id(self.tok, pc) for pc in a_pieces]
            probe_ids = torch.cat([probe_ids, torch.tensor([a_ids], dtype=torch.long, device=self.device)], dim=1)
            probe_prefix_str += "".join(a_pieces)
            probe_mode += f"+append({a_pieces})"

        if req.get("l39_fast") and skip_gen:
            blk39 = self.model.model.layers[39]
            box_f: dict[str, torch.Tensor] = {}
            def _hk_m39(_m: Any, inp: tuple[torch.Tensor, ...]) -> None:
                hd = inp[0].detach().reshape(-1, inp[0].shape[-1])[-1]
                box_f["h39"] = hd.float().cpu()
                box_f["z39"] = F.linear(hd.unsqueeze(0), blk39.mlp.gate.weight)[0].detach().float().cpu()
            def _hk_nm(_m: Any, inp: tuple[torch.Tensor, ...]) -> None:
                box_f["h_pre"] = inp[0][0, -1].detach().float().cpu()
            h1 = blk39.mlp.register_forward_pre_hook(_hk_m39)
            h2 = self.model.model.norm.register_forward_pre_hook(_hk_nm)
            t_f0 = time.perf_counter()
            try:
                out_f = self.model.model(input_ids=probe_ids, use_cache=False, return_dict=True)
                logits_dec = self.model.lm_head(out_f.last_hidden_state[0, -1].detach()).float().cpu()
                torch.cuda.synchronize()
            finally:
                h1.remove()
                h2.remove()
            fwd_sec = round(time.perf_counter() - t_f0, 3)
            top2_i = torch.topk(logits_dec, k=2).indices.tolist()
            tgt_s = req.get("target_tok")
            tid = _resolve_single_token_id(self.tok, str(tgt_s)) if tgt_s is not None else int(top2_i[0])
            foil_s = req.get("foil_tok")
            fid = _resolve_single_token_id(self.tok, str(foil_s)) if foil_s is not None else (int(top2_i[0]) if int(top2_i[0]) != tid else int(top2_i[1]))
            final_margin = float(logits_dec[tid].item() - logits_dec[fid].item())
            rms_final = float(torch.sqrt(box_f["h_pre"].square().mean() + 1e-6).item())
            SNAP_DIR.mkdir(parents=True, exist_ok=True)
            run_id = str(req.get("run_id") or f"l39_{int(time.time()*1000)}")
            snap_path = SNAP_DIR / f"{run_id}_l39.pt"
            torch.save({
                "rms_final": rms_final,
                "h_mlp_in_dec": {39: box_f["h39"]},
                "router_logits_dec": {39: box_f["z39"]},
            }, snap_path)
            return {"run_id": run_id, "snap_path": str(snap_path), "margin": round(final_margin, 4), "fwd_sec": fwd_sec, "raw_output": ""}

        seq_len = int(probe_ids.shape[1])
        dec_pos = seq_len - 1
        n_layers = len(self.model.model.layers)

        # Subsample non-decision positions (exclude pos 0 sink and dec_pos; up to 96)
        nd_idx = list(range(1, max(1, dec_pos)))
        if len(nd_idx) > 96:
            stride = len(nd_idx) / 96.0
            nd_idx = [nd_idx[int(k * stride)] for k in range(96)]
        nd_t = torch.tensor(nd_idx, dtype=torch.long, device=self.device)

        resid_after: list[torch.Tensor] = [torch.empty(0)] * n_layers
        mixer_delta: list[torch.Tensor] = [torch.empty(0)] * n_layers
        shared_delta: list[torch.Tensor] = [torch.empty(0)] * n_layers
        routed_delta: list[torch.Tensor] = [torch.empty(0)] * n_layers
        attn_o_in_dec: dict[int, torch.Tensor] = {}
        attn_o_in_nd: dict[int, torch.Tensor] = {}
        gdn_out_in_dec: dict[int, torch.Tensor] = {}
        gdn_out_in_nd: dict[int, torch.Tensor] = {}
        shared_act_dec: dict[int, torch.Tensor] = {}     # ALREADY scaled by g_shared!
        shared_act_nd: dict[int, torch.Tensor] = {}      # ALREADY scaled by g_shared!
        h_mlp_in_dec: dict[int, torch.Tensor] = {}       # [2048] normalized pre-router residual (L20..39)
        router_logits_dec: dict[int, torch.Tensor] = {}  # [256] raw router logits (L20..39)
        routed_act_dec: dict[int, dict[int, tuple[float, torch.Tensor]]] = {}
        routed_act_nd: dict[int, dict[int, torch.Tensor]] = {}
        full_attn_w: dict[int, torch.Tensor] = {}
        embed_dec_box: list[torch.Tensor] = []
        h_pre_box: list[torch.Tensor] = []
        sg_cache: dict[int, torch.Tensor] = {}

        hooks = []
        hooks.append(self.model.model.embed_tokens.register_forward_hook(lambda _m, _i, out: embed_dec_box.append(out[0, dec_pos].detach().float().cpu())))
        hooks.append(self.model.model.norm.register_forward_pre_hook(lambda _m, inp: h_pre_box.append(inp[0][0, dec_pos].detach().float().cpu())))

        for l_idx in range(n_layers):
            blk = self.model.model.layers[l_idx]

            def _mk_lay(li: int):
                def _hk(_m: Any, _i: Any, out: Any) -> None:
                    h = out[0] if isinstance(out, tuple) else out
                    resid_after[li] = h[0, dec_pos].detach().float().cpu()
                return _hk
            hooks.append(blk.register_forward_hook(_mk_lay(l_idx)))

            def _mk_mlp_pre(li: int):
                def _hk(_m: Any, inp: tuple[torch.Tensor, ...]) -> None:
                    h = inp[0].detach().reshape(-1, inp[0].shape[-1])
                    sg_cache[li] = F.sigmoid(self.model.model.layers[li].mlp.shared_expert_gate(h)).detach().float()
                    if li >= 5:
                        hd = h[dec_pos]
                        h_mlp_in_dec[li] = hd.float().cpu()
                        router_logits_dec[li] = F.linear(hd.unsqueeze(0), self.model.model.layers[li].mlp.gate.weight)[0].detach().float().cpu()
                return _hk
            hooks.append(blk.mlp.register_forward_pre_hook(_mk_mlp_pre(l_idx)))

            def _mk_sh_out(li: int):
                def _hk(_m: Any, _i: Any, out: torch.Tensor) -> None:
                    g = sg_cache[li][dec_pos]
                    shared_delta[li] = (out[dec_pos].detach().float() * g).cpu()
                return _hk
            hooks.append(blk.mlp.shared_expert.register_forward_hook(_mk_sh_out(l_idx)))

            def _mk_exp_out(li: int):
                def _hk(_m: Any, _i: Any, out: torch.Tensor) -> None:
                    routed_delta[li] = out[dec_pos].detach().float().cpu()
                return _hk
            hooks.append(blk.mlp.experts.register_forward_hook(_mk_exp_out(l_idx)))

            if l_idx >= 20:
                def _mk_sh_in(li: int):
                    def _hk(_m: Any, inp: tuple[torch.Tensor, ...]) -> None:
                        a = inp[0].detach().float()
                        g = sg_cache[li]
                        shared_act_dec[li] = (a[dec_pos] * g[dec_pos]).cpu()
                        if li >= 31 and len(nd_idx) > 0:
                            shared_act_nd[li] = (a[nd_t] * g[nd_t]).cpu()
                    return _hk
                hooks.append(blk.mlp.shared_expert.down_proj.register_forward_pre_hook(_mk_sh_in(l_idx)))

            if l_idx >= 35:
                def _mk_exp_pre(li: int):
                    def _hk(mod: Any, inp: tuple[torch.Tensor, ...]) -> None:
                        hs, tk_idx, tk_w = inp
                        # Decision position active experts
                        e_ids = tk_idx[dec_pos].tolist()
                        e_ws = tk_w[dec_pos].float().tolist()
                        h_dec = hs[dec_pos : dec_pos + 1]
                        dmap: dict[int, tuple[float, torch.Tensor]] = {}
                        for ei, gw in zip(e_ids, e_ws):
                            gate, up = F.linear(h_dec, mod.gate_up_proj[ei]).chunk(2, dim=-1)
                            act = (mod.act_fn(gate) * up)[0].detach().float()
                            dmap[int(ei)] = (float(gw), (act * float(gw)).cpu())
                        routed_act_dec[li] = dmap
                        # Non-decision activations ONLY for the 8 decision-active experts!
                        if len(nd_idx) > 0:
                            h_nd = hs[nd_t]
                            idx_nd = tk_idx[nd_t]
                            w_nd = tk_w[nd_t].float()
                            ndmap: dict[int, torch.Tensor] = {}
                            for ei in dmap.keys():
                                match = (idx_nd == ei)
                                if match.any():
                                    pos_rows, pos_k = torch.where(match)
                                    gate, up = F.linear(h_nd[pos_rows], mod.gate_up_proj[ei]).chunk(2, dim=-1)
                                    act = (mod.act_fn(gate) * up).detach().float() * w_nd[pos_rows, pos_k, None]
                                    ndmap[int(ei)] = act.cpu()
                            routed_act_nd[li] = ndmap
                    return _hk
                hooks.append(blk.mlp.experts.register_forward_pre_hook(_mk_exp_pre(l_idx)))

            if l_idx in FULL_ATTN_LAYERS:
                def _mk_attn(li: int):
                    def _hk(_m: Any, _i: Any, out: Any) -> None:
                        h_out, aw = out
                        mixer_delta[li] = h_out[0, dec_pos].detach().float().cpu()
                        if aw is not None and li in (27, 31, 35, 39):
                            full_attn_w[li] = aw[0, :, dec_pos, :].detach().float().cpu()
                    return _hk
                def _mk_oin(li: int):
                    def _hk(_m: Any, inp: tuple[torch.Tensor, ...]) -> None:
                        t = inp[0].detach()
                        x = t[0] if t.ndim == 3 else t
                        attn_o_in_dec[li] = x[dec_pos].float().cpu()
                        if li >= 31 and len(nd_idx) > 0:
                            attn_o_in_nd[li] = x[nd_t].float().cpu()
                    return _hk
                hooks.append(blk.self_attn.register_forward_hook(_mk_attn(l_idx)))
                hooks.append(blk.self_attn.o_proj.register_forward_pre_hook(_mk_oin(l_idx)))
            else:
                def _mk_gdn(li: int):
                    def _hk(_m: Any, _i: Any, out: Any) -> None:
                        h_out = out[0] if isinstance(out, tuple) else out
                        h_out = h_out[0] if h_out.ndim == 3 else h_out
                        mixer_delta[li] = h_out[dec_pos].detach().float().cpu()
                    return _hk
                def _mk_gin(li: int):
                    def _hk(_m: Any, inp: tuple[torch.Tensor, ...]) -> None:
                        t = inp[0].detach()
                        x = t[0] if t.ndim == 3 else t
                        gdn_out_in_dec[li] = x[dec_pos].float().cpu()
                        if li >= 32 and len(nd_idx) > 0:
                            gdn_out_in_nd[li] = x[nd_t].float().cpu()
                    return _hk
                hooks.append(blk.linear_attn.register_forward_hook(_mk_gdn(l_idx)))
                hooks.append(blk.linear_attn.out_proj.register_forward_pre_hook(_mk_gin(l_idx)))

        prev_impl = getattr(self.model.config, "_attn_implementation", "sdpa")
        t_fwd0 = time.perf_counter()
        try:
            self.model.config._attn_implementation = "eager"
            try:
                out_probe = self.model.model(input_ids=probe_ids, use_cache=False, output_attentions=True, return_dict=True)
            except TypeError:
                out_probe = self.model.model(input_ids=probe_ids, use_cache=False, return_dict=True)
            h_fin = out_probe.last_hidden_state[0, dec_pos].detach()
            logits_dec = self.model.lm_head(h_fin).float().cpu()
            torch.cuda.synchronize()
        finally:
            self.model.config._attn_implementation = prev_impl
            for hk in hooks:
                hk.remove()
        fwd_sec = round(time.perf_counter() - t_fwd0, 2)

        probs_dec = F.softmax(logits_dec, dim=-1)
        top12_v, top12_i = torch.topk(logits_dec, k=12)
        top1_id = int(top12_i[0].item())

        target_str = req.get("target_tok")
        if target_str is not None:
            target_id = _resolve_single_token_id(self.tok, str(target_str))
        else:
            target_id = top1_id
        foil_str = req.get("foil_tok")
        if foil_str is not None:
            foil_id = _resolve_single_token_id(self.tok, str(foil_str))
        else:
            foil_id = top1_id if top1_id != target_id else int(top12_i[1].item())

        tgt_logit = float(logits_dec[target_id].item())
        foil_logit = float(logits_dec[foil_id].item())
        final_margin = tgt_logit - foil_logit

        h_pre = h_pre_box[0]
        gamma_p1 = (1.0 + self.model.model.norm.weight.detach().float().cpu())
        rms_final = float(torch.sqrt(h_pre.square().mean() + 1e-6).item())
        w_t = self.model.lm_head.weight[target_id].detach().float().cpu()
        w_f = self.model.lm_head.weight[foil_id].detach().float().cpu()
        u_diff = gamma_p1 * (w_t - w_f)
        u_exact = u_diff / rms_final

        # 40-layer Logit Lens
        resid_stack = torch.stack(resid_after, dim=0)
        r_rms = torch.sqrt(resid_stack.square().mean(dim=-1, keepdim=True) + 1e-6)
        r_norm = (resid_stack / r_rms) * gamma_p1.unsqueeze(0)
        lens_lg = self.model.lm_head(r_norm.to(device=self.device, dtype=self.model.lm_head.weight.dtype)).float().cpu()
        lens_lines = []
        for li in range(n_layers):
            lv = lens_lg[li]
            lt, lf = float(lv[target_id]), float(lv[foil_id])
            t3v, t3i = torch.topk(lv, k=3)
            t3s = " ".join(f"{_decode_tok(self.tok, idx)}({val:.1f})" for val, idx in zip(t3v.tolist(), t3i.tolist()))
            bt = "ATTN" if li in FULL_ATTN_LAYERS else "GDN "
            lens_lines.append(f"  L{li:02d} ({bt}) | margin={lt-lf:+7.2f} (t={lt:+6.2f}, f={lf:+6.2f}) | top3: {t3s}")

        # 40-layer Component DLA
        emb_dla = float((embed_dec_box[0] @ u_exact).item())
        dla_lines = []
        s_mix = s_sh = s_rt = 0.0
        for li in range(n_layers):
            dm = float((mixer_delta[li] @ u_exact).item())
            ds = float((shared_delta[li] @ u_exact).item())
            dr = float((routed_delta[li] @ u_exact).item())
            s_mix += dm; s_sh += ds; s_rt += dr
            tot = dm + ds + dr
            bt = "ATTN" if li in FULL_ATTN_LAYERS else "GDN "
            dla_lines.append(f"  L{li:02d} ({bt}) | mix={dm:+7.3f} | sh={ds:+7.3f} | rt={dr:+7.3f} | tot={tot:+7.3f}")
        dla_tot = emb_dla + s_mix + s_sh + s_rt

        # Per-Head FullAttn DLA & GDN DLA
        attn_hdlas = []
        for li in sorted(attn_o_in_dec.keys()):
            Wo = self.model.model.layers[li].self_attn.o_proj.weight.detach().float().cpu()
            xo = attn_o_in_dec[li]
            n_h = 16
            hd = Wo.shape[1] // n_h
            prod = xo * (Wo.T @ u_exact)
            for hi in range(n_h):
                attn_hdlas.append((float(prod[hi*hd:(hi+1)*hd].sum().item()), li, hi))
        attn_hdlas.sort(key=lambda x: x[0])

        gdn_hdlas = []
        for li in sorted(gdn_out_in_dec.keys()):
            Wg = self.model.model.layers[li].linear_attn.out_proj.weight.detach().float().cpu()
            xg = gdn_out_in_dec[li]
            n_h = 32
            hd = Wg.shape[1] // n_h
            prod = xg * (Wg.T @ u_exact)
            for hi in range(n_h):
                gdn_hdlas.append((float(prod[hi*hd:(hi+1)*hd].sum().item()), li, hi))
        gdn_hdlas.sort(key=lambda x: x[0])

        # Active Routed Experts DLA on L35..L39
        routed_dlas = []
        for li, dmap in sorted(routed_act_dec.items()):
            dp_w = self.model.model.layers[li].mlp.experts.down_proj
            for ei, (gw, wact) in dmap.items():
                We = dp_w[ei].detach().float().cpu()
                val = float(((We @ wact) @ u_exact).item())
                routed_dlas.append((val, li, ei, gw))
        routed_dlas.sort(key=lambda x: x[0])

        # Prompt-section attention map on L27/31/35/39
        spans = _segment_prompt_tokens(self.tok, probe_ids[0].tolist(), prompt_len)
        late_ah = [h for h in attn_hdlas if h[1] in (27, 31, 35, 39)]
        late_ah.sort(key=lambda x: abs(x[0]), reverse=True)
        amap_lines = []
        for dv, li, hi in late_ah[:10]:
            if li not in full_attn_w: continue
            aw = full_attn_w[li][hi]
            secs = sorted([(float(aw[st:en].sum().item()), lb) for lb, st, en in spans if float(aw[st:en].sum().item()) >= 0.02], reverse=True)
            amap_lines.append(f"  L{li:02d}H{hi:02d} (DLA={dv:+6.3f}) -> " + " ".join(f"{lb}:{m:.2f}" for m, lb in secs[:6]))

        # Save log + compact snapshot
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        SNAP_DIR.mkdir(parents=True, exist_ok=True)
        run_id = str(req.get("run_id") or f"mic_{sc_name}_{int(time.time())}")
        log_path = LOG_DIR / f"{run_id}.txt"
        snap_path = SNAP_DIR / f"{run_id}.pt"

        lines = [
            "=" * 90,
            f"35B-A3B MoE MICROSCOPE :: {run_id} ({sc_name})",
            f"Edits: {json.dumps(self.active_applied_edits)}",
            f"Timing: swap={swap_sec}s gen={gen_sec}s ({len(gen_ids)}t) fwd={fwd_sec}s prompt={prompt_len}t",
            "",
            "--- RAW OUTPUT ---",
            raw_output,
            f"Parse: {parse_summary}",
            f"Step : {step_outcome}" if step_outcome else "",
            f"--- HIGH-ENTROPY STEPS (count={len(high_ent)}) ---",
            *[f"  t={st:03d} {ts:14s} H={hv:.2f} ru={c0}" for st, ts, hv, c0 in high_ent[:20]],
            "--- TOKEN TRACE ---",
            *tok_trace_lines[:120],
            "",
            "=" * 90,
            f"DECISION SITE ({probe_mode}, seq={seq_len}, dec={dec_pos})",
            f"Target: {_decode_tok(self.tok, target_id)} (id={target_id}) logit={tgt_logit:+.3f} p={float(probs_dec[target_id]):.5f}",
            f"Foil  : {_decode_tok(self.tok, foil_id)} (id={foil_id}) logit={foil_logit:+.3f} p={float(probs_dec[foil_id]):.5f}",
            f"MARGIN: {final_margin:+.3f} (rms={rms_final:.3f}, ||u||={float(u_exact.norm()):.3f})",
            "--- TOP-12 LOGITS ---",
            *[f"  #{r:02d} {_decode_tok(self.tok, lid):18s} id={lid:6d} logit={lv:+7.3f} p={float(probs_dec[lid]):.5f}" for r, (lv, lid) in enumerate(zip(top12_v.tolist(), top12_i.tolist()), 1)],
            "--- 40-LAYER LOGIT LENS ---",
            *lens_lines,
            f"--- 40-LAYER COMPONENT DLA (emb={emb_dla:+.3f} mix={s_mix:+.3f} sh={s_sh:+.3f} rt={s_rt:+.3f} sum={dla_tot:+.3f} vs exact={final_margin:+.3f}) ---",
            *dla_lines,
            "--- FULL-ATTN HEAD DLA ---",
            "  Suppress: " + " ".join(f"L{l:02d}H{h}({v:+.2f})" for v, l, h in attn_hdlas[:8]),
            "  Promote : " + " ".join(f"L{l:02d}H{h}({v:+.2f})" for v, l, h in reversed(attn_hdlas[-8:])),
            "--- GDN HEAD DLA ---",
            "  Suppress: " + " ".join(f"L{l:02d}H{h}({v:+.2f})" for v, l, h in gdn_hdlas[:8]),
            "  Promote : " + " ".join(f"L{l:02d}H{h}({v:+.2f})" for v, l, h in reversed(gdn_hdlas[-8:])),
            "--- ACTIVE ROUTED EXPERTS DLA (L35..L39) ---",
            "  Suppress: " + " ".join(f"L{l}E{e}(g={g:.2f},{v:+.2f})" for v, l, e, g in routed_dlas[:8]),
            "  Promote : " + " ".join(f"L{l}E{e}(g={g:.2f},{v:+.2f})" for v, l, e, g in reversed(routed_dlas[-8:])),
            "--- ATTENTION MAP (L27/31/35/39) ---",
            *amap_lines,
            "=" * 90,
        ]
        log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        if not req.get("no_snapshot", False):
            snap = {
                "run_id": run_id,
                "scenario": sc_name,
                "raw_output": raw_output,
                "gen_ids": gen_ids,
                "probe_prefix": probe_prefix_str,
                "probe_mode": probe_mode,
                "target_id": target_id,
                "target_str": _decode_tok(self.tok, target_id),
                "foil_id": foil_id,
                "foil_str": _decode_tok(self.tok, foil_id),
                "final_margin": final_margin,
                "rms_final": rms_final,
                "h_pre_norm": h_pre.half(),
                "u_exact": u_exact.float(),
                "u_diff": u_diff.float(),
                "attn_o_in_dec": {li: t.half() for li, t in attn_o_in_dec.items() if li >= 27},
                "attn_o_in_nd": {li: t.half() for li, t in attn_o_in_nd.items()},
                "gdn_out_in_dec": {li: t.half() for li, t in gdn_out_in_dec.items() if li >= 32},
                "gdn_out_in_nd": {li: t.half() for li, t in gdn_out_in_nd.items()},
                "shared_act_dec": {li: t.half() for li, t in shared_act_dec.items()},
                "shared_act_nd": {li: t.half() for li, t in shared_act_nd.items()},
                "h_mlp_in_dec": {li: t.half() for li, t in h_mlp_in_dec.items()},
                "router_logits_dec": {li: t.half() for li, t in router_logits_dec.items()},
                "resid_after_20_39": {li: resid_after[li].half() for li in range(20, 40) if resid_after[li].numel() > 0},
                "routed_act_dec": {li: {ei: (gw, t.half()) for ei, (gw, t) in dm.items()} for li, dm in routed_act_dec.items()},
                "routed_act_nd": {li: {ei: t.half() for ei, t in nm.items()} for li, nm in routed_act_nd.items()},
            }
            torch.save(snap, snap_path)

        return {
            "run_id": run_id,
            "log_path": str(log_path),
            "snap_path": str(snap_path) if not req.get("no_snapshot", False) else None,
            "margin": round(final_margin, 4),
            "dla_check": [round(dla_tot, 3), round(final_margin, 3)],
            "parse_summary": parse_summary,
            "step_outcome": step_outcome,
            "gen_sec": gen_sec,
            "fwd_sec": fwd_sec,
            "raw_output": raw_output[:4000],
        }

    @torch.no_grad()
    def handle_check_expert_routing(self, req: dict[str, Any]) -> dict[str, Any]:
        """Read-only router check for specific `(layer, expert)` pairs (e.g. Goodfire poker & doubt experts)."""
        t0 = time.perf_counter()
        edit_pts = list(req.get("edit_pts") or [])
        self.set_edits(edit_pts)
        items = list(req.get("items") or [])
        targets = [(int(le[0]), int(le[1])) for le in (req.get("targets") or [])]
        enable_thinking = bool(req.get("enable_thinking", True))
        target_layers = sorted({li for li, _ in targets})
        stats: dict[str, dict[str, float]] = {f"L{li}_E{ei}": {"hits": 0.0, "n": 0.0, "w_sum": 0.0, "rank_sum": 0.0} for li, ei in targets}
        buf: dict[int, torch.Tensor] = {}
        hooks = []
        for li in target_layers:
            blk = self.model.model.layers[li]
            def _mk_hook(layer_i: int):
                def _hk(_mod, inp):
                    buf[layer_i] = inp[0].detach()
                return _hk
            hooks.append(blk.mlp.register_forward_pre_hook(_mk_hook(li)))
        try:
            for it in items:
                pstr = format_chat_prompt(self.tok, str(it.get("system_prompt") or ""), str(it["user_prompt"]), enable_thinking=enable_thinking)
                pfx = str(it.get("force_prefix") or "")
                ids = self.tok.encode(pstr + pfx, add_special_tokens=False)
                p_len = len(self.tok.encode(pstr, add_special_tokens=False))
                inp = torch.tensor([ids], dtype=torch.long, device=self.device)
                buf.clear()
                _ = self.model(input_ids=inp, use_cache=False, logits_to_keep=1)
                start_pos = max(0, p_len - 1) if pfx else max(0, len(ids) - 16)
                for li, ei in targets:
                    h = buf[li][0, start_pos:, :]  # [T, H]
                    z = F.linear(h.to(self.model.model.layers[li].mlp.gate.weight.dtype), self.model.model.layers[li].mlp.gate.weight).float()
                    top_v, top_i = z.topk(8, dim=-1)
                    probs = F.softmax(top_v, dim=-1)
                    hit_mask = (top_i == ei)
                    n_tok = float(z.shape[0])
                    st = stats[f"L{li}_E{ei}"]
                    st["n"] += n_tok
                    st["hits"] += float(hit_mask.any(dim=-1).sum().item())
                    st["w_sum"] += float((probs * hit_mask.float()).sum().item())
                    ranks = (z > z[:, ei : ei + 1]).sum(dim=-1).float()
                    st["rank_sum"] += float(ranks.sum().item())
        finally:
            for hk in hooks:
                hk.remove()
        out = {}
        for k, st in stats.items():
            n = max(1.0, st["n"])
            out[k] = {"pct_top8": round(100.0 * st["hits"] / n, 1), "mean_w": round(st["w_sum"] / n, 4), "mean_rank": round(st["rank_sum"] / n, 1), "n_tok": int(st["n"])}
        return {"routing": out, "sec": round(time.perf_counter() - t0, 2)}


def _resolve_model_dir() -> str:
    env_dir = os.environ.get("WSP_MODEL_DIR")
    if env_dir and os.path.isdir(env_dir):
        return env_dir
    st_path = Path("/content/drive/MyDrive/WSP_Qwen36_35B_Ante8/telemetry/status.json")
    if st_path.exists():
        try:
            st = json.loads(st_path.read_text(encoding="utf-8-sig"))
            md = (st.get("cell1_summary") or {}).get("model_local_dir")
            if md and os.path.isdir(md):
                return str(md)
        except Exception:
            pass
    if os.path.isdir(DEFAULT_MODEL_DIR):
        return DEFAULT_MODEL_DIR
    snap_root = Path("/content/hf_cache/hub/models--Qwen--Qwen3.6-35B-A3B/snapshots")
    if snap_root.is_dir():
        snaps = sorted([p for p in snap_root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True)
        if snaps:
            return str(snaps[0])
    return DEFAULT_MODEL_DIR

def main() -> None:
    RPC_DIR.mkdir(parents=True, exist_ok=True)
    for stale in (REQ_PATH, RESP_PATH, READY_PATH):
        if stale.exists():
            stale.unlink()

    model_dir = _resolve_model_dir()
    sess = Resident35BSession(model_dir=model_dir)
    _atomic_write_json(READY_PATH, {
        "pid": os.getpid(),
        "status": "ready",
        "initial_load_sec": sess.initial_load_sec,
        "vram_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
    })
    print(f"WORKER_35B_READY pid={os.getpid()} load={sess.initial_load_sec}s vram={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    while True:
        if not REQ_PATH.exists():
            time.sleep(0.005)
            continue
        try:
            req = json.loads(REQ_PATH.read_text(encoding="utf-8"))
        except Exception:
            time.sleep(0.05)
            continue

        req_id = req.get("req_id", str(time.time()))
        cmd = str(req.get("cmd", ""))
        try:
            REQ_PATH.unlink(missing_ok=True)
        except Exception:
            pass

        if cmd == "shutdown":
            _atomic_write_json(RESP_PATH, {"req_id": req_id, "ok": True, "cmd": "shutdown"})
            break

        try:
            if cmd == "ping":
                res = {"pong": True, "version": "v8h_blackwell_fp8_gumbel_b24_4096", "pid": os.getpid(), "vram_gb": round(torch.cuda.memory_allocated() / 1e9, 2), "cg_buckets": sorted(f"{b}x{l}" for b, l in sess.fast_decoder.slots.keys())}
            elif cmd == "english_control":
                res = sess.handle_english_control(req)
            elif cmd == "build_nullspace":
                res = sess.handle_build_nullspace(req)
            elif cmd == "episode":
                res = sess.handle_episode(req)
            elif cmd == "episode_batch":
                res = sess.handle_episode_batch(req)
            elif cmd == "generate_batch":
                res = sess.handle_generate_batch(req)
            elif cmd == "microscope":
                res = sess.handle_microscope(req)
            elif cmd == "l39_probe_batch":
                res = sess.handle_l39_probe_batch(req)
            elif cmd == "l39_probe_batch_v2":
                res = sess.handle_l39_probe_batch_v2(req)
            elif cmd == "check_expert_routing":
                res = sess.handle_check_expert_routing(req)
            else:
                raise ValueError(f"Unknown cmd: {cmd}")
            _atomic_write_json(RESP_PATH, {"req_id": req_id, "ok": True, "cmd": cmd, "result": res})
            print(f"DONE req={req_id} cmd={cmd}", flush=True)
        except Exception as exc:
            _atomic_write_json(RESP_PATH, {
                "req_id": req_id, "ok": False, "cmd": cmd,
                "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc(),
            })
            print(f"ERR req={req_id} cmd={cmd}: {type(exc).__name__}: {exc}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
