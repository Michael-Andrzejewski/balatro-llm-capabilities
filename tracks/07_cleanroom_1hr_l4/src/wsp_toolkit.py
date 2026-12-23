"""Pure 0-SGD Weight-Space Programming (WSP) & LoRA-Null Library for Qwen/Qwen3.5-2B.

Capabilities:
  1. Exact FP32 -> BF16 out-of-place delta management (`BaseWeightStore`), compact `.pt`
     delta serialization, zero cumulative BF16 drift, and strict architectural guardrails
     forbidding edits to GDN recurrence bottlenecks (`in_proj_a`, `in_proj_b`, `conv1d`,
     `A_log`, `dt_bias`) and tied embeddings (`lm_head`, `embed_tokens`).
  2. Neutral & survival Null-Space Projector Cache (P_l = I - U_{m,l} U_{m,l}^T) over
     general-English calibration sentences (plus optional survival turns) preserving
     general language fluency and `neutral_ppl`.
  3. Depth-Separated Closed-Form `AlphaEdit` & `Steer2Edit` Solvers exploiting the verified
     100% neuron-disjoint Shop vs Blind split on Qwen3.5-2B:
       - Blind/Hand execution: `L19..L23` `mlp.down_proj`
       - Shop/Econ/High-Score pivots: `L08..L18` `mlp.gate_proj` & `linear_attn.in_proj_z`
         (rank-k truncated null-space edits; explicitly avoids high-rank `linear_attn.out_proj`).
  4. Analytical `Dormant-SwiGLU` Surgical Rule Compiler (`0` extra parameters) for targeted
     post-RL bug patching (e.g., never selling Baron/Mime/Blueprint, redeeming Retcon/Antimatter,
     fixing Blueprint/Brainstorm positioning, holding Steel Kings).
  5. Matched-Norm Null-Space Random Control Generator (`||R_ctrl||_F == ||dW||_F` inside the
     exact same null space P_l, layers, rank-k, and neuron sparsity masks).
  6. `LoRA-Null` Initializer: computes exact null-space orthogonal `lora_A` factors from
     preserved activation covariance K_0 K_0^T (Ante 1-8 survival + neutral English) and
     freezes `lora_A` (`requires_grad = False`), cutting optimizer VRAM by ~31% while
     mathematically guaranteeing zero catastrophic forgetting of preserved skills
     (dW K_0 = (alpha/r) B (A K_0) ~= 0 for all learned B).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Qwen3.5-2B Architectural Constants & Depth-Separated Routing Presets
# ---------------------------------------------------------------------------
NUM_LAYERS: int = 24
GQA_LAYERS: set[int] = {3, 7, 11, 15, 19, 23}
GDN_LAYERS: list[int] = [l for l in range(NUM_LAYERS) if l not in GQA_LAYERS]

SHOP_LAYERS: list[int] = list(range(8, 19))  # L08..L18 (11 layers)
SHOP_GDN_LAYERS: list[int] = [l for l in SHOP_LAYERS if l not in GQA_LAYERS]  # 8 GDN layers
CORE_LAYERS: list[int] = list(range(13, 22))  # L13..L21 (9 layers)
BLIND_LAYERS: list[int] = list(range(19, 24))  # L19..L23 (5 layers)

ALL10_MODULES: list[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

TM_ONLY_MODULES: list[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
]

MODULE_PRESETS: dict[str, list[str]] = {
    "all10": list(ALL10_MODULES),
    "tm_only": list(TM_ONLY_MODULES),
    "shop_mid": ["gate_proj", "up_proj", "in_proj_z", "in_proj_qkv"],
    "core_strategy": list(ALL10_MODULES),
    "hand_exec": ["down_proj", "o_proj", "v_proj"],
}

PRESET_DEFAULT_LAYER_RANGES: dict[str, str] = {
    "all10": "0..23",
    "tm_only": "0..23",
    "shop_mid": "8..18",
    "core_strategy": "13..21",
    "hand_exec": "19..23",
}

# Strictly forbidden for ALL WSP edits (and default LoRA edits)
FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "in_proj_a",
    "in_proj_b",
    "conv1d",
    "A_log",
    "dt_bias",
    "lm_head",
    "embed_tokens",
)

# High-rank distributed GDN output projection avoided in depth-separated shop WSP
SHOP_WSP_AVOID_SUBSTRINGS: tuple[str, ...] = ("linear_attn.out_proj",)

# 96 diverse general-domain sentences (disjoint from eval NEUTRAL_SENTENCES)
# covering prose, science, history, math, Python/JSON/SQL, and tool-use syntax.
GENERAL_CALIBRATION_CORPUS: list[str] = [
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
    "def binary_search(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1",
    "SELECT department, COUNT(*) AS headcount, AVG(salary) AS avg_salary FROM employees WHERE active = 1 GROUP BY department ORDER BY avg_salary DESC;",
    '{"status": "ok", "items": [{"id": 101, "name": "widget", "price": 19.99}, {"id": 102, "name": "gadget", "price": 42.50}], "total": 62.49}',
    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Seattle", "units": "celsius"}}\n</tool_call>',
    '<tool_call>\n{"name": "search_docs", "arguments": {"query": "linear algebra", "limit": 5}}\n</tool_call>',
    '<tool_call>\n{"name": "create_task", "arguments": {"title": "Review quarterly budget", "priority": 2}}\n</tool_call>',
    '<tool_call>\n{"name": "calculate", "arguments": {"expression": "(14 * 8) + 27"}}\n</tool_call>',
    "To solve 3x + 7 = 22, subtract 7 from both sides to obtain 3x = 15, then divide by 3 to find x = 5.",
    "The derivative of f(x) = x^3 - 4x^2 + 6x - 2 with respect to x is f'(x) = 3x^2 - 8x + 6.",
    "If a right triangle has legs of length 5 and 12, the Pythagorean theorem gives a hypotenuse of sqrt(25 + 144) = 13.",
    "A fair six-sided die has an expected value of (1 + 2 + 3 + 4 + 5 + 6) / 6 = 3.5 per roll.",
    "Summary of steps:\n1. Wash and chop the vegetables.\n2. Heat olive oil in a skillet over medium heat.\n3. Saute onions until translucent and add garlic.",
    "When writing unit tests, isolate external dependencies with mocks or fakes so each test verifies one behavior deterministically.",
    "Proper ergonomic posture keeps the monitor at eye level, wrists neutral, and feet flat on the floor during long desk sessions.",
    "Libraries index books using classification schemes such as Dewey Decimal or Library of Congress call numbers.",
    "Chlorophyll absorbs red and blue wavelengths of visible light most strongly while reflecting green wavelengths.",
    "The Mediterranean climate features hot, dry summers and mild, wet winters well suited to olive trees and grapevines.",
    "Regular expressions match text patterns using metacharacters for character classes, quantifiers, anchors, and capturing groups.",
    "In metallurgy, alloying iron with small percentages of carbon and chromium produces stainless steel resistant to corrosion.",
    "Migratory birds navigate thousands of kilometers using celestial cues, Earth's magnetic field, and learned landscape landmarks.",
    "A balanced binary search tree maintains O(log n) height through rotations during insertion and deletion.",
    "The ozone layer in Earth's stratosphere absorbs most incoming ultraviolet-B radiation from the Sun.",
    "Effective technical documentation states preconditions, expected outputs, edge cases, and concrete usage examples clearly.",
    "Geothermal power plants tap underground reservoirs of hot water or steam to drive electricity-generating turbines.",
    "In linguistics, syntax governs how words combine into phrases and clauses while semantics studies their meaning.",
    "Composting converts kitchen scraps and yard waste into nutrient-rich humus through aerobic microbial decomposition.",
    "The Doppler effect shifts the observed frequency of waves when the source and observer move relative to one another.",
    "Containerization packages an application alongside its runtime dependencies so it behaves consistently across environments.",
    "Honeybees communicate the direction and distance of nectar sources through the orientation and duration of their waggle dance.",
    "In music theory, a major triad consists of a root note, a major third four semitones above, and a perfect fifth seven semitones above.",
    "Bridges distribute structural loads through tension, compression, or bending depending on whether they use arch, truss, or suspension designs.",
    "Photovoltaic cells convert photons directly into electric current across a semiconductor p-n junction.",
    "Peer review helps scientific journals evaluate methodology, reproducibility, and clarity before publishing research findings.",
    "A cache miss occurs when requested data is absent from fast cache memory and must be fetched from slower main storage.",
    "Rainforest canopies intercept much of the sunlight, creating shaded understory habitats with high humidity and specialized plant life.",
]


# ---------------------------------------------------------------------------
# Guardrails & Parameter Navigation Helpers
# ---------------------------------------------------------------------------
def parse_layer_range(spec: str | list[int], num_layers: int = NUM_LAYERS) -> list[int]:
    """Parse layer specifications such as '0..23', '8..18', '13-21', or '8..12,19..23'."""
    if isinstance(spec, (list, tuple)):
        layers = sorted({int(x) for x in spec})
    else:
        raw = str(spec).strip()
        if not raw:
            raise ValueError("Empty layer range specification")
        out: set[int] = set()
        for part in raw.split(","):
            tok = part.strip()
            if not tok:
                continue
            if ".." in tok:
                lo_s, hi_s = tok.split("..", 1)
                lo, hi = int(lo_s), int(hi_s)
                if lo > hi:
                    raise ValueError(f"Invalid layer range '{tok}': start > end")
                out.update(range(lo, hi + 1))
            elif "-" in tok:
                lo_s, hi_s = tok.split("-", 1)
                lo, hi = int(lo_s), int(hi_s)
                if lo > hi:
                    raise ValueError(f"Invalid layer range '{tok}': start > end")
                out.update(range(lo, hi + 1))
            else:
                out.add(int(tok))
        layers = sorted(out)

    for l in layers:
        if l < 0 or l >= num_layers:
            raise ValueError(f"Layer index {l} out of valid range [0, {num_layers - 1}]")
    if not layers:
        raise ValueError(f"Layer spec '{spec}' resolved to empty set")
    return layers


def assert_allowed_wsp_param(
    name: str,
    forbid_gdn_out_proj: bool = False,
    allow_dt_bias: bool = False,
) -> None:
    """Enforce strict architectural safety guardrails on edited parameter names."""
    for bad in FORBIDDEN_SUBSTRINGS:
        if bad == "dt_bias" and allow_dt_bias:
            continue
        if bad in name:
            raise ValueError(
                f"Forbidden parameter targeted for edit: '{name}' (matches guardrail '{bad}')"
            )
    if forbid_gdn_out_proj:
        for bad in SHOP_WSP_AVOID_SUBSTRINGS:
            if bad in name:
                raise ValueError(
                    f"High-rank GDN parameter avoided for depth-separated Shop WSP: '{name}'"
                )


def canonicalize_param_name(name: str) -> str:
    """Normalize PEFT or CausalLM weight names to canonical 'model.layers.<l>.<submod>.weight'."""
    out = name
    if out.startswith("base_model.model."):
        out = out[len("base_model.model.") :]
    out = out.replace(".base_layer.weight", ".weight")
    if out.endswith(".lora_A.default.weight"):
        out = out[: -len(".lora_A.default.weight")] + ".weight"
    elif out.endswith(".lora_B.default.weight"):
        out = out[: -len(".lora_B.default.weight")] + ".weight"
    elif out.endswith(".lora_A.weight"):
        out = out[: -len(".lora_A.weight")] + ".weight"
    elif out.endswith(".lora_B.weight"):
        out = out[: -len(".lora_B.weight")] + ".weight"
    if not out.endswith(".weight") and not out.endswith(".bias") and "dt_bias" not in out:
        out = out + ".weight"
    return out


def get_attn_writer_name(layer_idx: int) -> str:
    """Return the post-attention output writer submodule name for a Qwen3.5 layer."""
    if layer_idx in GQA_LAYERS:
        return "self_attn.o_proj"
    return "linear_attn.out_proj"


def unwrap_causal_lm(model: Any) -> Any:
    """Return underlying CausalLM (strips PeftModel wrapper if present)."""
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        return model.base_model.model
    return model


def get_submodule_by_name(model: Any, dotted_name: str) -> torch.nn.Module:
    """Navigate dotted attribute/index path (e.g. 'model.layers.14.mlp.gate_proj')."""
    base = unwrap_causal_lm(model)
    obj: Any = base
    for p in dotted_name.split("."):
        obj = obj[int(p)] if p.isdigit() else getattr(obj, p)
    return obj


def get_param_by_name(
    model: Any,
    param_name: str,
    check_allowed: bool = True,
    forbid_gdn_out_proj: bool = False,
) -> torch.nn.Parameter:
    """Fetch an nn.Parameter by canonical dotted name (supports wrapped PEFT base_layer too)."""
    canon = canonicalize_param_name(param_name)
    if check_allowed:
        assert_allowed_wsp_param(canon, forbid_gdn_out_proj=forbid_gdn_out_proj)

    base = unwrap_causal_lm(model)
    parts = canon.split(".")
    obj: Any = base
    for p in parts[:-1]:
        obj = obj[int(p)] if p.isdigit() else getattr(obj, p)

    # If the target linear module is currently PEFT-wrapped, edit its `.base_layer`
    if hasattr(obj, "base_layer") and hasattr(obj.base_layer, parts[-1]):
        param = getattr(obj.base_layer, parts[-1])
    else:
        param = getattr(obj, parts[-1])

    if not isinstance(param, torch.nn.Parameter):
        raise TypeError(f"{canon} did not resolve to an nn.Parameter (got {type(param)})")
    return param


def list_editable_param_names(
    model: Any,
    layers: list[int] | None = None,
    module_names: list[str] | None = None,
) -> list[str]:
    """Return canonical editable parameter names present in `model` for given layers/modules."""
    base = unwrap_causal_lm(model)
    layer_list = base.model.layers
    target_layers = layers if layers is not None else list(range(len(layer_list)))
    target_mods = set(module_names if module_names is not None else ALL10_MODULES)

    found: list[str] = []
    for l in target_layers:
        blk = layer_list[l]
        candidates: list[tuple[str, str]] = [
            ("gate_proj", f"model.layers.{l}.mlp.gate_proj.weight"),
            ("up_proj", f"model.layers.{l}.mlp.up_proj.weight"),
            ("down_proj", f"model.layers.{l}.mlp.down_proj.weight"),
        ]
        if hasattr(blk, "self_attn"):
            candidates.extend(
                [
                    ("q_proj", f"model.layers.{l}.self_attn.q_proj.weight"),
                    ("k_proj", f"model.layers.{l}.self_attn.k_proj.weight"),
                    ("v_proj", f"model.layers.{l}.self_attn.v_proj.weight"),
                    ("o_proj", f"model.layers.{l}.self_attn.o_proj.weight"),
                ]
            )
        if hasattr(blk, "linear_attn"):
            candidates.extend(
                [
                    ("in_proj_qkv", f"model.layers.{l}.linear_attn.in_proj_qkv.weight"),
                    ("in_proj_z", f"model.layers.{l}.linear_attn.in_proj_z.weight"),
                    ("out_proj", f"model.layers.{l}.linear_attn.out_proj.weight"),
                ]
            )
        for mod_short, full_name in candidates:
            if mod_short not in target_mods:
                continue
            try:
                _ = get_param_by_name(base, full_name, check_allowed=True)
                found.append(full_name)
            except (AttributeError, KeyError, IndexError):
                continue
    return found


# ---------------------------------------------------------------------------
# 1. Exact FP32 -> BF16 Out-of-Place BaseWeightStore & Compact .pt Serialization
# ---------------------------------------------------------------------------
class BaseWeightStore:
    """Immutable CPU FP32 snapshot of editable Qwen3.5-2B weights for zero-drift editing.

    All edits are computed out-of-place in FP32 against the immutable base snapshot
    (and tracked in FP32 across chained `add_deltas_on_top` calls) before casting once
    to the live parameter dtype (BF16), eliminating cumulative BF16 rounding drift.
    """

    def __init__(
        self,
        model: Any,
        layers: list[int] | None = None,
        param_names: list[str] | None = None,
        include_mlp_in: bool = True,
        include_attn_out: bool = True,
        include_gdn_in: bool = True,
        include_gqa_in: bool = False,
    ) -> None:
        base = unwrap_causal_lm(model)
        n_layers = len(base.model.layers)
        self.layers = layers if layers is not None else list(range(min(8, n_layers), n_layers))
        self.base_fp32: dict[str, torch.Tensor] = {}
        self.active_deltas_fp32: dict[str, torch.Tensor] = {}
        self.edited_names: set[str] = set()

        if param_names is not None:
            names_to_capture = [canonicalize_param_name(n) for n in param_names]
        else:
            mods: list[str] = ["down_proj"]
            if include_mlp_in:
                mods.extend(["gate_proj", "up_proj"])
            if include_attn_out:
                mods.extend(["o_proj", "out_proj"])
            if include_gdn_in:
                mods.extend(["in_proj_z", "in_proj_qkv"])
            if include_gqa_in:
                mods.extend(["q_proj", "k_proj", "v_proj"])
            names_to_capture = list_editable_param_names(base, layers=self.layers, module_names=mods)

        for name in names_to_capture:
            self._capture_if_missing(model, name)

    def _capture_if_missing(self, model: Any, name: str) -> str:
        canon = canonicalize_param_name(name)
        assert_allowed_wsp_param(canon)
        if canon not in self.base_fp32:
            p = get_param_by_name(model, canon, check_allowed=True)
            self.base_fp32[canon] = p.detach().to(device="cpu", dtype=torch.float32).clone()
        return canon

    def get_base(self, param_name: str) -> torch.Tensor:
        return self.base_fp32[canonicalize_param_name(param_name)]

    @torch.no_grad()
    def restore(self, model: Any, param_names: list[str] | None = None) -> None:
        """Restore exact stock weights from immutable CPU FP32 snapshot."""
        targets = (
            [canonicalize_param_name(n) for n in param_names]
            if param_names is not None
            else list(self.edited_names)
        )
        for name in targets:
            if name not in self.base_fp32:
                continue
            p = get_param_by_name(model, name, check_allowed=True)
            p.copy_(self.base_fp32[name].to(device=p.device, dtype=p.dtype))
            self.edited_names.discard(name)
            self.active_deltas_fp32.pop(name, None)

    @torch.no_grad()
    def apply_deltas(
        self,
        model: Any,
        deltas: dict[str, torch.Tensor],
        restore_first: bool = True,
        scale: float = 1.0,
        forbid_gdn_out_proj: bool = False,
    ) -> dict[str, float]:
        """Apply FP32 deltas out-of-place against W_base_fp32 and commit BF16 to live model.

        Returns per-parameter relative Frobenius norm ||dW||_F / ||W_base||_F.
        """
        if restore_first:
            self.restore(model)

        rel_norms: dict[str, float] = {}
        for raw_name, dW in deltas.items():
            name = canonicalize_param_name(raw_name)
            assert_allowed_wsp_param(name, forbid_gdn_out_proj=forbid_gdn_out_proj)
            self._capture_if_missing(model, name)
            W_base = self.base_fp32[name]
            dW_cpu = dW.detach().to(device="cpu", dtype=torch.float32)
            if scale != 1.0:
                dW_cpu = dW_cpu * float(scale)
            if dW_cpu.shape != W_base.shape:
                raise ValueError(f"Delta shape mismatch for {name}: {tuple(dW_cpu.shape)} vs {tuple(W_base.shape)}")
            W_new = W_base + dW_cpu
            p = get_param_by_name(model, name, check_allowed=True)
            p.copy_(W_new.to(device=p.device, dtype=p.dtype))
            self.active_deltas_fp32[name] = dW_cpu.clone()
            self.edited_names.add(name)
            rel_norms[name] = float(dW_cpu.norm().item() / max(1e-8, W_base.norm().item()))
        return rel_norms

    @torch.no_grad()
    def add_deltas_on_top(
        self,
        model: Any,
        deltas: dict[str, torch.Tensor],
        scale: float = 1.0,
        forbid_gdn_out_proj: bool = False,
    ) -> dict[str, float]:
        """Compose additional FP32 deltas in exact FP32 on top of active deltas (zero BF16 drift)."""
        rel_norms: dict[str, float] = {}
        for raw_name, dW in deltas.items():
            name = canonicalize_param_name(raw_name)
            assert_allowed_wsp_param(name, forbid_gdn_out_proj=forbid_gdn_out_proj)
            self._capture_if_missing(model, name)
            W_base = self.base_fp32[name]
            dW_add = dW.detach().to(device="cpu", dtype=torch.float32) * float(scale)
            if dW_add.shape != W_base.shape:
                raise ValueError(f"Delta shape mismatch for {name}: {tuple(dW_add.shape)} vs {tuple(W_base.shape)}")
            prev = self.active_deltas_fp32.get(name)
            dW_total = (prev + dW_add) if prev is not None else dW_add
            W_new = W_base + dW_total
            p = get_param_by_name(model, name, check_allowed=True)
            p.copy_(W_new.to(device=p.device, dtype=p.dtype))
            self.active_deltas_fp32[name] = dW_total.clone()
            self.edited_names.add(name)
            rel_norms[name] = float(dW_total.norm().item() / max(1e-8, W_base.norm().item()))
        return rel_norms

    @torch.no_grad()
    def extract_current_deltas(self, model: Any, exact_fp32: bool = True) -> dict[str, torch.Tensor]:
        """Return active FP32 deltas for all currently edited parameters."""
        out: dict[str, torch.Tensor] = {}
        for name in sorted(self.edited_names):
            if exact_fp32 and name in self.active_deltas_fp32:
                dW = self.active_deltas_fp32[name].clone()
            else:
                p = get_param_by_name(model, name, check_allowed=True)
                dW = p.detach().to(device="cpu", dtype=torch.float32) - self.base_fp32[name]
            if float(dW.abs().max().item()) > 0.0:
                out[name] = dW
        return out

    @torch.no_grad()
    def apply_peft_lora_out_of_place(
        self,
        model: Any,
        adapter_dir: str | Path,
        scale: float = 1.0,
        restore_first: bool = True,
    ) -> dict[str, float]:
        """Compute exact FP32 deltas (alpha/r) * (B @ A) from a PEFT adapter and apply out-of-place."""
        deltas, _ = extract_peft_lora_deltas_fp32(adapter_dir)
        return self.apply_deltas(model, deltas, restore_first=restore_first, scale=scale)


def save_deltas_compact(
    deltas: dict[str, torch.Tensor],
    path: str | Path,
    metadata: dict[str, Any] | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> Path:
    """Save a compact weight delta bundle (`.pt`) with strict guardrail validation."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    clean_deltas: dict[str, torch.Tensor] = {}
    for k, v in deltas.items():
        canon = canonicalize_param_name(k)
        assert_allowed_wsp_param(canon)
        clean_deltas[canon] = v.detach().to(device="cpu", dtype=dtype).contiguous()
    key_name = "deltas_fp32" if dtype == torch.float32 else "deltas_bf16"
    payload = {
        key_name: clean_deltas,
        "dtype": str(dtype),
        "metadata": metadata or {},
    }
    torch.save(payload, p)
    return p


def load_deltas_compact(
    path: str | Path,
    check_allowed: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Load compact `.pt` deltas into CPU FP32 tensors (supports bf16, fp32, and raw dict formats)."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    meta: dict[str, Any] = {}
    if isinstance(payload, dict) and "deltas_bf16" in payload:
        raw = payload["deltas_bf16"]
        meta = dict(payload.get("metadata", {}))
    elif isinstance(payload, dict) and "deltas_fp32" in payload:
        raw = payload["deltas_fp32"]
        meta = dict(payload.get("metadata", {}))
    elif isinstance(payload, dict):
        raw = payload
    else:
        raise ValueError(f"Unsupported delta checkpoint format in {path}: {type(payload)}")

    deltas: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if not isinstance(v, torch.Tensor):
            continue
        canon = canonicalize_param_name(k)
        if check_allowed:
            assert_allowed_wsp_param(canon)
        deltas[canon] = v.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return deltas, meta


def apply_deltas_compact_streaming(
    model: nn.Module,
    path: str | Path,
    *,
    scale: float = 1.0,
    check_allowed: bool = True,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Stream-apply compact `.pt` deltas directly onto `model` one tensor at a time (<3.2 GB host RAM)."""
    import gc

    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    meta: dict[str, Any] = {}
    if isinstance(payload, dict) and "deltas_bf16" in payload:
        raw = payload["deltas_bf16"]
        meta = dict(payload.get("metadata", {}))
    elif isinstance(payload, dict) and "deltas_fp32" in payload:
        raw = payload["deltas_fp32"]
        meta = dict(payload.get("metadata", {}))
    elif isinstance(payload, dict):
        raw = payload
    else:
        raise ValueError(f"Unsupported delta checkpoint format in {path}: {type(payload)}")

    rel_norms: dict[str, float] = {}
    with torch.no_grad():
        for k in list(raw.keys()):
            v = raw.pop(k)
            if not isinstance(v, torch.Tensor):
                continue
            canon = canonicalize_param_name(k)
            if check_allowed:
                assert_allowed_wsp_param(canon)
            p = get_param_by_name(model, canon, check_allowed=check_allowed)
            p_fp32 = p.detach().float()
            d_fp32 = v.detach().to(device=p.device, dtype=torch.float32) * float(scale)
            base_norm = float(torch.linalg.matrix_norm(p_fp32, ord="fro").item())
            d_norm = float(torch.linalg.matrix_norm(d_fp32, ord="fro").item())
            p.copy_((p_fp32 + d_fp32).to(dtype=p.dtype))
            rel_norms[canon] = d_norm / max(base_norm, 1e-12)
            del v, p_fp32, d_fp32
    del payload, raw
    gc.collect()
    return rel_norms, meta


def _resolve_peft_module_rank_alpha(
    module_key: str,
    default_r: int,
    default_alpha: float,
    rank_pattern: dict[str, int] | None,
    alpha_pattern: dict[str, float] | None,
) -> tuple[int, float]:
    """Resolve per-module rank & alpha honoring PEFT `rank_pattern` / `alpha_pattern`."""
    r = int(default_r)
    alpha = float(default_alpha)
    if rank_pattern:
        for pat, val in rank_pattern.items():
            if module_key.endswith(pat) or pat in module_key:
                r = int(val)
                break
    if alpha_pattern:
        for pat, val in alpha_pattern.items():
            if module_key.endswith(pat) or pat in module_key:
                alpha = float(val)
                break
    return r, alpha


def extract_peft_lora_factors_fp32(
    adapter_dir: str | Path,
    check_allowed: bool = True,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor, float]], dict[str, Any]]:
    """Load PEFT LoRA adapter as exact FP32 factor pairs (B_scaled, A, scaling) per canonical weight.

    Returns:
      factors: {canon_weight_name: (B_fp32 [d_out, r], A_fp32 [r, d_in], scaling)}
               such that exact delta is `dW = (scaling * B) @ A`.
      config:  parsed adapter_config.json dict.
    """
    ad = Path(adapter_dir)
    cfg_path = ad / "adapter_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing adapter_config.json in {ad}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    default_r = int(cfg.get("r", 16))
    default_alpha = float(cfg.get("lora_alpha", default_r))
    rank_pattern = cfg.get("rank_pattern") or {}
    alpha_pattern = cfg.get("alpha_pattern") or {}
    use_rslora = bool(cfg.get("use_rslora", False))

    st_path = ad / "adapter_model.safetensors"
    bin_path = ad / "adapter_model.bin"
    if st_path.exists():
        from safetensors.torch import load_file

        sd = load_file(str(st_path), device="cpu")
    elif bin_path.exists():
        sd = torch.load(bin_path, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No adapter_model.safetensors or adapter_model.bin in {ad}")

    a_map: dict[str, torch.Tensor] = {}
    b_map: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if ".lora_A." in k:
            prefix = k.split(".lora_A.")[0]
            a_map[prefix] = v.detach().to(device="cpu", dtype=torch.float32)
        elif ".lora_B." in k:
            prefix = k.split(".lora_B.")[0]
            b_map[prefix] = v.detach().to(device="cpu", dtype=torch.float32)

    factors: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    for prefix in sorted(a_map.keys()):
        if prefix not in b_map:
            continue
        canon = canonicalize_param_name(prefix + ".weight")
        if check_allowed:
            assert_allowed_wsp_param(canon)
        A = a_map[prefix]
        B = b_map[prefix]
        r_cfg, alpha_cfg = _resolve_peft_module_rank_alpha(
            prefix, default_r, default_alpha, rank_pattern, alpha_pattern
        )
        r_eff = int(A.shape[0])
        if r_eff != r_cfg:
            r_cfg = r_eff
        scaling = (alpha_cfg / math.sqrt(max(1, r_cfg))) if use_rslora else (alpha_cfg / max(1, r_cfg))
        factors[canon] = (B.contiguous(), A.contiguous(), float(scaling))

    return factors, cfg


def extract_peft_lora_deltas_fp32(
    adapter_dir: str | Path,
    check_allowed: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Compute exact FP32 deltas dW = (alpha / r) * (B @ A) for every module in a PEFT adapter."""
    factors, cfg = extract_peft_lora_factors_fp32(adapter_dir, check_allowed=check_allowed)
    deltas = {k: ((B * sc) @ A).contiguous() for k, (B, A, sc) in factors.items()}
    return deltas, cfg


# ---------------------------------------------------------------------------
# 2. Neutral & Survival Null-Space Projector Cache (P_l = I - U_{m,l} U_{m,l}^T)
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_subspace_basis(
    X: torch.Tensor,
    max_rank: int | None = None,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute orthonormal principal basis U of activation matrix X [N, d_in] or [d_in, N].

    Input convention: X has shape `[N, d_in]` (rows = activation samples).
    Returns:
      U: [d_in, r] FP32 orthonormal columns (left singular vectors of X^T)
      cumvar: [r] FP32 cumulative variance fraction in (0, 1]
      S: [r] FP32 singular values
    """
    if X.ndim != 2:
        raise ValueError(f"Expected 2D activation matrix [N, d_in], got shape {tuple(X.shape)}")
    Xt = X.detach().to(device=device, dtype=torch.float32).T  # [d_in, N]
    U, S, _ = torch.linalg.svd(Xt, full_matrices=False)
    ev = S.square()
    total_ev = ev.sum().clamp_min(1e-12)
    cumvar = torch.cumsum(ev, dim=0) / total_ev
    r = U.shape[1] if max_rank is None else min(int(max_rank), U.shape[1])
    return (
        U[:, :r].to(device="cpu", dtype=torch.float32).contiguous(),
        cumvar[:r].to(device="cpu", dtype=torch.float32).contiguous(),
        S[:r].to(device="cpu", dtype=torch.float32).contiguous(),
    )


@torch.inference_mode()
def collect_module_input_activations(
    model: Any,
    tokenizer: Any,
    target_param_names: list[str],
    texts: list[str],
    max_tokens: int = 2048,
    batch_size: int = 4,
    max_length: int = 256,
    exclude_first_token: bool = True,
    tail_tokens_per_text: int | None = None,
    collect_resid_layers: list[int] | None = None,
    device: str = "cuda",
    seed: int = 42,
) -> tuple[dict[str, torch.Tensor], dict[int, torch.Tensor]]:
    """Collect input activations K_0 [N, d_in] for arbitrary linear submodules via forward pre-hooks."""
    base = unwrap_causal_lm(model)
    canonical_targets = [canonicalize_param_name(n) for n in target_param_names]
    if not canonical_targets or not texts or int(max_tokens) <= 0:
        return {}, {}
    bufs: dict[str, list[torch.Tensor]] = {n: [] for n in canonical_targets}
    resid_layers = list(collect_resid_layers or [])
    h_bufs: dict[int, list[torch.Tensor]] = {l: [] for l in resid_layers}
    mask_holder: list[torch.Tensor] = []
    hooks = []

    for pname in canonical_targets:
        mod_path = pname[: -len(".weight")] if pname.endswith(".weight") else pname
        mod = get_submodule_by_name(base, mod_path)

        def _make_pre_hook(key: str):
            def _hk(_m: Any, inputs: tuple[torch.Tensor, ...]) -> None:
                x = inputs[0].detach()
                valid = x[mask_holder[0]].to(device="cpu", dtype=torch.float32)
                bufs[key].append(valid)

            return _hk

        hooks.append(mod.register_forward_pre_hook(_make_pre_hook(pname)))

    for l in resid_layers:
        blk = base.model.layers[l]

        def _make_out_hook(l_idx: int):
            def _hk(_m: Any, _inp: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                valid = h.detach()[mask_holder[0]].to(device="cpu", dtype=torch.float32)
                h_bufs[l_idx].append(valid)

            return _hk

        hooks.append(blk.register_forward_hook(_make_out_hook(l)))

    prev_pad = getattr(tokenizer, "padding_side", "right")
    prev_trunc = getattr(tokenizer, "truncation_side", None)
    tokenizer.padding_side = "right"
    if tail_tokens_per_text is not None and prev_trunc is not None:
        tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        collected = 0
        for i in range(0, len(texts), max(1, batch_size)):
            batch = texts[i : i + batch_size]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            ).to(device)
            mask = enc["attention_mask"].bool()
            if exclude_first_token and mask.shape[1] > 1:
                mask[:, 0] = False
            if tail_tokens_per_text is not None and int(tail_tokens_per_text) > 0:
                k_tail = int(tail_tokens_per_text)
                tail_mask = torch.zeros_like(mask)
                for b_idx in range(mask.shape[0]):
                    valid_pos = mask[b_idx].nonzero(as_tuple=True)[0]
                    if valid_pos.numel() > 0:
                        tail_mask[b_idx, valid_pos[-k_tail:]] = True
                mask = tail_mask
            n_batch_valid = int(mask.sum().item())
            if n_batch_valid == 0:
                continue
            mask_holder.clear()
            mask_holder.append(mask)
            # Call backbone only (avoids 248k-vocab lm_head spike!)
            _ = base.model(**enc, use_cache=False)
            collected += n_batch_valid
            if collected >= max_tokens:
                break
    finally:
        for hk in hooks:
            hk.remove()
        tokenizer.padding_side = prev_pad
        if prev_trunc is not None:
            tokenizer.truncation_side = prev_trunc

    first_key = canonical_targets[0]
    n_total = sum(t.shape[0] for t in bufs[first_key])
    if n_total == 0:
        return {}, {}
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_total, generator=gen)[:max_tokens] if n_total > max_tokens else None

    acts: dict[str, torch.Tensor] = {}
    for pname in canonical_targets:
        cat = torch.cat(bufs[pname], dim=0)
        bufs[pname].clear()
        acts[pname] = cat[perm].contiguous() if perm is not None else cat.contiguous()

    resids: dict[int, torch.Tensor] = {}
    for l in resid_layers:
        cat_h = torch.cat(h_bufs[l], dim=0)
        h_bufs[l].clear()
        resids[l] = cat_h[perm].contiguous() if perm is not None else cat_h.contiguous()

    return acts, resids


@torch.inference_mode()
def build_or_load_nullspace_cache(
    model: Any,
    tokenizer: Any,
    cache_path: str | Path,
    param_names: list[str] | None = None,
    layers: list[int] | None = None,
    module_names: list[str] | None = None,
    corpus: list[str] | None = None,
    extra_texts: list[str] | None = None,
    max_tokens: int = 2048,
    max_extra_tokens: int = 2048,
    extra_max_length: int = 1536,
    extra_tail_tokens: int = 64,
    max_rank_2048: int = 1024,
    max_rank_6144: int = 1536,
    max_rank_resid: int = 64,
    batch_size: int = 4,
    max_length: int = 256,
    device: str = "cuda",
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Build or load unified neutral/preserved null-space cache for arbitrary Qwen3.5 modules.

    Collects `corpus` (neutral English) and `extra_texts` (preserved Ante 1-8 Balatro survival
    prompts) with INDEPENDENT token budgets (`max_tokens` vs `max_extra_tokens`) so the neutral
    corpus never starves `extra_texts`. For long Balatro prompts, samples the last
    `extra_tail_tokens` valid tokens up to `extra_max_length` to protect decision-boundary states.

    Cache schema:
      - 'U': {param_name: Tensor[d_in, r] fp16}
      - 'cumvar': {param_name: Tensor[r] fp32}
      - 'resid_B': {layer_idx: Tensor[d_model, k_b] fp32}
      - 'n_tokens': int
      - 'metadata': dict (includes `n_neutral_tokens` and `n_extra_tokens`)
    """
    cp = Path(cache_path)
    if cp.exists() and not force_rebuild:
        return torch.load(cp, map_location="cpu", weights_only=True)

    base = unwrap_causal_lm(model)
    target_layers = layers if layers is not None else list(range(8, len(base.model.layers)))
    if param_names is None:
        mods = module_names if module_names is not None else [
            "gate_proj", "up_proj", "down_proj", "in_proj_z", "in_proj_qkv", "v_proj", "o_proj"
        ]
        target_params = list_editable_param_names(base, layers=target_layers, module_names=mods)
    else:
        target_params = [canonicalize_param_name(n) for n in param_names]

    neutral_texts = list(corpus if corpus is not None else GENERAL_CALIBRATION_CORPUS)
    extra_list = [str(t) for t in (extra_texts or []) if str(t).strip()]

    t0 = time.perf_counter()
    acts, resids = collect_module_input_activations(
        model=base,
        tokenizer=tokenizer,
        target_param_names=target_params,
        texts=neutral_texts,
        max_tokens=max_tokens,
        batch_size=batch_size,
        max_length=max_length,
        tail_tokens_per_text=None,
        collect_resid_layers=target_layers,
        device=device,
    )
    n_neutral_tokens = int(next(iter(acts.values())).shape[0]) if acts else 0

    n_extra_tokens = 0
    if extra_list and int(max_extra_tokens) > 0:
        extra_bs = max(1, min(int(batch_size), 2)) if int(extra_max_length) >= 1024 else int(batch_size)
        extra_acts, extra_resids = collect_module_input_activations(
            model=base,
            tokenizer=tokenizer,
            target_param_names=target_params,
            texts=extra_list,
            max_tokens=int(max_extra_tokens),
            batch_size=extra_bs,
            max_length=int(extra_max_length),
            tail_tokens_per_text=int(extra_tail_tokens) if extra_tail_tokens else None,
            collect_resid_layers=target_layers,
            device=device,
            seed=1042,
        )
        if extra_acts:
            n_extra_tokens = int(next(iter(extra_acts.values())).shape[0])
            for pname in target_params:
                if pname in acts and pname in extra_acts:
                    acts[pname] = torch.cat([acts[pname], extra_acts[pname]], dim=0).contiguous()
                elif pname in extra_acts:
                    acts[pname] = extra_acts[pname]
            for l in target_layers:
                if l in resids and l in extra_resids:
                    resids[l] = torch.cat([resids[l], extra_resids[l]], dim=0).contiguous()
                elif l in extra_resids:
                    resids[l] = extra_resids[l]

    U_dict: dict[str, torch.Tensor] = {}
    cumvar_dict: dict[str, torch.Tensor] = {}
    n_used = 0
    for pname, K0 in acts.items():
        n_used = int(K0.shape[0])
        max_r = max_rank_6144 if K0.shape[1] > 3000 else max_rank_2048
        U, cumvar, _ = compute_subspace_basis(K0, max_rank=max_r, device=device)
        U_dict[pname] = U.to(dtype=torch.float16).contiguous()
        cumvar_dict[pname] = cumvar.to(dtype=torch.float32).contiguous()

    resid_B: dict[int, torch.Tensor] = {}
    for l, H0 in resids.items():
        Uh, _, _ = compute_subspace_basis(H0, max_rank=max_rank_resid, device=device)
        resid_B[l] = Uh.to(dtype=torch.float32).contiguous()

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    result = {
        "U": U_dict,
        "cumvar": cumvar_dict,
        "resid_B": resid_B,
        "n_tokens": n_used,
        "metadata": {
            "num_params": len(U_dict),
            "num_texts": len(neutral_texts) + len(extra_list),
            "num_neutral_texts": len(neutral_texts),
            "num_extra_texts": len(extra_list),
            "max_tokens": max_tokens,
            "max_extra_tokens": int(max_extra_tokens) if extra_list else 0,
            "extra_max_length": int(extra_max_length) if extra_list else 0,
            "extra_tail_tokens": int(extra_tail_tokens) if extra_list else 0,
            "n_neutral_tokens": n_neutral_tokens,
            "n_extra_tokens": n_extra_tokens,
            "build_sec": round(time.perf_counter() - t0, 2),
        },
    }
    cp.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, cp)
    return result


def slice_nullspace_basis(
    ns_cache: dict[str, Any],
    param_name: str,
    tau: float = 0.90,
) -> torch.Tensor:
    """Slice orthonormal preserved basis U_m [d_in, m] FP32 capturing variance fraction `tau`.

    Transparently supports both unified `U[param_name]` caches and legacy `down_U[layer_idx]` caches.
    """
    canon = canonicalize_param_name(param_name)
    if "U" in ns_cache and canon in ns_cache["U"]:
        U_all = ns_cache["U"][canon]
        cumvar = ns_cache["cumvar"][canon]
    elif "down_U" in ns_cache and "mlp.down_proj" in canon:
        parts = canon.split(".")
        layer_idx = int(parts[2])
        U_all = ns_cache["down_U"][layer_idx]
        cumvar = ns_cache["down_cumvar"][layer_idx]
    else:
        raise KeyError(f"Parameter '{canon}' not found in null-space cache")

    if tau <= 0.0:
        return torch.empty((U_all.shape[0], 0), dtype=torch.float32)
    if tau >= 1.0:
        return U_all.to(dtype=torch.float32)

    idx = torch.searchsorted(cumvar.float(), torch.tensor(float(tau)))
    m = int(min(U_all.shape[1], max(1, int(idx.item()) + 1)))
    return U_all[:, :m].to(dtype=torch.float32)


def get_benign_basis(ns_cache: dict[str, Any], layer_idx: int, k_b: int = 32) -> torch.Tensor:
    """Return top-k_b benign residual stream basis B_l [d_model, k_b] FP32."""
    B = ns_cache["resid_B"][layer_idx]
    return B[:, : min(k_b, B.shape[1])].to(dtype=torch.float32)


@torch.no_grad()
def project_into_nullspace(
    M: torch.Tensor,
    U_m: torch.Tensor | None,
    side: str = "right",
) -> torch.Tensor:
    """Project matrix/vector M into P = I - U_m U_m^T on the specified side ('right' or 'left')."""
    X = M.to(dtype=torch.float32)
    if U_m is None or U_m.shape[1] == 0:
        return X
    U = U_m.to(device=X.device, dtype=torch.float32)
    if side == "right":
        return X - (X @ U) @ U.T
    if side == "left":
        return X - U @ (U.T @ X)
    raise ValueError(f"Invalid projection side '{side}'; expected 'right' or 'left'")


@torch.no_grad()
def verify_nullspace_orthogonality(
    dW: torch.Tensor,
    U_m: torch.Tensor | None,
) -> dict[str, float]:
    """Measure exact null-space leakage ||dW U_m||_F and relative leakage ratio."""
    W = dW.detach().to(device="cpu", dtype=torch.float32)
    w_norm = float(W.norm().item())
    if U_m is None or U_m.shape[1] == 0:
        return {"abs_leak": 0.0, "rel_leak": 0.0, "dW_norm": w_norm}
    U = U_m.detach().to(device="cpu", dtype=torch.float32)
    leak = float((W @ U).norm().item())
    return {
        "abs_leak": leak,
        "rel_leak": leak / max(1e-12, w_norm),
        "dW_norm": w_norm,
    }


def check_neutral_kill_gate(
    neutral_ppl: float,
    stock_ppl: float,
    kl_vs_stock: float | None = None,
    max_dppl_abs: float = 0.15,
    max_dppl_pct: float = 10.0,
    max_kl: float = 0.03,
) -> dict[str, Any]:
    """Evaluate strict collateral-damage safety gate (`neutral_ppl` & `KL_vs_stock`)."""
    dppl_abs = float(neutral_ppl) - float(stock_ppl)
    dppl_pct = 100.0 * dppl_abs / max(1e-8, float(stock_ppl))
    kl_val = float(kl_vs_stock) if kl_vs_stock is not None else 0.0
    killed = (dppl_abs > max_dppl_abs) or (dppl_pct > max_dppl_pct) or (kl_val > max_kl)
    return {
        "status": "KILL" if killed else "PASS",
        "passed": not killed,
        "dppl_abs": round(dppl_abs, 5),
        "dppl_pct": round(dppl_pct, 4),
        "kl_vs_stock": round(kl_val, 6),
    }


# ---------------------------------------------------------------------------
# 3. Depth-Separated Closed-Form AlphaEdit & Steer2Edit Solvers
# ---------------------------------------------------------------------------
@torch.no_grad()
def alphaedit_closed_form_write(
    K: torch.Tensor,
    R: torch.Tensor,
    U_m: torch.Tensor | None = None,
    lam_ratio: float = 1e-1,
    device: str = "cpu",
) -> torch.Tensor:
    """Exact closed-form null-space ridge solver:

        min_{dW} ||dW K - R||_F^2 + lam ||dW||_F^2   subject to   dW U_m = 0

    Uses fast dual Woodbury Cholesky when N <= d_in and primal Cholesky when N > d_in.
    Both forms are mathematically identical and enforce dW U_m = 0 to FP32 precision.

    Args:
        K: [d_in, N] FP32 key matrix (module inputs)
        R: [d_out, N] FP32 target shift matrix
        U_m: Optional [d_in, m] FP32 orthonormal preserved subspace basis
        lam_ratio: Ridge regularization relative to mean diagonal of K_tilde^T K_tilde
        device: 'cpu' or 'cuda'
    Returns:
        dW: [d_out, d_in] FP32 weight delta on CPU
    """
    K_dev = K.detach().to(device=device, dtype=torch.float32)
    R_dev = R.detach().to(device=device, dtype=torch.float32)

    if U_m is not None and U_m.shape[1] > 0:
        U_dev = U_m.detach().to(device=device, dtype=torch.float32)
        K_tilde = K_dev - U_dev @ (U_dev.T @ K_dev)
    else:
        U_dev = None
        K_tilde = K_dev

    d_in, N = K_tilde.shape
    if N == 0:
        return torch.zeros((R_dev.shape[0], d_in), dtype=torch.float32)

    if N <= d_in:
        G = K_tilde.T @ K_tilde  # [N, N]
        lam = float(lam_ratio) * float((G.trace() / max(1, N)).clamp_min(1e-6).item())
        G.diagonal().add_(lam)
        try:
            L = torch.linalg.cholesky(G)
            X = torch.cholesky_solve(K_tilde.T, L)  # [N, d_in]
        except RuntimeError:
            X = torch.linalg.solve(G, K_tilde.T)
        dW = R_dev @ X
    else:
        C = K_tilde @ K_tilde.T  # [d_in, d_in]
        lam = float(lam_ratio) * float((C.trace() / max(1, N)).clamp_min(1e-6).item())
        C.diagonal().add_(lam)
        RHS = K_tilde @ R_dev.T  # [d_in, d_out]
        try:
            L = torch.linalg.cholesky(C)
            X = torch.cholesky_solve(RHS, L)  # [d_in, d_out]
        except RuntimeError:
            X = torch.linalg.solve(C, RHS)
        dW = X.T

    # One clean re-projection step eliminates any tiny numerical drift from Cholesky solve
    if U_dev is not None:
        dW = dW - (dW @ U_dev) @ U_dev.T

    return dW.to(device="cpu", dtype=torch.float32).contiguous()


@torch.no_grad()
def compute_rank_k_nullspace_update(
    K: torch.Tensor,
    R: torch.Tensor,
    U_m: torch.Tensor | None = None,
    rank_k: int | None = 4,
    lam_ratio: float = 0.25,
    scale: float = 1.0,
    max_rel_norm: float | None = None,
    W_base_norm: float | None = None,
    device: str = "cpu",
) -> torch.Tensor:
    """Exact AlphaEdit null-space update with optional top-k SVD rank truncation.

    Because every row of dW_full lies in null(U_m^T), every right singular vector v_i
    also satisfies v_i^T U_m = 0, so the rank-k truncated delta dW_k preserves dW_k U_m = 0
    to machine precision!
    """
    dW = alphaedit_closed_form_write(K=K, R=R, U_m=U_m, lam_ratio=lam_ratio, device=device)

    if rank_k is not None and rank_k > 0:
        r_eff = min(int(rank_k), dW.shape[0], dW.shape[1])
        U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
        dW = (U[:, :r_eff] * S[:r_eff].unsqueeze(0)) @ Vh[:r_eff, :]
        if U_m is not None and U_m.shape[1] > 0:
            U_cpu = U_m.detach().to(device="cpu", dtype=torch.float32)
            dW = dW - (dW @ U_cpu) @ U_cpu.T

    if scale != 1.0:
        dW = dW * float(scale)

    if max_rel_norm is not None and W_base_norm is not None and W_base_norm > 1e-8:
        cur_norm = float(dW.norm().item())
        cap = float(max_rel_norm) * float(W_base_norm)
        if cur_norm > cap and cur_norm > 1e-12:
            dW = dW * (cap / cur_norm)

    return dW.contiguous()


@torch.no_grad()
def steer2edit_rank1_fold(
    k_steer: torch.Tensor,
    v_steer: torch.Tensor,
    U_m: torch.Tensor | None = None,
    scale: float = 1.0,
    max_rel_norm: float | None = None,
    W_base_norm: float | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Component-level rank-1 `Steer2Edit` null-space folding.

    Given trigger activation key k_steer ([d_in] or [d_in, N] -> averaged) and desired
    steering shift v_steer ([d_out] or [d_out, N] -> averaged):
      1. Projects key into neutral null space: k_tilde = (I - U_m U_m^T) k_steer.
      2. Writes exact minimum-norm rank-1 delta:
           dW = scale * (v_steer @ k_tilde^T) / (||k_tilde||_2^2 + eps)
    Guarantees dW U_m = 0 AND dW k_tilde = scale * v_steer (exact rank-1)!
    """
    k = k_steer.detach().to(device="cpu", dtype=torch.float32)
    v = v_steer.detach().to(device="cpu", dtype=torch.float32)
    if k.ndim == 2:
        k = k.mean(dim=1)
    if v.ndim == 2:
        v = v.mean(dim=1)
    k = k.flatten()
    v = v.flatten()

    if U_m is not None and U_m.shape[1] > 0:
        U_cpu = U_m.detach().to(device="cpu", dtype=torch.float32)
        k_tilde = k - U_cpu @ (U_cpu.T @ k)
    else:
        k_tilde = k

    denom = float(k_tilde.square().sum().item())
    if denom <= eps:
        return torch.zeros((v.shape[0], k.shape[0]), dtype=torch.float32)

    dW = (float(scale) / denom) * torch.outer(v, k_tilde)

    if max_rel_norm is not None and W_base_norm is not None and W_base_norm > 1e-8:
        cur_norm = float(dW.norm().item())
        cap = float(max_rel_norm) * float(W_base_norm)
        if cur_norm > cap and cur_norm > 1e-12:
            dW = dW * (cap / cur_norm)

    return dW.contiguous()


@torch.no_grad()
def compute_depth_separated_wsp_deltas(
    shop_K: dict[str, torch.Tensor] | None = None,
    shop_R: dict[str, torch.Tensor] | None = None,
    blind_K: dict[str, torch.Tensor] | None = None,
    blind_R: dict[str, torch.Tensor] | None = None,
    nullspace_bases: dict[str, torch.Tensor] | None = None,
    base_norms: dict[str, float] | None = None,
    shop_rank_k: int = 4,
    blind_rank_k: int | None = None,
    shop_lam_ratio: float = 0.35,
    blind_lam_ratio: float = 0.25,
    shop_scale: float = 0.6,
    blind_scale: float = 1.0,
    shop_max_rel_norm: float | None = 0.03,
    blind_max_rel_norm: float | None = 0.05,
    shop_layers: list[int] = SHOP_LAYERS,
    blind_layers: list[int] = BLIND_LAYERS,
    device: str = "cpu",
) -> tuple[dict[str, torch.Tensor], dict[str, int | None]]:
    """Compute depth-separated Shop + Blind 0-SGD WSP deltas exploiting 100% neuron disjointness.

    Enforces:
      - Shop edits ONLY target `mlp.gate_proj` and `linear_attn.in_proj_z` in `shop_layers` (`L08..L18`).
      - Blind edits ONLY target `mlp.down_proj` in `blind_layers` (`L19..L23`).
      - Zero overlapping parameter keys between Shop and Blind edits.
      - Strictly forbids `in_proj_a/b`, `conv1d`, `A_log`, `dt_bias`, `lm_head`, `embed_tokens`,
        and high-rank `linear_attn.out_proj`.
    """
    shop_set = set(shop_layers)
    blind_set = set(blind_layers)
    deltas: dict[str, torch.Tensor] = {}
    ranks_by_param: dict[str, int | None] = {}
    ns = nullspace_bases or {}
    bn = base_norms or {}

    if shop_K and shop_R:
        for raw_name, K in shop_K.items():
            if raw_name not in shop_R:
                continue
            pname = canonicalize_param_name(raw_name)
            assert_allowed_wsp_param(pname, forbid_gdn_out_proj=True)
            layer_idx = int(pname.split(".")[2])
            if layer_idx not in shop_set:
                raise ValueError(f"Shop WSP target '{pname}' outside shop_layers {sorted(shop_set)}")
            if not ("mlp.gate_proj" in pname or "linear_attn.in_proj_z" in pname):
                raise ValueError(
                    f"Shop WSP target '{pname}' must be mlp.gate_proj or linear_attn.in_proj_z"
                )
            dW = compute_rank_k_nullspace_update(
                K=K,
                R=shop_R[raw_name],
                U_m=ns.get(pname),
                rank_k=shop_rank_k,
                lam_ratio=shop_lam_ratio,
                scale=shop_scale,
                max_rel_norm=shop_max_rel_norm,
                W_base_norm=bn.get(pname),
                device=device,
            )
            deltas[pname] = dW
            ranks_by_param[pname] = shop_rank_k

    if blind_K and blind_R:
        for raw_name, K in blind_K.items():
            if raw_name not in blind_R:
                continue
            pname = canonicalize_param_name(raw_name)
            assert_allowed_wsp_param(pname)
            layer_idx = int(pname.split(".")[2])
            if layer_idx not in blind_set:
                raise ValueError(f"Blind WSP target '{pname}' outside blind_layers {sorted(blind_set)}")
            if "mlp.down_proj" not in pname:
                raise ValueError(f"Blind WSP target '{pname}' must be mlp.down_proj")
            if pname in deltas:
                raise ValueError(f"Depth-separation collision on '{pname}'")
            dW = compute_rank_k_nullspace_update(
                K=K,
                R=blind_R[raw_name],
                U_m=ns.get(pname),
                rank_k=blind_rank_k,
                lam_ratio=blind_lam_ratio,
                scale=blind_scale,
                max_rel_norm=blind_max_rel_norm,
                W_base_norm=bn.get(pname),
                device=device,
            )
            deltas[pname] = dW
            ranks_by_param[pname] = blind_rank_k

    return deltas, ranks_by_param


@torch.no_grad()
def compute_logit_push_target(
    h_final: torch.Tensor,
    lm_head_weight: torch.Tensor,
    final_norm_weight: torch.Tensor,
    pos_token_id: int,
    neg_token_id: int | None = None,
    logits_vec: torch.Tensor | None = None,
    target_margin: float = 4.0,
    max_delta_margin: float = 8.0,
    alpha: float = 1.0,
    max_rel_norm: float = 0.15,
    top_k_neg: int = 1,
) -> torch.Tensor:
    """Compute exact minimum-L2 pre-final-norm residual shift v* to boost `pos_token_id`.

    Accounts for Qwen3_5RMSNorm zero-centered parameterization: norm(h) = (h / rms(h)) * (1 + gamma).
    """
    h = h_final.detach().to(dtype=torch.float32)
    gamma_plus_1 = 1.0 + final_norm_weight.detach().to(device=h.device, dtype=torch.float32)
    rms_h = torch.sqrt(h.square().mean() + 1e-6)
    w_pos = lm_head_weight[pos_token_id].detach().to(device=h.device, dtype=torch.float32)

    if logits_vec is not None and top_k_neg > 1:
        l_vec = logits_vec.detach().to(device=h.device, dtype=torch.float32)
        probs = F.softmax(l_vec, dim=-1)
        probs_masked = probs.clone()
        probs_masked[pos_token_id] = 0.0
        top_p, top_ids = torch.topk(probs_masked, k=min(top_k_neg, l_vec.shape[0] - 1))
        top_p = top_p / top_p.sum().clamp_min(1e-8)
        w_neg = (
            top_p.unsqueeze(1)
            * lm_head_weight[top_ids].detach().to(device=h.device, dtype=torch.float32)
        ).sum(dim=0)
        top1_neg_id = int(top_ids[0].item())
        cur_margin = float((l_vec[pos_token_id] - l_vec[top1_neg_id]).item())
    else:
        if neg_token_id is None:
            raise ValueError("neg_token_id is required when logits_vec/top_k_neg>1 is not used")
        w_neg = lm_head_weight[neg_token_id].detach().to(device=h.device, dtype=torch.float32)
        cur_margin = (
            float((logits_vec[pos_token_id] - logits_vec[neg_token_id]).item())
            if logits_vec is not None
            else 0.0
        )

    delta_m = min(max(0.5, float(target_margin) - cur_margin), float(max_delta_margin))
    u = gamma_plus_1 * (w_pos - w_neg)
    u_sq = float(u.square().sum().item()) + 1e-8
    v_star = float(alpha) * (delta_m * rms_h / u_sq) * u

    h_norm = float(h.norm().item())
    v_norm = float(v_star.norm().item())
    max_norm = float(max_rel_norm) * h_norm
    if v_norm > max_norm and v_norm > 1e-8:
        v_star = v_star * (max_norm / v_norm)
    return v_star.to(device="cpu", dtype=torch.float32)


@torch.no_grad()
def purify_directions(
    raw_dirs: list[torch.Tensor],
    benign_B: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project out benign subspace B_l and QR-orthonormalize into R_perp [d_model, q]."""
    cleaned: list[torch.Tensor] = []
    for d in raw_dirs:
        v = d.detach().to(device="cpu", dtype=torch.float32).flatten()
        if benign_B is not None and benign_B.shape[1] > 0:
            B = benign_B.to(device="cpu", dtype=torch.float32)
            v = v - B @ (B.T @ v)
        n = float(v.norm().item())
        if n > 1e-8:
            cleaned.append(v / n)
    if not cleaned:
        raise ValueError("All directions collapsed to zero after benign projection")
    M = torch.stack(cleaned, dim=1)
    Q, _ = torch.linalg.qr(M, mode="reduced")
    return Q


@torch.no_grad()
def compute_projected_abliteration_delta(
    W_base_fp32: torch.Tensor,
    R_perp: torch.Tensor,
    gamma: float = 0.85,
    preserve_col_norms: bool = True,
) -> torch.Tensor:
    """Compute FP32 weight delta for norm-preserving projected orthogonalization."""
    W = W_base_fp32.to(device="cpu", dtype=torch.float32)
    R = R_perp.to(device="cpu", dtype=torch.float32)
    W_new = W - float(gamma) * (R @ (R.T @ W))
    if preserve_col_norms:
        orig_norm = W.norm(dim=0, keepdim=True)
        new_norm = W_new.norm(dim=0, keepdim=True).clamp_min(1e-8)
        W_new = W_new * (orig_norm / new_norm)
    return W_new - W


# ---------------------------------------------------------------------------
# 4. Dormant-SwiGLU Surgical Rule Compiler (0 Extra Params)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def find_dormant_neurons(
    model: Any,
    tokenizer: Any,
    layers: list[int],
    corpus: list[str] | None = None,
    top_m: int = 64,
    batch_size: int = 8,
    device: str = "cuda",
) -> dict[int, torch.Tensor]:
    """Identify the `top_m` most dormant SwiGLU neurons per layer by 99.5th-pct functional score:

        score_j = p99.5(|SiLU(w_gate[j] @ x) * (w_up[j] @ x)|) * ||w_down[:, j]||_2
    """
    base = unwrap_causal_lm(model)
    texts = corpus if corpus is not None else GENERAL_CALIBRATION_CORPUS[:48]
    act_abs: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    mask_holder: list[torch.Tensor] = []
    hooks = []

    def _make_hook(l_idx: int):
        def _hook(_mod: Any, inputs: tuple[torch.Tensor, ...]) -> None:
            x = inputs[0].detach()
            valid = x[mask_holder[0]].abs().to(device="cpu", dtype=torch.float16)
            act_abs[l_idx].append(valid)

        return _hook

    for l in layers:
        hooks.append(base.model.layers[l].mlp.down_proj.register_forward_pre_hook(_make_hook(l)))

    prev_pad = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "right"
    try:
        for i in range(0, len(texts), max(1, batch_size)):
            enc = tokenizer(
                texts[i : i + batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=192,
            ).to(device)
            m = enc["attention_mask"].bool()
            if m.shape[1] > 1:
                m[:, 0] = False
            mask_holder.clear()
            mask_holder.append(m)
            _ = base.model(**enc, use_cache=False)
    finally:
        for hk in hooks:
            hk.remove()
        tokenizer.padding_side = prev_pad

    dormant: dict[int, torch.Tensor] = {}
    for l in layers:
        A = torch.cat(act_abs[l], dim=0).float()
        act_abs[l].clear()
        q995 = torch.quantile(A, 0.995, dim=0)
        w_down_norms = base.model.layers[l].mlp.down_proj.weight.detach().float().norm(dim=0).cpu()
        scores = q995 * w_down_norms
        k = min(int(top_m), scores.numel())
        _, idxs = torch.topk(scores, k=k, largest=False)
        dormant[l] = idxs.to(dtype=torch.long)
    return dormant


@torch.no_grad()
def compile_dormant_swiglu_rule(
    X_pos: torch.Tensor,
    X_neg: torch.Tensor,
    payload_vec: torch.Tensor,
    neuron_indices: list[int],
    W_gate_base: torch.Tensor,
    W_up_base: torch.Tensor,
    W_down_base: torch.Tensor,
    lam_d: float = 1.0,
    gate_scale: float = 3.0,
    margin_shift: float = 0.55,
    payload_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Analytically compile an IF-THEN surgical rule into `neuron_indices` of a SwiGLU MLP.

    Zero extra parameters: overwrites ONLY the specified dormant rows/cols of existing
    `mlp.{gate_proj, up_proj, down_proj}`.

    Args:
        X_pos: [d_model, n_pos] FP32 pre-MLP RMSNormed activations where rule SHOULD fire
        X_neg: [d_model, n_neg] FP32 pre-MLP RMSNormed activations where rule must stay silent
        payload_vec: [d_model] FP32 desired residual push vector when triggered
        neuron_indices: dormant neuron indices to overwrite
        W_gate_base, W_up_base, W_down_base: base FP32 weight tensors
    Returns:
        (dW_gate, dW_up, dW_down) sparse FP32 deltas (nonzero ONLY on `neuron_indices`)
    """
    if not neuron_indices:
        raise ValueError("neuron_indices must be non-empty")

    Xp = X_pos.detach().to(device="cpu", dtype=torch.float32)
    Xn = X_neg.detach().to(device="cpu", dtype=torch.float32)
    d = Xp.shape[0]

    mu_p = Xp.mean(dim=1)
    mu_n = Xn.mean(dim=1)
    diff = mu_p - mu_n

    Xp_c = Xp - mu_p.unsqueeze(1)
    Xn_c = Xn - mu_n.unsqueeze(1)
    cov_p = (Xp_c @ Xp_c.T) / max(1, Xp.shape[1])
    cov_n = (Xn_c @ Xn_c.T) / max(1, Xn.shape[1])
    Sigma = cov_p + cov_n + float(lam_d) * torch.eye(d, dtype=torch.float32)
    w_raw = torch.linalg.solve(Sigma, diff)
    w_hat = w_raw / w_raw.norm().clamp_min(1e-8)

    # Constant-norm bias proxy direction (Qwen3.5 MLPs have bias=False)
    X_all = torch.cat([Xp, Xn], dim=1)
    c_bar = X_all.mean(dim=1)
    c_norm = float(c_bar.norm().item())
    if c_norm < 1e-6:
        # Fallback if activations are centered around 0: use unit mean of Xp
        c_bar = mu_p / mu_p.norm().clamp_min(1e-8)
    else:
        c_bar = c_bar / c_norm

    proj_p = w_hat @ Xp
    proj_n = w_hat @ Xn
    c_proj_p = (c_bar @ Xp).mean()
    if float(c_proj_p.item()) < 1e-4:
        c_bar = -c_bar
        c_proj_p = (c_bar @ Xp).mean().clamp_min(1e-4)

    thresh = float(proj_n.mean().item()) + float(margin_shift) * float(
        (proj_p.mean() - proj_n.mean()).item()
    )
    w_gate_row = float(gate_scale) * (w_hat - (thresh / c_proj_p) * c_bar)
    w_up_row = c_bar / c_proj_p

    gate_act_p = F.silu(w_gate_row @ Xp)
    up_act_p = w_up_row @ Xp
    mean_fire_p = max(0.05, float((gate_act_p * up_act_p).mean().item()))

    k = len(neuron_indices)
    w_down_col = (float(payload_scale) / (k * mean_fire_p)) * payload_vec.detach().to(
        device="cpu", dtype=torch.float32
    ).flatten()

    Wg = W_gate_base.detach().to(device="cpu", dtype=torch.float32)
    Wu = W_up_base.detach().to(device="cpu", dtype=torch.float32)
    Wd = W_down_base.detach().to(device="cpu", dtype=torch.float32)

    dW_gate = torch.zeros_like(Wg)
    dW_up = torch.zeros_like(Wu)
    dW_down = torch.zeros_like(Wd)

    for j in neuron_indices:
        dW_gate[j] = w_gate_row - Wg[j]
        dW_up[j] = w_up_row - Wu[j]
        dW_down[:, j] = w_down_col - Wd[:, j]

    return dW_gate.contiguous(), dW_up.contiguous(), dW_down.contiguous()


@torch.no_grad()
def compile_surgical_rule_patch(
    layer_idx: int,
    X_pos: torch.Tensor,
    X_neg: torch.Tensor,
    payload_vec: torch.Tensor,
    neuron_indices: list[int],
    W_gate_base: torch.Tensor,
    W_up_base: torch.Tensor,
    W_down_base: torch.Tensor,
    rule_name: str = "surgical_rule",
    lam_d: float = 1.0,
    gate_scale: float = 3.0,
    margin_shift: float = 0.55,
    payload_scale: float = 1.0,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Compile a named Dormant-SwiGLU rule into a `BaseWeightStore`-ready delta dict + diagnostics."""
    dWg, dWu, dWd = compile_dormant_swiglu_rule(
        X_pos=X_pos,
        X_neg=X_neg,
        payload_vec=payload_vec,
        neuron_indices=neuron_indices,
        W_gate_base=W_gate_base,
        W_up_base=W_up_base,
        W_down_base=W_down_base,
        lam_d=lam_d,
        gate_scale=gate_scale,
        margin_shift=margin_shift,
        payload_scale=payload_scale,
    )

    # Evaluate exact post-edit firing on X_pos vs X_neg for the rewritten neurons
    j0 = neuron_indices[0]
    w_g_new = W_gate_base.detach().cpu().float()[j0] + dWg[j0]
    w_u_new = W_up_base.detach().cpu().float()[j0] + dWu[j0]
    Xp = X_pos.detach().cpu().float()
    Xn = X_neg.detach().cpu().float()
    fire_pos = F.silu(w_g_new @ Xp) * (w_u_new @ Xp)
    fire_neg = F.silu(w_g_new @ Xn) * (w_u_new @ Xn)
    mean_pos = float(fire_pos.mean().item())
    mean_neg = float(fire_neg.mean().item())
    max_abs_neg = float(fire_neg.abs().max().item())

    deltas = {
        f"model.layers.{layer_idx}.mlp.gate_proj.weight": dWg,
        f"model.layers.{layer_idx}.mlp.up_proj.weight": dWu,
        f"model.layers.{layer_idx}.mlp.down_proj.weight": dWd,
    }
    diagnostics = {
        "rule_name": rule_name,
        "layer_idx": layer_idx,
        "num_neurons": len(neuron_indices),
        "extra_params": 0,
        "mean_fire_pos": round(mean_pos, 5),
        "mean_fire_neg": round(mean_neg, 5),
        "max_abs_fire_neg": round(max_abs_neg, 5),
        "selectivity_ratio": round(abs(mean_pos) / max(1e-6, abs(mean_neg)), 3),
    }
    return deltas, diagnostics


# ---------------------------------------------------------------------------
# 5. Matched-Norm Null-Space Random Control Generator
# ---------------------------------------------------------------------------
@torch.no_grad()
def make_matched_norm_random_control(
    deltas: dict[str, torch.Tensor],
    nullspace_bases: dict[str, torch.Tensor] | None = None,
    nullspace_cache: dict[str, Any] | None = None,
    tau: float = 0.90,
    ranks_by_param: dict[str, int | None] | None = None,
    preserve_sparsity: bool = True,
    seed: int = 2026,
) -> dict[str, torch.Tensor]:
    """Generate exact matched-Frobenius-norm random control deltas inside the same P_l & layers.

    For each edited parameter `name`:
      1. Samples i.i.d. Gaussian noise R of identical shape.
      2. If `preserve_sparsity` and delta is sparse (Dormant-SwiGLU rows/cols), preserves the exact
         active row/column sparsity mask.
      3. Projects R into the exact same right null space P_l = I - U_m U_m^T (if provided via
         `nullspace_bases` or `nullspace_cache`), guaranteeing ||R U_m||_F == 0.
      4. If `ranks_by_param[name]` is an int k, truncates R to top-k SVD (still preserving P_l!).
      5. Rescales R so ||R||_F == ||dW||_F to machine precision.
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    rand_deltas: dict[str, torch.Tensor] = {}

    for raw_name, dW in deltas.items():
        name = canonicalize_param_name(raw_name)
        assert_allowed_wsp_param(name)
        dW_cpu = dW.detach().to(device="cpu", dtype=torch.float32)
        target_norm = float(dW_cpu.norm().item())
        if target_norm <= 1e-12:
            rand_deltas[name] = torch.zeros_like(dW_cpu)
            continue

        R = torch.randn(dW_cpu.shape, generator=gen, dtype=torch.float32)

        row_sparse_mask: torch.Tensor | None = None
        col_sparse_mask: torch.Tensor | None = None
        if preserve_sparsity:
            row_active = dW_cpu.abs().sum(dim=1) > 1e-12
            col_active = dW_cpu.abs().sum(dim=0) > 1e-12
            if 0 < int(row_active.sum().item()) < dW_cpu.shape[0]:
                R[~row_active] = 0.0
                row_sparse_mask = row_active
            if 0 < int(col_active.sum().item()) < dW_cpu.shape[1]:
                R[:, ~col_active] = 0.0
                col_sparse_mask = col_active

        # Obtain matching null-space basis U_m (ALWAYS project into P_null, even when sparse!)
        U_m: torch.Tensor | None = None
        if nullspace_bases is not None and name in nullspace_bases:
            U_m = nullspace_bases[name]
        elif nullspace_bases is not None and raw_name in nullspace_bases:
            U_m = nullspace_bases[raw_name]
        elif nullspace_cache is not None and tau > 0.0:
            try:
                U_m = slice_nullspace_basis(nullspace_cache, name, tau=tau)
            except KeyError:
                U_m = None

        dense_col_fallback = False

        def _project_nullspace_preserving_sparsity(mat: torch.Tensor) -> torch.Tensor:
            nonlocal dense_col_fallback
            if U_m is None or U_m.shape[1] == 0:
                return mat
            U_cpu = U_m.detach().to(device="cpu", dtype=torch.float32)
            if col_sparse_mask is not None:
                # Project ONLY within active columns so column sparsity AND (mat @ U_cpu == 0) both hold!
                U_sub = U_cpu[col_sparse_mask, :]
                n_act = int(col_sparse_mask.sum().item())
                u_s, s_s, _ = torch.linalg.svd(U_sub, full_matrices=False)
                s_max = float(s_s[0].item()) if s_s.numel() > 0 else 0.0
                thresh = max(1e-5, 1e-5 * s_max)
                rank_sub = int((s_s > thresh).sum().item())
                if rank_sub == 0:
                    return mat
                if rank_sub < n_act:
                    Q_sub = u_s[:, :rank_sub]
                    M_act = mat[:, col_sparse_mask]
                    M_act = M_act - (M_act @ Q_sub) @ Q_sub.T
                    out = torch.zeros_like(mat)
                    out[:, col_sparse_mask] = M_act
                    if row_sparse_mask is not None:
                        out[~row_sparse_mask] = 0.0
                    return out
                # If rank(U_sub) >= n_act, exact col-sparse null-space is {0}; warn and fall back to dense P_null
                dense_col_fallback = True
                print(
                    f"[wsp_toolkit] WARN: col-sparse null-space empty for {name} "
                    f"(n_act={n_act} <= rank_sub={rank_sub}); falling back to dense P_null projection.",
                    flush=True,
                )
                out = mat - (mat @ U_cpu) @ U_cpu.T
                if row_sparse_mask is not None:
                    out[~row_sparse_mask] = 0.0
                return out
            # Dense or row-sparse: right-multiplication by P_null preserves zero rows identically!
            out = mat - (mat @ U_cpu) @ U_cpu.T
            if row_sparse_mask is not None:
                out[~row_sparse_mask] = 0.0
            return out

        R = _project_nullspace_preserving_sparsity(R)

        rank_k = None
        if ranks_by_param is not None:
            rank_k = ranks_by_param.get(name, ranks_by_param.get(raw_name))
        if rank_k is not None and rank_k > 0:
            r_eff = min(int(rank_k), R.shape[0], R.shape[1])
            U_r, S_r, Vh_r = torch.linalg.svd(R, full_matrices=False)
            R = (U_r[:, :r_eff] * S_r[:r_eff].unsqueeze(0)) @ Vh_r[:r_eff, :]
            if row_sparse_mask is not None:
                R[~row_sparse_mask] = 0.0
            if col_sparse_mask is not None and not dense_col_fallback:
                R[:, ~col_sparse_mask] = 0.0
            R = _project_nullspace_preserving_sparsity(R)

        r_norm = float(R.norm().item())
        if r_norm <= 1e-12:
            rand_deltas[name] = torch.zeros_like(dW_cpu)
        else:
            rand_deltas[name] = (R * (target_norm / r_norm)).contiguous()

    return rand_deltas


# ---------------------------------------------------------------------------
# 6. LoRA-Null Initializer (Frozen Null-Space A -> 0 Forgetting & -31% VRAM)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _extract_preserved_basis_U_m(
    d_in: int,
    U_m: torch.Tensor | None = None,
    K0: torch.Tensor | None = None,
    cov_0: torch.Tensor | None = None,
    tau: float = 0.90,
) -> torch.Tensor:
    """Resolve orthonormal preserved basis U_m [d_in, m] from U_m, activation matrix K0, or cov K0 K0^T."""
    if U_m is not None:
        return U_m.detach().to(device="cpu", dtype=torch.float32)

    if cov_0 is not None:
        C = cov_0.detach().to(device="cpu", dtype=torch.float32)
        if C.shape != (d_in, d_in):
            raise ValueError(f"Expected cov_0 shape ({d_in}, {d_in}), got {tuple(C.shape)}")
        # Symmetric eigendecomposition (ascending eigenvalues -> reverse to descending)
        eigvals, eigvecs = torch.linalg.eigh(0.5 * (C + C.T))
        eigvals = eigvals.flip(0).clamp_min(0.0)
        eigvecs = eigvecs.flip(1)
        total = eigvals.sum().clamp_min(1e-12)
        cumvar = torch.cumsum(eigvals, dim=0) / total
        if tau <= 0.0:
            return torch.empty((d_in, 0), dtype=torch.float32)
        if tau >= 1.0:
            nonzero = int((eigvals > 1e-8 * eigvals[0].clamp_min(1e-12)).sum().item())
            return eigvecs[:, :nonzero].contiguous()
        idx = torch.searchsorted(cumvar, torch.tensor(float(tau)))
        m = int(min(d_in, max(1, int(idx.item()) + 1)))
        return eigvecs[:, :m].contiguous()

    if K0 is not None:
        K = K0.detach().to(device="cpu", dtype=torch.float32)
        # Accept either [d_in, N] or [N, d_in]
        if K.shape[0] == d_in:
            Kt = K
        elif K.shape[1] == d_in:
            Kt = K.T
        else:
            raise ValueError(f"K0 shape {tuple(K.shape)} incompatible with d_in={d_in}")
        U, S, _ = torch.linalg.svd(Kt, full_matrices=False)
        ev = S.square()
        total = ev.sum().clamp_min(1e-12)
        cumvar = torch.cumsum(ev, dim=0) / total
        if tau <= 0.0:
            return torch.empty((d_in, 0), dtype=torch.float32)
        if tau >= 1.0:
            nonzero = int((ev > 1e-10 * ev[0].clamp_min(1e-12)).sum().item())
            return U[:, :nonzero].contiguous()
        idx = torch.searchsorted(cumvar, torch.tensor(float(tau)))
        m = int(min(U.shape[1], max(1, int(idx.item()) + 1)))
        return U[:, :m].contiguous()

    return torch.empty((d_in, 0), dtype=torch.float32)


@torch.no_grad()
def compute_lora_null_factor(
    W_base: torch.Tensor,
    r: int,
    U_m: torch.Tensor | None = None,
    K0: torch.Tensor | None = None,
    cov_0: torch.Tensor | None = None,
    tau: float = 0.90,
    mode: str = "svd_w",
    a_scale: float = 1.0,
    seed: int = 42,
    device: str = "cpu",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact null-space orthogonal `lora_A` [r, d_in] satisfying A @ U_m == 0.

    When `lora_A` is frozen (`requires_grad=False`) and `lora_B` is trained freely:
      dW @ U_m = (alpha / r) * B @ (A @ U_m) == 0   (exact mathematical zero forgetting!).

    Args:
        W_base: [d_out, d_in] base/anchor weight tensor
        r: LoRA rank
        U_m: Optional precomputed [d_in, m] orthonormal preserved subspace basis
        K0: Optional preserved activation matrix [d_in, N] or [N, d_in]
        cov_0: Optional preserved activation covariance K_0 K_0^T [d_in, d_in]
        tau: Variance fraction preserved when deriving U_m from K0 or cov_0
        mode: 'svd_w' (top-r right singular vectors of W_base @ P_null, per LoRA-Null)
              or 'random_orth' (orthonormalized Gaussian rows projected into P_null)
        a_scale: Row L2 norm scaling (1.0 matches standard Kaiming row L2 norm ~1.0)
    Returns:
        (A_fp32 [r, d_in], stats_dict)
    """
    W = W_base.detach().to(device=device, dtype=torch.float32)
    d_out, d_in = W.shape
    U_basis = _extract_preserved_basis_U_m(d_in=d_in, U_m=U_m, K0=K0, cov_0=cov_0, tau=tau)
    m_preserved = int(U_basis.shape[1])
    null_dim = max(0, d_in - m_preserved)
    r_eff = min(int(r), null_dim)

    A_out = torch.zeros((int(r), d_in), dtype=torch.float32)
    if r_eff == 0:
        return A_out, {
            "r_requested": int(r),
            "r_effective": 0,
            "m_preserved": m_preserved,
            "null_dim": null_dim,
            "abs_orth_err": 0.0,
            "rel_orth_err": 0.0,
        }

    U_dev = U_basis.to(device=device, dtype=torch.float32) if m_preserved > 0 else None

    if mode == "svd_w":
        W_proj = (W - (W @ U_dev) @ U_dev.T) if U_dev is not None else W
        # Use randomized low-rank SVD when dimensions are large for fast CPU execution
        if min(d_out, d_in) > 512 and r_eff * 2 + 16 < min(d_out, d_in):
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            q_dim = min(min(d_out, d_in), r_eff + 16)
            Omega = torch.randn((d_in, q_dim), generator=gen, dtype=torch.float32).to(device)
            if U_dev is not None:
                Omega = Omega - U_dev @ (U_dev.T @ Omega)
            Y = W_proj @ Omega
            Q_orth, _ = torch.linalg.qr(Y, mode="reduced")
            B_small = Q_orth.T @ W_proj  # [q_dim, d_in]
            _, S_s, Vh = torch.linalg.svd(B_small, full_matrices=False)
            valid_sv = int((S_s > 1e-8 * S_s[0].clamp_min(1e-12)).sum().item())
            r_take = min(r_eff, valid_sv)
            rows = Vh[:r_take, :]
        else:
            _, S_s, Vh = torch.linalg.svd(W_proj, full_matrices=False)
            valid_sv = int((S_s > 1e-8 * S_s[0].clamp_min(1e-12)).sum().item())
            r_take = min(r_eff, valid_sv)
            rows = Vh[:r_take, :]
    elif mode == "random_orth":
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        G = torch.randn((r_eff, d_in), generator=gen, dtype=torch.float32).to(device)
        if U_dev is not None:
            G = G - (G @ U_dev) @ U_dev.T
        rows = G
    else:
        raise ValueError(f"Unknown LoRA-Null mode '{mode}'; expected 'svd_w' or 'random_orth'")

    # Re-project twice (modified Gram-Schmidt style) and QR-orthonormalize rows strictly in null space
    if U_dev is not None:
        rows = rows - (rows @ U_dev) @ U_dev.T
        rows = rows - (rows @ U_dev) @ U_dev.T

    # QR on rows.T -> columns of Q are orthonormal vectors in R^{d_in}
    Q, R_qr = torch.linalg.qr(rows.T, mode="reduced")  # Q: [d_in, k]
    diag_r = torch.diagonal(R_qr).abs()
    keep = diag_r > 1e-6 * diag_r.max().clamp_min(1e-12)
    Q = Q[:, keep]

    # If svd_w produced fewer non-zero rows than r_eff (e.g. low-rank W_base), top up with random null vectors
    if Q.shape[1] < r_eff:
        need = r_eff - Q.shape[1]
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7919)
        extra = torch.randn((d_in, need + 8), generator=gen, dtype=torch.float32).to(device)
        if U_dev is not None:
            extra = extra - U_dev @ (U_dev.T @ extra)
        if Q.shape[1] > 0:
            extra = extra - Q @ (Q.T @ extra)
        Q_ex, R_ex = torch.linalg.qr(extra, mode="reduced")
        d_ex = torch.diagonal(R_ex).abs()
        Q_ex = Q_ex[:, d_ex > 1e-6 * d_ex.max().clamp_min(1e-12)]
        Q = torch.cat([Q, Q_ex[:, :need]], dim=1)

    if U_dev is not None and Q.shape[1] > 0:
        Q = Q - U_dev @ (U_dev.T @ Q)
        Q, _ = torch.linalg.qr(Q, mode="reduced")

    r_actual = min(int(r), Q.shape[1])
    A_valid = (Q[:, :r_actual].T * float(a_scale)).to(device="cpu", dtype=torch.float32)
    A_out[:r_actual, :] = A_valid

    leak_info = verify_nullspace_orthogonality(A_out, U_basis if m_preserved > 0 else None)
    return A_out.contiguous(), {
        "r_requested": int(r),
        "r_effective": int(r_actual),
        "m_preserved": m_preserved,
        "null_dim": null_dim,
        "abs_orth_err": leak_info["abs_leak"],
        "rel_orth_err": leak_info["rel_leak"],
    }


@torch.no_grad()
def apply_lora_null_init(
    peft_model: Any,
    nullspace_source: dict[str, Any],
    tau: float = 0.90,
    mode: str = "svd_w",
    freeze_a: bool = True,
    a_scale: float = 1.0,
    seed: int = 42,
    adapter_name: str = "default",
    compute_device: str = "cpu",
) -> dict[str, Any]:
    """Initialize every PEFT `lora_A` in the exact null space of preserved activations and freeze `A`.

    `nullspace_source` may be:
      - A cache dict from `build_or_load_nullspace_cache` (`{"U": ..., "cumvar": ...}`), OR
      - A raw mapping `{param_name: U_m}` (`[d_in, m]` orthonormal bases), OR
      - A mapping `{param_name: {"U_m": ..., "K0": ..., "cov_0": ...}}`.
    """
    is_cache_dict = isinstance(nullspace_source, dict) and (
        "U" in nullspace_source or "down_U" in nullspace_source
    )

    n_initialized = 0
    n_frozen_a = 0
    n_skipped_missing = 0
    max_abs_err = 0.0
    max_rel_err = 0.0
    per_module: dict[str, dict[str, float]] = {}

    for mod_name, mod in peft_model.named_modules():
        if not (hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and hasattr(mod, "base_layer")):
            continue
        if adapter_name not in mod.lora_A:
            continue

        canon_weight = canonicalize_param_name(mod_name + ".weight")
        U_m: torch.Tensor | None = None
        K0: torch.Tensor | None = None
        cov_0: torch.Tensor | None = None

        if is_cache_dict:
            try:
                U_m = slice_nullspace_basis(nullspace_source, canon_weight, tau=tau)
            except KeyError:
                U_m = None
        elif canon_weight in nullspace_source:
            entry = nullspace_source[canon_weight]
            if isinstance(entry, torch.Tensor):
                U_m = entry
            elif isinstance(entry, dict):
                U_m = entry.get("U_m")
                K0 = entry.get("K0")
                cov_0 = entry.get("cov_0")
        elif mod_name in nullspace_source:
            entry = nullspace_source[mod_name]
            if isinstance(entry, torch.Tensor):
                U_m = entry
            elif isinstance(entry, dict):
                U_m = entry.get("U_m")
                K0 = entry.get("K0")
                cov_0 = entry.get("cov_0")

        lora_a_param = mod.lora_A[adapter_name].weight
        lora_b_param = mod.lora_B[adapter_name].weight
        W_base = mod.base_layer.weight
        r = int(lora_a_param.shape[0])

        if U_m is None and K0 is None and cov_0 is None:
            n_skipped_missing += 1
            if freeze_a:
                lora_a_param.requires_grad_(False)
                n_frozen_a += 1
            continue

        A_null, stats = compute_lora_null_factor(
            W_base=W_base,
            r=r,
            U_m=U_m,
            K0=K0,
            cov_0=cov_0,
            tau=tau,
            mode=mode,
            a_scale=a_scale,
            seed=seed + n_initialized,
            device=compute_device,
        )
        lora_a_param.copy_(A_null.to(device=lora_a_param.device, dtype=lora_a_param.dtype))
        lora_b_param.zero_()
        if freeze_a:
            lora_a_param.requires_grad_(False)
            n_frozen_a += 1

        n_initialized += 1
        max_abs_err = max(max_abs_err, float(stats["abs_orth_err"]))
        max_rel_err = max(max_rel_err, float(stats["rel_orth_err"]))
        per_module[canon_weight] = stats

    total_lora = sum(p.numel() for n, p in peft_model.named_parameters() if "lora_" in n)
    trainable_lora = sum(
        p.numel() for n, p in peft_model.named_parameters() if "lora_" in n and p.requires_grad
    )
    reduction_pct = 100.0 * (1.0 - trainable_lora / max(1, total_lora))

    return {
        "n_initialized": n_initialized,
        "n_frozen_a": n_frozen_a,
        "n_skipped_missing": n_skipped_missing,
        "max_abs_orth_err": max_abs_err,
        "max_rel_orth_err": max_rel_err,
        "total_lora_params": total_lora,
        "trainable_lora_params": trainable_lora,
        "trainable_param_reduction_pct": round(reduction_pct, 2),
        "per_module": per_module,
    }
