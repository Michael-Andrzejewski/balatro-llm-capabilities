"""Pure Weight-Space Programming (WSP) primitives for Qwen/Qwen3.5-2B.

Strictly ZERO gradient descent (no .backward(), no optimizer, no SGD/SFT/RL) and
ZERO extra parameters (tie_word_embeddings=True stays tied; all edits target existing
L12..L23 MLP and attention-writer matrices out-of-place in FP32 -> BF16).

NEVER touches GatedDeltaNet recurrence bottlenecks (`in_proj_a`, `in_proj_b`, `conv1d`,
`A_log`, `dt_bias`) or `lm_head` / `embed_tokens`.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Qwen3.5-2B architectural constants
# ---------------------------------------------------------------------------
GQA_LAYERS: set[int] = {3, 7, 11, 15, 19, 23}
FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "in_proj_a",
    "in_proj_b",
    "conv1d",
    "A_log",
    "dt_bias",
    "lm_head",
    "embed_tokens",
)

# 96 diverse general-domain sentences (disjoint from eval_harness.NEUTRAL_SENTENCES)
# covering prose, science, history, math, Python/JSON/code, and tool-use syntax.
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


def _assert_allowed_param_name(name: str) -> None:
    for bad in FORBIDDEN_SUBSTRINGS:
        if bad in name:
            raise ValueError(f"Forbidden parameter targeted for edit: {name} (contains '{bad}')")


def get_attn_writer_name(layer_idx: int) -> str:
    """Return the post-attention output writer submodule name for a Qwen3.5 layer."""
    if layer_idx in GQA_LAYERS:
        return "self_attn.o_proj"
    return "linear_attn.out_proj"


def get_param_by_name(model: Any, param_name: str) -> torch.nn.Parameter:
    """Fetch a Parameter from `model` by dotted name (e.g. 'model.layers.20.mlp.down_proj.weight')."""
    _assert_allowed_param_name(param_name)
    parts = param_name.split(".")
    obj: Any = model
    for p in parts[:-1]:
        obj = obj[int(p)] if p.isdigit() else getattr(obj, p)
    param = getattr(obj, parts[-1])
    if not isinstance(param, torch.nn.Parameter):
        raise TypeError(f"{param_name} is not an nn.Parameter")
    return param


class BaseWeightStore:
    """Immutable CPU FP32 snapshot of editable Qwen3.5-2B layers for zero-drift in-memory editing."""

    def __init__(
        self,
        model: Any,
        layers: list[int] | None = None,
        include_mlp_in: bool = True,
        include_attn_out: bool = True,
    ) -> None:
        self.layers = layers if layers is not None else list(range(12, 24))
        self.base_fp32: dict[str, torch.Tensor] = {}
        self.edited_names: set[str] = set()

        for l in self.layers:
            names = [f"model.layers.{l}.mlp.down_proj.weight"]
            if include_mlp_in:
                names.append(f"model.layers.{l}.mlp.gate_proj.weight")
                names.append(f"model.layers.{l}.mlp.up_proj.weight")
            if include_attn_out:
                names.append(f"model.layers.{l}.{get_attn_writer_name(l)}.weight")
            for name in names:
                p = get_param_by_name(model, name)
                self.base_fp32[name] = p.detach().to(device="cpu", dtype=torch.float32).clone()

    def get_base(self, param_name: str) -> torch.Tensor:
        return self.base_fp32[param_name]

    @torch.no_grad()
    def restore(self, model: Any, param_names: list[str] | None = None) -> None:
        """Restore exact stock BF16 weights from the immutable CPU FP32 snapshot."""
        targets = param_names if param_names is not None else list(self.edited_names)
        for name in targets:
            if name not in self.base_fp32:
                continue
            p = get_param_by_name(model, name)
            p.copy_(self.base_fp32[name].to(device=p.device, dtype=p.dtype))
            self.edited_names.discard(name)

    @torch.no_grad()
    def apply_deltas(
        self,
        model: Any,
        deltas: dict[str, torch.Tensor],
        restore_first: bool = True,
        scale: float = 1.0,
    ) -> dict[str, float]:
        """Apply FP32 deltas out-of-place against W_base_fp32 and commit BF16 to GPU.

        Returns per-parameter relative Frobenius norm ||dW||_F / ||W_base||_F.
        """
        if restore_first:
            self.restore(model)

        rel_norms: dict[str, float] = {}
        for name, dW in deltas.items():
            _assert_allowed_param_name(name)
            if name not in self.base_fp32:
                p = get_param_by_name(model, name)
                self.base_fp32[name] = p.detach().to(device="cpu", dtype=torch.float32).clone()
            W_base = self.base_fp32[name]
            dW_cpu = dW.detach().to(device="cpu", dtype=torch.float32)
            if scale != 1.0:
                dW_cpu = dW_cpu * float(scale)
            W_new = W_base + dW_cpu
            p = get_param_by_name(model, name)
            p.copy_(W_new.to(device=p.device, dtype=p.dtype))
            self.edited_names.add(name)
            rel_norms[name] = float(dW_cpu.norm().item() / max(1e-8, W_base.norm().item()))
        return rel_norms

    @torch.no_grad()
    def add_deltas_on_top(
        self,
        model: Any,
        deltas: dict[str, torch.Tensor],
        scale: float = 1.0,
    ) -> dict[str, float]:
        """Compose additional FP32 deltas on top of currently active GPU weights (still out-of-place FP32)."""
        rel_norms: dict[str, float] = {}
        for name, dW in deltas.items():
            _assert_allowed_param_name(name)
            p = get_param_by_name(model, name)
            if name not in self.base_fp32:
                self.base_fp32[name] = p.detach().to(device="cpu", dtype=torch.float32).clone()
            W_curr = p.detach().to(device="cpu", dtype=torch.float32)
            dW_cpu = dW.detach().to(device="cpu", dtype=torch.float32) * float(scale)
            W_new = W_curr + dW_cpu
            p.copy_(W_new.to(device=p.device, dtype=p.dtype))
            self.edited_names.add(name)
            W_base = self.base_fp32[name]
            rel_norms[name] = float((W_new - W_base).norm().item() / max(1e-8, W_base.norm().item()))
        return rel_norms

    @torch.no_grad()
    def extract_current_deltas(self, model: Any) -> dict[str, torch.Tensor]:
        """Compute exact FP32 delta = W_current - W_base for all currently edited parameters."""
        out: dict[str, torch.Tensor] = {}
        for name in sorted(self.edited_names):
            p = get_param_by_name(model, name)
            dW = p.detach().to(device="cpu", dtype=torch.float32) - self.base_fp32[name]
            if float(dW.abs().max().item()) > 0.0:
                out[name] = dW
        return out


# ---------------------------------------------------------------------------
# Null-space projector & benign residual subspace cache
# ---------------------------------------------------------------------------
@torch.inference_mode()
def build_or_load_nullspace(
    model: Any,
    tokenizer: Any,
    cache_path: str | Path,
    layers: list[int] | None = None,
    corpus: list[str] | None = None,
    max_tokens: int = 3072,
    max_rank_down: int = 1536,
    max_rank_resid: int = 64,
    batch_size: int = 8,
    device: str = "cuda",
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Collect neutral-domain activations K_0 (down_proj input) & H_0 (residual stream)
    for L12..L23 and cache their exact principal subspaces to disk.

    Returns dict with:
      - 'layers': list[int]
      - 'down_U': {l: Tensor[6144, r] fp16}
      - 'down_cumvar': {l: Tensor[r] fp32}
      - 'resid_B': {l: Tensor[2048, k_b] fp32}
      - 'n_tokens': int
    """
    cp = Path(cache_path)
    if cp.exists() and not force_rebuild:
        data = torch.load(cp, map_location="cpu", weights_only=True)
        return data

    target_layers = layers if layers is not None else list(range(12, 24))
    texts = corpus if corpus is not None else GENERAL_CALIBRATION_CORPUS
    t0 = time.perf_counter()
    print(
        f"[wsp_ops] Building neutral null-space cache for layers {target_layers[0]}..{target_layers[-1]} "
        f"({len(texts)} sentences, max_tokens={max_tokens})...",
        flush=True,
    )

    k_buf: dict[int, list[torch.Tensor]] = {l: [] for l in target_layers}
    h_buf: dict[int, list[torch.Tensor]] = {l: [] for l in target_layers}
    attn_mask_holder: list[torch.Tensor] = []

    hooks = []

    def _make_down_pre_hook(l_idx: int):
        def _hook(_mod: Any, inputs: tuple[torch.Tensor, ...]) -> None:
            x = inputs[0].detach()  # [B, T, 6144]
            mask = attn_mask_holder[0]  # [B, T] bool
            valid = x[mask].to(device="cpu", dtype=torch.float32)
            k_buf[l_idx].append(valid)
        return _hook

    def _make_layer_out_hook(l_idx: int):
        def _hook(_mod: Any, _inputs: Any, output: Any) -> None:
            h = output[0] if isinstance(output, tuple) else output  # [B, T, 2048]
            mask = attn_mask_holder[0]
            valid = h.detach()[mask].to(device="cpu", dtype=torch.float32)
            h_buf[l_idx].append(valid)
        return _hook

    for l in target_layers:
        hooks.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(_make_down_pre_hook(l)))
        hooks.append(model.model.layers[l].register_forward_hook(_make_layer_out_hook(l)))

    prev_pad_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        collected = 0
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            ).to(device)
            mask = enc["attention_mask"].bool()
            # Exclude BOS/first token which often has extreme outlier norms
            if mask.shape[1] > 1:
                mask[:, 0] = False
            attn_mask_holder.clear()
            attn_mask_holder.append(mask)
            _ = model(**enc, use_cache=False)
            collected += int(mask.sum().item())
            if collected >= max_tokens:
                break
    finally:
        for hk in hooks:
            hk.remove()
        tokenizer.padding_side = prev_pad_side

    # Deterministic subsample to max_tokens
    gen = torch.Generator().manual_seed(42)
    n_total = sum(t.shape[0] for t in k_buf[target_layers[0]])
    if n_total > max_tokens:
        perm = torch.randperm(n_total, generator=gen)[:max_tokens]
    else:
        perm = None

    down_U: dict[int, torch.Tensor] = {}
    down_cumvar: dict[int, torch.Tensor] = {}
    resid_B: dict[int, torch.Tensor] = {}

    for l in target_layers:
        K0 = torch.cat(k_buf[l], dim=0)  # [N, 6144]
        H0 = torch.cat(h_buf[l], dim=0)  # [N, 2048]
        if perm is not None:
            K0 = K0[perm]
            H0 = H0[perm]
        # Free raw buffers immediately
        k_buf[l].clear()
        h_buf[l].clear()

        # Thin SVD on GPU FP32 (fast: ~0.15s per layer)
        K0_t = K0.T.to(device=device, dtype=torch.float32)  # [6144, N]
        U, S, _ = torch.linalg.svd(K0_t, full_matrices=False)
        ev = S.square()
        cumvar = torch.cumsum(ev, dim=0) / ev.sum().clamp_min(1e-12)
        r = min(max_rank_down, U.shape[1])
        down_U[l] = U[:, :r].to(device="cpu", dtype=torch.float16).contiguous()
        down_cumvar[l] = cumvar[:r].to(device="cpu", dtype=torch.float32).contiguous()
        del K0_t, U, S, ev, cumvar

        H0_t = H0.T.to(device=device, dtype=torch.float32)  # [2048, N]
        Uh, _, _ = torch.linalg.svd(H0_t, full_matrices=False)
        kb = min(max_rank_resid, Uh.shape[1])
        resid_B[l] = Uh[:, :kb].to(device="cpu", dtype=torch.float32).contiguous()
        del H0_t, Uh

    if device == "cuda":
        torch.cuda.empty_cache()

    n_used = int(perm.numel()) if perm is not None else n_total
    result = {
        "layers": target_layers,
        "down_U": down_U,
        "down_cumvar": down_cumvar,
        "resid_B": resid_B,
        "n_tokens": n_used,
    }
    cp.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, cp)
    print(
        f"[wsp_ops] Cached null-space projectors ({n_used} neutral tokens, "
        f"tau=0.90 rank L20={get_U_m(result, 20, 0.90).shape[1]}) to {cp} in {time.perf_counter()-t0:.2f}s",
        flush=True,
    )
    return result


def get_U_m(nullspace_cache: dict[str, Any], layer_idx: int, tau: float = 0.90) -> torch.Tensor:
    """Slice preserved subspace basis U_m [6144, m] FP32 capturing variance fraction `tau`."""
    cumvar = nullspace_cache["down_cumvar"][layer_idx]
    U_all = nullspace_cache["down_U"][layer_idx]
    if tau <= 0.0:
        return torch.empty((U_all.shape[0], 0), dtype=torch.float32)
    idx = torch.searchsorted(cumvar, torch.tensor(float(tau)))
    m = int(min(U_all.shape[1], max(1, int(idx.item()) + 1)))
    return U_all[:, :m].to(dtype=torch.float32)


def get_benign_basis(nullspace_cache: dict[str, Any], layer_idx: int, k_b: int = 32) -> torch.Tensor:
    """Return top-k_b benign residual stream basis B_l [2048, k_b] FP32."""
    B = nullspace_cache["resid_B"][layer_idx]
    return B[:, : min(k_b, B.shape[1])].to(dtype=torch.float32)


# ---------------------------------------------------------------------------
# Primitive 1: Projected Orthogonalization (Purified Abliteration)
# ---------------------------------------------------------------------------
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
    M = torch.stack(cleaned, dim=1)  # [d_model, q]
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
# Primitive 2: Closed-Form AlphaEdit / Steer2Edit Null-Space Ridge Solver
# ---------------------------------------------------------------------------
@torch.no_grad()
def alphaedit_closed_form_write(
    K: torch.Tensor,
    R: torch.Tensor,
    U_m: torch.Tensor | None = None,
    lam_ratio: float = 1e-1,
    device: str = "cuda",
) -> torch.Tensor:
    """Exact closed-form null-space ridge solver:

        min_dW ||dW K - R||_F^2 + lam ||dW||_F^2   s.t.   dW U_m = 0

    Automatically uses the fast dual Woodbury Cholesky form when N <= d_in,
    or the primal Cholesky form when N > d_in. Both are mathematically identical.

    Args:
        K: [d_in, N] FP32 key matrix (e.g., [6144, N] inputs to down_proj)
        R: [d_out, N] FP32 target residual delta matrix (e.g., [2048, N])
        U_m: Optional [d_in, m] FP32 preserved subspace basis (orthonormal columns)
        lam_ratio: Ridge regularization relative to mean diagonal of K_tilde^T K_tilde
        device: 'cuda' or 'cpu' for the linear solve
    Returns:
        dW: [d_out, d_in] FP32 weight delta on CPU
    """
    K_dev = K.to(device=device, dtype=torch.float32)
    R_dev = R.to(device=device, dtype=torch.float32)

    if U_m is not None and U_m.shape[1] > 0:
        U_dev = U_m.to(device=device, dtype=torch.float32)
        K_tilde = K_dev - U_dev @ (U_dev.T @ K_dev)
    else:
        K_tilde = K_dev

    d_in, N = K_tilde.shape
    if N == 0:
        return torch.zeros((R_dev.shape[0], d_in), dtype=torch.float32)

    if N <= d_in:
        # Fast exact Dual / Woodbury form: dW = R (K_tilde^T K_tilde + lam I_N)^{-1} K_tilde^T
        G = K_tilde.T @ K_tilde  # [N, N]
        lam = float(lam_ratio) * float((G.trace() / max(1, N)).clamp_min(1e-6).item())
        G.diagonal().add_(lam)
        try:
            L = torch.linalg.cholesky(G)
            X = torch.cholesky_solve(K_tilde.T, L)  # [N, d_in]
        except RuntimeError:
            # Fallback to eigh / solve if near-singular
            X = torch.linalg.solve(G, K_tilde.T)
        dW = R_dev @ X  # [d_out, d_in]
    else:
        # Exact Primal form: dW = R K_tilde^T (K_tilde K_tilde^T + lam I_{d_in})^{-1}
        # Note: since K_tilde = P K, R K_tilde^T (K_tilde K_tilde^T + lam I)^{-1} automatically
        # satisfies dW U_m = 0 because K_tilde^T U_m = 0!
        C = K_tilde @ K_tilde.T  # [d_in, d_in]
        lam = float(lam_ratio) * float((C.trace() / max(1, N)).clamp_min(1e-6).item())
        C.diagonal().add_(lam)
        RHS = K_tilde @ R_dev.T  # [d_in, d_out]
        try:
            L = torch.linalg.cholesky(C)
            X = torch.cholesky_solve(RHS, L)  # [d_in, d_out]
        except RuntimeError:
            X = torch.linalg.solve(C, RHS)
        dW = X.T  # [d_out, d_in]

    return dW.to(device="cpu", dtype=torch.float32)


# ---------------------------------------------------------------------------
# Primitive 3: Exact RMSNorm-Adjusted Logit-Push Target v*
# ---------------------------------------------------------------------------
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
    """Compute exact minimum-L2 pre-final-norm residual shift v* to boost pos_token_id.

    Accounts for Qwen3_5RMSNorm: norm(h) = (h / rms(h)) * (1 + gamma).
    """
    h = h_final.detach().to(dtype=torch.float32)
    gamma_plus_1 = 1.0 + final_norm_weight.detach().to(device=h.device, dtype=torch.float32)
    rms_h = torch.sqrt(h.square().mean() + 1e-6)

    w_pos = lm_head_weight[pos_token_id].detach().to(device=h.device, dtype=torch.float32)

    if logits_vec is not None and top_k_neg > 1:
        # Analytical softmax-weighted negative mixture over top_k_neg wrong tokens
        l_vec = logits_vec.detach().to(device=h.device, dtype=torch.float32)
        probs = F.softmax(l_vec, dim=-1)
        probs_masked = probs.clone()
        probs_masked[pos_token_id] = 0.0
        top_p, top_ids = torch.topk(probs_masked, k=min(top_k_neg, l_vec.shape[0] - 1))
        top_p = top_p / top_p.sum().clamp_min(1e-8)
        w_neg = (top_p.unsqueeze(1) * lm_head_weight[top_ids].detach().to(device=h.device, dtype=torch.float32)).sum(dim=0)
        top1_neg_id = int(top_ids[0].item())
        cur_margin = float((l_vec[pos_token_id] - l_vec[top1_neg_id]).item())
    else:
        assert neg_token_id is not None
        w_neg = lm_head_weight[neg_token_id].detach().to(device=h.device, dtype=torch.float32)
        if logits_vec is not None:
            cur_margin = float((logits_vec[pos_token_id] - logits_vec[neg_token_id]).item())
        else:
            cur_margin = 0.0

    delta_m = min(max(0.5, float(target_margin) - cur_margin), float(max_delta_margin))
    u = gamma_plus_1 * (w_pos - w_neg)
    u_sq = float(u.square().sum().item()) + 1e-8
    v_star = float(alpha) * (delta_m * rms_h / u_sq) * u

    # Norm clamp relative to residual stream magnitude
    h_norm = float(h.norm().item())
    v_norm = float(v_star.norm().item())
    max_norm = float(max_rel_norm) * h_norm
    if v_norm > max_norm and v_norm > 1e-8:
        v_star = v_star * (max_norm / v_norm)
    return v_star.to(device="cpu", dtype=torch.float32)


# ---------------------------------------------------------------------------
# Primitive 4: Dormant-SwiGLU Analytical Rule Compiler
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
    """Identify the `top_m` most dormant SwiGLU neurons per layer by 99.5th-pct functional contribution.

    Score: p99.5(|SiLU(w_gate @ x) * (w_up @ x)|) * ||w_down[:, j]||_2.
    """
    texts = corpus if corpus is not None else GENERAL_CALIBRATION_CORPUS[:48]
    act_abs: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    mask_holder: list[torch.Tensor] = []
    hooks = []

    def _make_hook(l_idx: int):
        def _hook(_mod: Any, inputs: tuple[torch.Tensor, ...]) -> None:
            x = inputs[0].detach()  # [B, T, 6144]
            mask = mask_holder[0]
            valid = x[mask].abs().to(device="cpu", dtype=torch.float16)
            act_abs[l_idx].append(valid)
        return _hook

    for l in layers:
        hooks.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(_make_hook(l)))

    prev_pad = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        for i in range(0, len(texts), batch_size):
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
            _ = model(**enc, use_cache=False)
    finally:
        for hk in hooks:
            hk.remove()
        tokenizer.padding_side = prev_pad

    dormant: dict[int, torch.Tensor] = {}
    for l in layers:
        A = torch.cat(act_abs[l], dim=0).float()  # [N, 6144]
        act_abs[l].clear()
        q995 = torch.quantile(A, 0.995, dim=0)  # [6144]
        w_down_norms = model.model.layers[l].mlp.down_proj.weight.detach().float().norm(dim=0).cpu()
        scores = q995 * w_down_norms
        _, idxs = torch.topk(scores, k=top_m, largest=False)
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
    """Analytically compile an IF-THEN symbolic rule into `neuron_indices` of a SwiGLU MLP.

    Args:
        X_pos: [2048, n_pos] FP32 pre-MLP RMSNormed activations where rule SHOULD fire
        X_neg: [2048, n_neg] FP32 pre-MLP RMSNormed activations where rule should NOT fire
        payload_vec: [2048] FP32 desired residual push vector when triggered
        neuron_indices: list of dormant neuron indices to overwrite
        W_gate_base, W_up_base, W_down_base: base FP32 weights
    Returns:
        (dW_gate, dW_up, dW_down) FP32 delta tensors (sparse: nonzero only on `neuron_indices`)
    """
    Xp = X_pos.to(device="cpu", dtype=torch.float32)  # [2048, n_pos]
    Xn = X_neg.to(device="cpu", dtype=torch.float32)  # [2048, n_neg]
    d = Xp.shape[0]

    mu_p = Xp.mean(dim=1)  # [2048]
    mu_n = Xn.mean(dim=1)  # [2048]
    diff = mu_p - mu_n

    # Regularized Fisher / Ridge linear discriminator
    Xp_c = Xp - mu_p.unsqueeze(1)
    Xn_c = Xn - mu_n.unsqueeze(1)
    cov_p = (Xp_c @ Xp_c.T) / max(1, Xp.shape[1])
    cov_n = (Xn_c @ Xn_c.T) / max(1, Xn.shape[1])
    Sigma = cov_p + cov_n + float(lam_d) * torch.eye(d, dtype=torch.float32)
    w_raw = torch.linalg.solve(Sigma, diff)
    w_hat = w_raw / w_raw.norm().clamp_min(1e-8)

    # Constant-norm bias proxy direction c_bar (since Qwen3.5 MLPs have no bias)
    X_all = torch.cat([Xp, Xn], dim=1)
    c_bar = X_all.mean(dim=1)
    c_bar = c_bar / c_bar.norm().clamp_min(1e-8)

    proj_p = w_hat @ Xp  # [n_pos]
    proj_n = w_hat @ Xn  # [n_neg]
    c_proj_p = (c_bar @ Xp).mean().clamp_min(1e-4)

    # Set threshold between mean(proj_n) and mean(proj_p) so negatives sit well below 0
    # and positives sit clearly above 0.
    thresh = float(proj_n.mean().item()) + float(margin_shift) * float((proj_p.mean() - proj_n.mean()).item())
    w_gate_row = float(gate_scale) * (w_hat - (thresh / c_proj_p) * c_bar)

    # Up-projection: constant positive magnitude on trigger states
    w_up_row = c_bar / c_proj_p  # ~1.0 on average token

    # Calibrate average SwiGLU firing magnitude on X_pos so total output equals payload_scale * payload_vec
    gate_act_p = F.silu(w_gate_row @ Xp)
    up_act_p = w_up_row @ Xp
    mean_fire_p = float((gate_act_p * up_act_p).mean().item())
    k = len(neuron_indices)
    if mean_fire_p < 0.05:
        mean_fire_p = 0.05
    w_down_col = (float(payload_scale) / (k * mean_fire_p)) * payload_vec.to(device="cpu", dtype=torch.float32)

    dW_gate = torch.zeros_like(W_gate_base)
    dW_up = torch.zeros_like(W_up_base)
    dW_down = torch.zeros_like(W_down_base)

    for j in neuron_indices:
        dW_gate[j] = w_gate_row - W_gate_base[j]
        dW_up[j] = w_up_row - W_up_base[j]
        dW_down[:, j] = w_down_col - W_down_base[:, j]

    return dW_gate, dW_up, dW_down


# ---------------------------------------------------------------------------
# Primitive 5: Matched-Norm Random Control Generator
# ---------------------------------------------------------------------------
@torch.no_grad()
def make_matched_norm_random_deltas(
    deltas: dict[str, torch.Tensor],
    nullspace_cache: dict[str, Any] | None = None,
    tau: float = 0.90,
    seed: int = 12345,
) -> dict[str, torch.Tensor]:
    """Generate equal-Frobenius-norm random perturbations at the exact same layers/params.

    For `mlp.down_proj.weight`, projects the random perturbation into the exact same
    neutral null space P_l = I - U_m U_m^T so it satisfies the same neutral-PPL preservation.
    For sparse neuron edits (`gate_proj`/`up_proj`), preserves the exact active row mask.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    rand_deltas: dict[str, torch.Tensor] = {}

    for name, dW in deltas.items():
        dW_cpu = dW.detach().to(device="cpu", dtype=torch.float32)
        target_norm = float(dW_cpu.norm().item())
        if target_norm <= 1e-12:
            rand_deltas[name] = torch.zeros_like(dW_cpu)
            continue

        R = torch.randn(dW_cpu.shape, generator=gen, dtype=torch.float32)

        # Preserve row/col sparsity mask for dormant-neuron edits
        if "gate_proj" in name or "up_proj" in name:
            row_active = dW_cpu.abs().sum(dim=1) > 1e-12
            R[~row_active] = 0.0
        elif "down_proj" in name:
            col_active = dW_cpu.abs().sum(dim=0) > 1e-12
            if int(col_active.sum().item()) < dW_cpu.shape[1] // 4:
                # Sparse dormant-neuron down_proj edit
                R[:, ~col_active] = 0.0
            elif nullspace_cache is not None and tau > 0.0:
                # Project into the exact same null space P_l
                parts = name.split(".")
                layer_idx = int(parts[2])
                if layer_idx in nullspace_cache["down_U"]:
                    U_m = get_U_m(nullspace_cache, layer_idx, tau=tau)  # [6144, m]
                    R = R - (R @ U_m) @ U_m.T

        r_norm = float(R.norm().item())
        if r_norm > 1e-12:
            R = R * (target_norm / r_norm)
        rand_deltas[name] = R

    return rand_deltas


# ---------------------------------------------------------------------------
# Compact delta save / load helpers
# ---------------------------------------------------------------------------
def save_deltas_compact(deltas: dict[str, torch.Tensor], path: str | Path, metadata: dict[str, Any] | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "deltas_bf16": {k: v.detach().to(device="cpu", dtype=torch.bfloat16) for k, v in deltas.items()},
        "metadata": metadata or {},
    }
    torch.save(payload, p)


def load_deltas_compact(path: str | Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    deltas = {k: v.to(dtype=torch.float32) for k, v in payload["deltas_bf16"].items()}
    return deltas, payload.get("metadata", {})
