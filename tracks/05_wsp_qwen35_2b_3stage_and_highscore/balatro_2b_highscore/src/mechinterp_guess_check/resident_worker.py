"""Single-load, low-priority resident GPU worker for lag-free n=1 mechinterp & BENCHMRK runs.

Loads Qwen/Qwen3.5-2B + rung3_tm_v2_wsp_a60 ONCE into VRAM at BELOW_NORMAL Windows process
priority, then processes strictly ONE file-RPC request at a time (`rpc/req.json` -> `rpc/resp.json`).
Switching 0-SGD `.pt` edit deltas restores only the ~7 modified parameter tensors in ~0.02s
without reloading 4GB safetensors from SSD/VRAM (eliminating desktop lag spikes!).
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
sys.modules["fla"] = None  # type: ignore[assignment]

import torch
from transformers import StoppingCriteriaList
from transformers.cache_utils import StaticCache

from src.eval_highscore import (
    DEFAULT_REF_LOGPROBS_PATH,
    NEUTRAL_SENTENCES,
    evaluate_chat_sanity,
    evaluate_language_gate,
    evaluate_neutral_ppl,
)
from src.human_balatro_env import HumanBalatroEnv, parse_tool_call
from src.mechinterp_blind_gym.train_surgical_13 import apply_low_resource_limits
from src.mechinterp_guess_check.fast_decoder import FastBlackwellExactWSPDecoder
from src.mechinterp_guess_check.microscope import (
    DEFAULT_R3_ADAPTER,
    GentleDutyCycleCriteria,
    _format_chat_prompt,
    _get_eos_ids,
    _load_model_with_edits,
    run_microscope_on_model,
)
from src.mechinterp_guess_check.scenarios import Scenario, build_scenario
from src.wsp_toolkit import canonicalize_param_name

RPC_DIR = Path("results/mechinterp_guess_check/rpc")
BENCH_DIR = Path("results/mechinterp_guess_check/benchmrk")
REQ_PATH = RPC_DIR / "req.json"
RESP_PATH = RPC_DIR / "resp.json"
READY_PATH = RPC_DIR / "ready.json"


def _set_below_normal_priority() -> None:
    """Lower Windows process priority to BELOW_NORMAL so interactive desktop/browser apps always preempt."""
    try:
        torch.set_num_threads(2)
    except Exception:
        pass
    if os.name == "nt":
        try:
            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for attempt in range(8):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.05 * (attempt + 1))


def _build_replay_scenario(
    replay_jsonl: str,
    replay_turn: int,
    expected_tools: list[str] | None = None,
    gold_hint: str = "",
) -> Scenario:
    """Deterministically reconstruct the exact HumanBalatroEnv state immediately BEFORE `replay_turn`."""
    p = Path(replay_jsonl)
    recs = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    header = next(r for r in recs if r.get("type") == "episode_header")
    turns = [r for r in recs if r.get("type") == "turn"]
    seed = str(header["seed"])
    deck = str(header.get("deck", "b_red"))
    stake = int(header.get("stake", 1))

    env = HumanBalatroEnv(
        back=deck,
        stake=stake,
        endless=True,
        invalid_action_mode="retry_then_forfeit",
        auto_advance_cashout=True,
        enable_macros=True,
    )
    env.reset(seed=seed, run_id=f"replay_{p.stem}_t{replay_turn}")
    for idx, tr in enumerate(turns):
        if idx >= int(replay_turn):
            break
        env.step(str(tr["raw_model_output"]))

    pv = env.player_view
    target_tr = turns[int(replay_turn)] if 0 <= int(replay_turn) < len(turns) else {}
    if target_tr and target_tr.get("state_hash_before"):
        if env.state_hash != target_tr["state_hash_before"]:
            raise RuntimeError(
                f"Replay hash mismatch at turn {replay_turn}: got {env.state_hash} != {target_tr['state_hash_before']}"
            )

    phase = str(pv.get("phase") or "unknown")
    ante = int((pv.get("game") or {}).get("ante", 1))
    rnd = int((pv.get("game") or {}).get("round", 0))
    return Scenario(
        name=f"replay_{p.stem}_t{replay_turn:03d}",
        rung=f"BENCHMRK Replay (A{ante} R{rnd} {phase})",
        description=f"Exact replay of {p.name} turn {replay_turn} (seed={seed}, phase={phase}, hash={env.state_hash[:12]}).",
        system_prompt=env.system_prompt,
        user_prompt=env.observation,
        expected_tools=list(expected_tools or []),
        gold_hint=gold_hint or f"Replay of turn {replay_turn} (prev tool={target_tr.get('parse_result', {}).get('tool_name')})",
        game=env._game,
        episode_key=env._episode_key,
        pv=pv,
        legal_actions=env.legal_actions,
    )


def _query_gpu_temp_c() -> float | None:
    """Fast GPU temperature read (C) for healthy overnight thermal pacing."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2.0,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return None


def _thermal_breather(base_sleep: float, thermal_pace: bool) -> float | None:
    """Sleep between turns; if thermal_pace=True, adapt sleep to keep GPU comfortably <= 74-76C."""
    temp = _query_gpu_temp_c() if thermal_pace else None
    sleep_s = max(0.0, float(base_sleep))
    if thermal_pace and temp is not None:
        if temp >= 77.0:
            sleep_s = max(sleep_s, 4.0)
        elif temp >= 74.0:
            sleep_s = max(sleep_s, 1.8)
        elif temp >= 70.0:
            sleep_s = max(sleep_s, 0.7)
        else:
            sleep_s = max(sleep_s, 0.15)
    if sleep_s > 0:
        time.sleep(sleep_s)
    return temp


class StaticCUDAGraphDecoder:
    """Pure-PyTorch StaticCache + 1-token CUDA Graph greedy decoder (~60 tok/s on RTX 5070 Laptop).

    Compatible with in-place `p.data.copy_()` WSP hot-patching with zero graph re-capture.
    """

    def __init__(self, model: Any, eos_ids: list[int], max_cache_len: int = 2560, device: str = "cuda") -> None:
        self.model = model
        self.lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
        self.lm_head = model.lm_head
        self.eos_set = set(int(x) for x in eos_ids)
        self.max_cache_len = int(max_cache_len)
        self.device = torch.device(device)

        self.static_cache = StaticCache(config=self.lm.config, max_cache_len=self.max_cache_len)
        self.tok_buf = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self.pos_buf = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self.kv_arange = torch.arange(self.max_cache_len, dtype=torch.long, device=self.device).view(1, 1, 1, -1)
        self.next_tok_buf = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self.graph: torch.cuda.CUDAGraph | None = None
        self._captured = False

    def _decode_step_eager(self) -> torch.Tensor:
        full_mask = self.kv_arange <= self.pos_buf.view(1, 1, 1, 1)
        out = self.lm(
            input_ids=self.tok_buf,
            attention_mask={"full_attention": full_mask, "linear_attention": None},
            position_ids=self.pos_buf,
            cache=self.static_cache,
            use_cache=True,
        )
        logits = self.lm_head(out.last_hidden_state[:, -1:, :])
        next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        self.next_tok_buf.copy_(next_tok)
        return self.next_tok_buf

    @torch.no_grad()
    def _capture_graph(self) -> None:
        self.static_cache.reset()
        dummy_in = torch.ones((1, 2), dtype=torch.long, device=self.device)
        _ = self.lm(input_ids=dummy_in, cache=self.static_cache, use_cache=True)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for step in range(3):
                self.tok_buf.fill_(1)
                self.pos_buf.fill_(2 + step)
                self._decode_step_eager()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        self.tok_buf.fill_(1)
        self.pos_buf.fill_(5)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._decode_step_eager()
        torch.cuda.synchronize()
        self.static_cache.reset()
        self._captured = True

    @torch.no_grad()
    def generate_greedy(self, input_ids: torch.Tensor, max_new_tokens: int = 300) -> list[int]:
        if not self._captured:
            self._capture_graph()
        in_len = int(input_ids.shape[1])
        self.static_cache.reset()
        prefill_out = self.lm(input_ids=input_ids, cache=self.static_cache, use_cache=True)
        first_logits = self.lm_head(prefill_out.last_hidden_state[:, -1:, :])
        first_tok = int(first_logits[0, 0].argmax().item())
        generated = [first_tok]
        if first_tok in self.eos_set or max_new_tokens <= 1:
            return generated

        self.tok_buf.fill_(first_tok)
        self.pos_buf.fill_(in_len)
        assert self.graph is not None
        for _ in range(1, max_new_tokens):
            self.graph.replay()
            tok_id = int(self.next_tok_buf.item())
            generated.append(tok_id)
            if tok_id in self.eos_set:
                break
            self.tok_buf.copy_(self.next_tok_buf)
            self.pos_buf.add_(1)
        return generated


class ResidentModelSession:
    def __init__(self, adapter_dir: str = DEFAULT_R3_ADAPTER) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        apply_low_resource_limits(vram_fraction=0.82)
        self.model, self.tok, self.r3_deltas_cpu, self.base_meta = _load_model_with_edits(
            use_stock=False,
            adapter_dir=adapter_dir,
            r3_scale=1.0,
            r3_drop_layers=set(),
            edit_pts=[],
            device=self.device,
        )
        self.eos_ids = _get_eos_ids(self.tok)
        self.cg_decoder: FastBlackwellExactWSPDecoder | None = (
            FastBlackwellExactWSPDecoder(
                self.model,
                eos_ids=self.eos_ids,
                max_cache_len=3072,
                verify_m=16,
                device=self.device,
                use_prefix_cache=False,  # Exact 0-drift single-shot prefill (~13ms vs split SDPA BF16 drift!)
            )
            if self.device == "cuda"
            else None
        )
        # Build param_map AFTER in-place fusion so all WSP params point to live VRAM tensors!
        self.param_map = dict(self.model.named_parameters())
        # Map unfused projection names (gate_proj/up_proj/q/k/v/in_proj_*) -> live fused tensor row slices
        # so Dormant-SwiGLU (gate+up+down) and Attention/GDN input edits hot-swap in 0.002s with 0 graph recapture!
        self.fused_slice_map: dict[str, tuple[str, int, int]] = {}
        for li, layer in enumerate(self.model.model.layers):
            mlp = getattr(layer, "mlp", None)
            if mlp is not None and hasattr(mlp, "gate_up_proj") and hasattr(mlp, "inter"):
                fn = f"model.layers.{li}.mlp.gate_up_proj.weight"
                self.fused_slice_map[f"model.layers.{li}.mlp.gate_proj.weight"] = (fn, 0, int(mlp.inter))
                self.fused_slice_map[f"model.layers.{li}.mlp.up_proj.weight"] = (fn, int(mlp.inter), int(mlp.inter) * 2)
            attn = getattr(layer, "self_attn", None)
            if attn is not None and hasattr(attn, "qkv_proj") and hasattr(attn, "q_out"):
                fn = f"model.layers.{li}.self_attn.qkv_proj.weight"
                q0, k0, v0 = int(attn.q_out), int(attn.k_out), int(attn.v_out)
                self.fused_slice_map[f"model.layers.{li}.self_attn.q_proj.weight"] = (fn, 0, q0)
                self.fused_slice_map[f"model.layers.{li}.self_attn.k_proj.weight"] = (fn, q0, q0 + k0)
                self.fused_slice_map[f"model.layers.{li}.self_attn.v_proj.weight"] = (fn, q0 + k0, q0 + k0 + v0)
            gdn = getattr(layer, "linear_attn", None)
            if gdn is not None and hasattr(gdn, "in_proj_all") and hasattr(gdn, "split_sizes"):
                fn = f"model.layers.{li}.linear_attn.in_proj_all.weight"
                off = 0
                for sub_name, sz in zip(("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"), gdn.split_sizes):
                    self.fused_slice_map[f"model.layers.{li}.linear_attn.{sub_name}.weight"] = (fn, off, off + int(sz))
                    off += int(sz)
        self.orig_cpu_backups: dict[str, torch.Tensor] = {}
        self.active_edit_pts: list[str] = []
        self.active_edit_sig: list[tuple[str, int, int]] = []
        self.active_applied_edits: list[dict[str, Any]] = []

    @torch.no_grad()
    def set_edits(self, edit_pts: list[str]) -> float:
        """Restore previously modified parameters and apply `edit_pts` cleanly in FP32 -> BF16."""
        t0 = time.perf_counter()
        sig: list[tuple[str, int, int]] = []
        for ep in edit_pts:
            st = Path(ep).stat()
            sig.append((str(Path(ep).resolve()), int(st.st_mtime_ns), int(st.st_size)))
        if sig == self.active_edit_sig:
            return round(time.perf_counter() - t0, 3)

        # 1. Restore all previously patched tensors to clean Rung-3 base weights
        for cname, orig_cpu in self.orig_cpu_backups.items():
            p = self.param_map[cname]
            p.data.copy_(orig_cpu.to(device=p.device, dtype=p.dtype))

        # 2. Accumulate all requested deltas in FP32 so multi-file edits match merged `.pt` bit-for-bit
        accum: dict[str, torch.Tensor] = {}
        applied_meta: list[dict[str, Any]] = []
        for ep in edit_pts:
            raw = torch.load(ep, map_location="cpu", weights_only=False)
            deltas = raw["deltas"] if (isinstance(raw, dict) and "deltas" in raw) else raw
            ep_meta = raw.get("meta", {}) if isinstance(raw, dict) else {}
            tot_sq = 0.0
            n_ep = 0
            for raw_name, dW in deltas.items():
                cname = canonicalize_param_name(raw_name)
                t = dW.detach().float()
                accum[cname] = (accum[cname] + t) if cname in accum else t.clone()
                tot_sq += float((t * t).sum().item())
                n_ep += 1
            applied_meta.append(
                {
                    "path": ep,
                    "n_mod": n_ep,
                    "frob": round(math.sqrt(tot_sq), 5),
                    "desc": ep_meta.get("description", ""),
                }
            )

        # 3. Backup any newly touched tensors and apply accumulated deltas (supporting fused row slices!)
        for cname, dW_cpu in accum.items():
            if cname in self.param_map:
                p = self.param_map[cname]
                if cname not in self.orig_cpu_backups:
                    self.orig_cpu_backups[cname] = p.detach().cpu().clone()
                d_gpu = dW_cpu.to(device=p.device, dtype=torch.float32)
                p.data.copy_((p.detach().float() + d_gpu).to(dtype=p.dtype))
            elif cname in self.fused_slice_map:
                fname, r0, r1 = self.fused_slice_map[cname]
                p = self.param_map[fname]
                if fname not in self.orig_cpu_backups:
                    self.orig_cpu_backups[fname] = p.detach().cpu().clone()
                d_gpu = dW_cpu.to(device=p.device, dtype=torch.float32)
                p.data[r0:r1].copy_((p.data[r0:r1].detach().float() + d_gpu).to(dtype=p.dtype))
            else:
                raise KeyError(f"Unknown parameter name in WSP edit: {cname}")

        # 4. Sync fused derived buffers (FastRMSNorm.w_plus1 & FusedGDN.neg_A_exp) so norm/A_log WSP edits take effect immediately!
        for mod in self.model.modules():
            if hasattr(mod, "sync_weight") and callable(mod.sync_weight):
                mod.sync_weight()
            if hasattr(mod, "neg_A_exp") and hasattr(mod, "A_log"):
                mod.neg_A_exp.copy_(-mod.A_log.data.float().exp())

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if self.cg_decoder is not None:
            self.cg_decoder.invalidate_prefix_cache()
            self.cg_decoder.reset_drafter()
        self.active_edit_pts = list(edit_pts)
        self.active_edit_sig = sig
        self.active_applied_edits = applied_meta
        return round(time.perf_counter() - t0, 3)

    def current_load_meta(self, swap_sec: float) -> dict[str, Any]:
        return {
            **self.base_meta,
            "edit_pts": list(self.active_edit_pts),
            "applied_edits": list(self.active_applied_edits),
            "load_sec": swap_sec,
            "resident_initial_load_sec": self.base_meta.get("load_sec", 0.0),
        }

    @torch.no_grad()
    def handle_microscope(self, req: dict[str, Any]) -> dict[str, Any]:
        edit_pts = [str(x).strip() for x in (req.get("edit_pts") or []) if str(x).strip()]
        swap_sec = self.set_edits(edit_pts)

        if req.get("replay_jsonl"):
            sc = _build_replay_scenario(
                replay_jsonl=str(req["replay_jsonl"]),
                replay_turn=int(req["replay_turn"]),
                expected_tools=req.get("expected_tools"),
                gold_hint=str(req.get("gold_hint") or ""),
            )
            if req.get("user_prompt_replace"):
                up = sc.user_prompt
                for old_s, new_s in req["user_prompt_replace"]:
                    if old_s not in up:
                        raise ValueError(f"user_prompt_replace target not found: {old_s[:80]!r}")
                    up = up.replace(old_s, new_s, 1)
                sc.user_prompt = up
                sc.name = str(req.get("run_id") or sc.name)
        elif req.get("custom_user_prompt") is not None:
            sc = Scenario(
                name=str(req.get("run_id") or "custom_probe"),
                rung=str(req.get("rung") or "Custom Probe"),
                description=str(req.get("description") or "Custom minimal-pair or cross-game probe"),
                system_prompt=str(req.get("custom_system_prompt") or ""),
                user_prompt=str(req["custom_user_prompt"]),
                expected_tools=list(req.get("expected_tools") or []),
                gold_hint=str(req.get("gold_hint") or ""),
                game=None,
                episode_key=None,
                pv={},
                legal_actions=[],
            )
        else:
            sc = build_scenario(str(req["scenario"]))

        ns = argparse.Namespace(
            scenario=sc.name,
            run_id=req.get("run_id"),
            stock=False,
            adapter_dir=DEFAULT_R3_ADAPTER,
            r3_scale=1.0,
            r3_drop_layers="",
            edit_pt=edit_pts,
            probe_prefix=req.get("probe_prefix"),
            probe_step=req.get("probe_step"),
            probe_append_toks=req.get("probe_append_toks"),
            force_prefix=req.get("force_prefix"),
            force_append_toks=req.get("force_append_toks"),
            skip_gen=bool(req.get("skip_gen", False)),
            target_tok=req.get("target_tok"),
            foil_tok=req.get("foil_tok"),
            max_new_tokens=int(req.get("max_new_tokens", 240)),
            no_snapshot=bool(req.get("no_snapshot", False)),
            gpu_duty_frac=float(req.get("gpu_duty_frac", 0.35)),
            enable_thinking=bool(req.get("enable_thinking", False)),
        )
        res = run_microscope_on_model(
            self.model,
            self.tok,
            self.r3_deltas_cpu,
            self.current_load_meta(swap_sec),
            sc,
            ns,
            self.device,
        )
        time.sleep(0.05)
        return res

    @torch.no_grad()
    def handle_fast_probe(self, req: dict[str, Any]) -> dict[str, Any]:
        """Fast (~0.7s) CUDA-graphed greedy probe with optional force_prefix & real jackdaw step check."""
        edit_pts = [str(x).strip() for x in (req.get("edit_pts") or []) if str(x).strip()]
        swap_sec = self.set_edits(edit_pts)
        if self.cg_decoder is not None:
            self.cg_decoder.reset_drafter()

        sc = _build_replay_scenario(
            replay_jsonl=str(req["replay_jsonl"]),
            replay_turn=int(req["replay_turn"]),
        )
        if req.get("user_prompt_replace"):
            up = sc.user_prompt
            for old_s, new_s in req["user_prompt_replace"]:
                if old_s not in up:
                    raise ValueError(f"user_prompt_replace target not found: {old_s[:80]!r}")
                up = up.replace(old_s, new_s, 1)
            sc.user_prompt = up

        force_pfx = str(req.get("force_prefix") or "")
        prompt_str = _format_chat_prompt(self.tok, sc.system_prompt, sc.user_prompt) + force_pfx
        in_ids = self.tok(prompt_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device)
        max_new_tokens = int(req.get("max_new_tokens", 240))
        t0 = time.perf_counter()
        if (
            self.cg_decoder is not None
            and int(in_ids.shape[1]) + max_new_tokens + self.cg_decoder.M <= self.cg_decoder.max_cache_len
        ):
            gen_ids = self.cg_decoder.generate_greedy(in_ids, max_new_tokens=max_new_tokens, phase=str(sc.pv.get("phase") or ""), update_drafter=False)
            torch.cuda.synchronize()
        else:
            out = self.model.generate(input_ids=in_ids, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=self.eos_ids, pad_token_id=self.tok.pad_token_id)
            gen_ids = out[0, int(in_ids.shape[1]):].tolist()
        dt = time.perf_counter() - t0
        raw_tail = self.tok.decode(gen_ids, skip_special_tokens=True)
        raw_out = force_pfx + raw_tail
        pr = parse_tool_call(raw_out, sc.pv, sc.legal_actions, enable_macros=True)
        step_ok = False
        step_msg = ""
        if pr.legal_ok and pr.vanilla_actions:
            try:
                for va in pr.vanilla_actions:
                    sc.game.step(va)
                pv_after = sc.game.player_view(sc.episode_key)
                step_ok = True
                step_msg = f"STEPPED_OK -> phase={pv_after.get('phase')} $={(pv_after.get('game') or {}).get('dollars')} last={pv_after.get('last_score')}"
            except Exception as exc:
                step_msg = f"STEP_EXCEPTION: {exc}"
        else:
            step_msg = f"ILLEGAL: {pr.error_type}: {pr.error_msg}"
        return {
            "swap_sec": swap_sec,
            "gen_sec": round(dt, 3),
            "gen_toks": len(gen_ids),
            "format_ok": bool(pr.format_ok),
            "legal_ok": bool(pr.legal_ok),
            "tool_name": pr.tool_name,
            "arguments": pr.arguments,
            "error_type": pr.error_type,
            "error_msg": pr.error_msg,
            "step_ok": step_ok,
            "step_msg": step_msg,
            "raw_output": raw_out,
        }

    @torch.no_grad()
    def handle_english_gate(self, req: dict[str, Any]) -> dict[str, Any]:
        """Run official Spec 4.3 English compliance gate (16-sent neutral_ppl + full-vocab KL vs Stock + 5-prompt chat)."""
        edit_pts = [str(x).strip() for x in (req.get("edit_pts") or []) if str(x).strip()]
        swap_sec = self.set_edits(edit_pts)
        run_chat = bool(req.get("run_chat", True))
        ref_path = Path(req.get("ref_logits_path") or DEFAULT_REF_LOGPROBS_PATH)

        if not hasattr(self, "_stock_ref_logprobs") or self._stock_ref_logprobs is None:
            self._stock_ref_logprobs = torch.load(ref_path, map_location="cpu", weights_only=True) if ref_path.exists() else None
            # Compute exact stock baseline perplexity directly from cached stock logprobs
            self._stock_baseline_ppl = None
            if self._stock_ref_logprobs is not None:
                tot_nll, tot_toks = 0.0, 0
                for idx, sent in enumerate(NEUTRAL_SENTENCES):
                    if idx >= len(self._stock_ref_logprobs):
                        break
                    enc = self.tok(sent, return_tensors="pt", add_special_tokens=True)
                    tgts = enc["input_ids"][0, 1:]
                    ref_lp = self._stock_ref_logprobs[idx].float()
                    if ref_lp.shape[0] == tgts.shape[0]:
                        tot_nll += float((-ref_lp.gather(-1, tgts.unsqueeze(-1)).squeeze(-1)).sum().item())
                        tot_toks += int(tgts.numel())
                if tot_toks > 0:
                    self._stock_baseline_ppl = math.exp(tot_nll / tot_toks)

        neutral_res = evaluate_neutral_ppl(
            self.model,
            self.tok,
            device=self.device,
            ref_logprobs=self._stock_ref_logprobs,
            ref_logits_path=None,
            stock_baseline_ppl=self._stock_baseline_ppl,
        )
        chat_res = None
        if run_chat:
            orig_pside = getattr(self.tok, "padding_side", "right")
            try:
                chat_res = evaluate_chat_sanity(
                    self.model,
                    self.tok,
                    device=self.device,
                    max_new_tokens=int(req.get("max_new_tokens", 96)),
                )
            finally:
                self.tok.padding_side = orig_pside
        gate = evaluate_language_gate(neutral_res, chat_res)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {
            "swap_sec": swap_sec,
            "edit_pts": edit_pts,
            "stock_baseline_ppl": self._stock_baseline_ppl,
            "neutral_ppl": neutral_res,
            "chat_sanity": chat_res,
            "language_gate": gate,
        }

    @torch.no_grad()
    def handle_episode(self, req: dict[str, Any]) -> dict[str, Any]:
        edit_pts = [str(x).strip() for x in (req.get("edit_pts") or []) if str(x).strip()]
        swap_sec = self.set_edits(edit_pts)
        if self.cg_decoder is not None:
            self.cg_decoder.reset_drafter()

        seed = str(req.get("seed", "BENCHMRK"))
        run_id = str(req.get("run_id") or f"bench_{seed}_{int(time.time())}")
        max_new_tokens = int(req.get("max_new_tokens", 288))
        max_turns = int(req.get("max_turns", 2000))
        turn_sleep = float(req.get("turn_sleep_sec", 0.12))
        gpu_duty_frac = float(req.get("gpu_duty_frac", 0.40))
        use_cudagraph = bool(req.get("use_cudagraph", gpu_duty_frac >= 0.99))
        thermal_pace = bool(req.get("thermal_pace", use_cudagraph))
        abort_path = RPC_DIR / "abort.flag"
        if abort_path.exists():
            abort_path.unlink()

        BENCH_DIR.mkdir(parents=True, exist_ok=True)
        jsonl_path = BENCH_DIR / f"{run_id}.jsonl"
        txt_path = BENCH_DIR / f"{run_id}.txt"

        resume_jsonl = req.get("resume_from_jsonl")
        fork_meta: dict[str, Any] | None = None
        replay_turns_data: list[dict[str, Any]] = []
        deck = "b_red"
        stake = 1

        if resume_jsonl:
            rp = Path(str(resume_jsonl))
            recs = [json.loads(line) for line in rp.read_text(encoding="utf-8").splitlines() if line.strip()]
            r_hdr = next(r for r in recs if r.get("type") == "episode_header")
            r_turns = [r for r in recs if r.get("type") == "turn"]
            r_sum = next((r for r in recs if r.get("type") in ("episode_footer", "episode_summary")), None)
            seed = str(r_hdr["seed"])
            deck = str(r_hdr.get("deck", "b_red"))
            stake = int(r_hdr.get("stake", 1))

            if req.get("resume_turn") is not None:
                fork_turn = int(req["resume_turn"])
            else:
                if req.get("resume_ante") is not None:
                    target_ante = max(1, int(req["resume_ante"]))
                else:
                    offset = int(req.get("resume_before_loss_antes", 1))
                    prev_final_ante = int(
                        (r_sum or {}).get("final_ante")
                        or (r_turns[-1].get("ante", 1) if r_turns else 1)
                    )
                    target_ante = max(1, prev_final_ante - offset)
                fork_turn = next(
                    (i for i, tr in enumerate(r_turns) if int(tr.get("ante", 1)) >= target_ante),
                    0,
                )
            fork_turn = max(0, min(fork_turn, len(r_turns)))
            replay_turns_data = r_turns[:fork_turn]
            expected_hash = (
                str(r_turns[fork_turn].get("state_hash_before") or "")
                if fork_turn < len(r_turns)
                else ""
            )
            fork_meta = {
                "source_jsonl": str(resume_jsonl),
                "fork_turn": fork_turn,
                "expected_hash": expected_hash,
            }

        env = HumanBalatroEnv(
            back=deck,
            stake=stake,
            endless=True,
            max_turns=max_turns,
            invalid_action_mode="retry_then_forfeit",
            auto_advance_cashout=True,
            enable_macros=True,
        )
        obs = env.reset(
            seed=seed,
            run_id=run_id,
            model_id="Qwen/Qwen3.5-2B+rung3_tm_v2_wsp_a60+0SGD",
            checkpoint_path=",".join(edit_pts) if edit_pts else "rung3_tm_v2_wsp_a60",
            decoding={"temperature": 0.0, "top_p": 1.0, "max_new_tokens": max_new_tokens, "unconstrained": True},
        )

        replay_summary_lines: list[str] = []
        if fork_meta is not None:
            for r_idx, tr in enumerate(replay_turns_data):
                raw_r = str(tr["raw_model_output"])
                r_out = env.step(raw_r)
                obs = r_out.observation
                pr_r = r_out.parse_result
                if self.cg_decoder is not None:
                    self.cg_decoder.drafter.add_history(
                        self.tok.encode(raw_r, add_special_tokens=False),
                        phase=str(tr.get("phase") or ""),
                    )
                replay_summary_lines.append(
                    f"  [REPLAY T{r_idx:03d}] A{tr.get('ante')} R{tr.get('round')} {tr.get('phase')} -> "
                    f"{pr_r.tool_name} {pr_r.arguments}"
                )
            if fork_meta["expected_hash"] and env.state_hash != fork_meta["expected_hash"]:
                raise RuntimeError(
                    f"Fork hash mismatch at turn {fork_meta['fork_turn']}: "
                    f"got {env.state_hash} != {fork_meta['expected_hash']}"
                )
            pv_fork = env.player_view
            fork_meta["fork_ante"] = int((pv_fork.get("game") or {}).get("ante", 1))
            fork_meta["fork_round"] = int((pv_fork.get("game") or {}).get("round", 0))
            fork_meta["fork_phase"] = str(pv_fork.get("phase") or "")
            fork_meta["verified_hash"] = env.state_hash[:12]
            print(
                f"[{run_id}] FORKED from {Path(fork_meta['source_jsonl']).name} @ "
                f"T{fork_meta['fork_turn']:03d} A{fork_meta['fork_ante']} R{fork_meta['fork_round']} "
                f"{fork_meta['fork_phase']} (hash={fork_meta['verified_hash']})",
                flush=True,
            )

        fork_banner = (
            f" (FORKED from {Path(fork_meta['source_jsonl']).name} @ T{fork_meta['fork_turn']:03d} "
            f"A{fork_meta['fork_ante']} R{fork_meta['fork_round']} {fork_meta['fork_phase']})"
            if fork_meta is not None
            else ""
        )
        txt_path.write_text(
            f"=== LIVE STREAMING PLAYTHROUGH :: {run_id} (seed={seed}{fork_banner}, IN PROGRESS) ===\n",
            encoding="utf-8",
        )

        turn_logs: list[str] = []
        if replay_summary_lines:
            turn_logs.append(
                f"--- REPLAYED PREFIX ({len(replay_summary_lines)} turns from {fork_meta['source_jsonl']}, "
                f"hash_verified={fork_meta['verified_hash']}) ---\n"
                + "\n".join(replay_summary_lines)
            )
        total_gen_sec = 0.0
        total_gen_toks = 0
        total_verify_steps = 0
        prefix_str = _format_chat_prompt(self.tok, env.system_prompt, "X").split("X")[0]
        prefix_len_hint = int(len(self.tok.encode(prefix_str, add_special_tokens=False)))
        turn_idx = len(replay_turns_data)
        live_turns = 0
        live_legal_turns = 0
        live_invalid_turns = 0
        retry_idx = 0

        while not env.done:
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

            prompt_str = _format_chat_prompt(self.tok, env.system_prompt, obs)
            enc = self.tok(prompt_str, return_tensors="pt").to(self.device)
            in_len = int(enc["input_ids"].shape[1])

            t0 = time.perf_counter()
            if (
                use_cudagraph
                and self.cg_decoder is not None
                and in_len + max_new_tokens + self.cg_decoder.M <= self.cg_decoder.max_cache_len
            ):
                gen_ids = self.cg_decoder.generate_greedy(
                    enc["input_ids"],
                    max_new_tokens=max_new_tokens,
                    phase=phase,
                    prefix_len_hint=prefix_len_hint,
                )
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                total_gen_sec += dt
                total_verify_steps += int(self.cg_decoder.last_stats.get("verify_steps", 0))
            else:
                stop_list = (
                    StoppingCriteriaList([GentleDutyCycleCriteria(target_gpu_frac=gpu_duty_frac)])
                    if gpu_duty_frac < 0.99
                    else None
                )
                gen_out = self.model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    eos_token_id=self.eos_ids,
                    pad_token_id=self.tok.pad_token_id,
                    stopping_criteria=stop_list,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                total_gen_sec += dt
                gen_ids = gen_out[0, in_len:].tolist()
                del gen_out

            total_gen_toks += len(gen_ids)
            raw_out = self.tok.decode(gen_ids, skip_special_tokens=True)
            del enc

            outcome = env.step(
                raw_out,
                prompt_tokens=in_len,
                completion_tokens=len(gen_ids),
            )

            pr = outcome.parse_result
            score_str = ""
            if outcome.hand_score is not None:
                sd = outcome.record.get("score_delta") or {}
                score_str = f" | HAND_SCORE={sd.get('hand_type')} {sd.get('chips')}x{sd.get('mult')}={sd.get('total_str')}"
            err_str = f" | ERR={pr.error_type}: {pr.error_msg}" if not outcome.legal_ok else ""
            b_str = f"{b_info.get('name', '?')}({b_info.get('chips', '?')})" if b_info else "-"
            chips_now = g_info.get("chips", 0)

            block = [
                "-" * 96,
                f"TURN {turn_idx:03d} (retry={retry_idx}) | A{ante} R{rnd} | phase={phase} | ${dol} | "
                f"score={chips_now}/{b_str} | H={cur.get('hands_left', '-')} D={cur.get('discards_left', '-')} | "
                f"gen={dt:.2f}s ({len(gen_ids)} tok)",
                f"Jokers={jokers} | Cons={cons} | Hash={outcome.state_hash_before[:12]}",
                "[OBS]",
                obs.rstrip(),
                "[RAW OUTPUT]",
                raw_out.rstrip(),
                f"[RESULT] legal={outcome.legal_ok} tool={pr.tool_name} args={pr.arguments}{score_str}{err_str}",
            ]
            block_str = "\n".join(block)
            turn_logs.append(block_str)
            with txt_path.open("a", encoding="utf-8") as live_f:
                live_f.write(block_str + "\n")
                live_f.flush()
            print(
                f"[{run_id}] T{turn_idx:03d} A{ante} R{rnd} {phase} ${dol} | "
                f"legal={outcome.legal_ok} {pr.tool_name} {pr.arguments}{score_str}{err_str} | "
                f"{dt:.2f}s ({len(gen_ids)} tok, {len(gen_ids)/max(dt,1e-6):.0f} tok/s)",
                flush=True,
            )

            live_turns += 1
            if outcome.legal_ok:
                live_legal_turns += 1
                retry_idx = 0
            else:
                live_invalid_turns += 1
                retry_idx += 1
            turn_idx += 1
            obs = outcome.observation

            if abort_path.exists():
                abort_path.unlink(missing_ok=True)
                print(f"[{run_id}] ABORTED cleanly at turn {turn_idx} via abort.flag", flush=True)
                break

            # Yield gently to desktop compositor / cool GPU between turns!
            _thermal_breather(turn_sleep, thermal_pace=thermal_pace)

        summary = env.finalize_episode(transcript_path=jsonl_path)
        fork_line = (
            f"Forked From   : {fork_meta['source_jsonl']} @ T{fork_meta['fork_turn']:03d} "
            f"(A{fork_meta['fork_ante']} R{fork_meta['fork_round']} {fork_meta['fork_phase']}, hash={fork_meta['verified_hash']})"
            if fork_meta is not None
            else "Forked From   : none (full fresh episode from Ante 1)"
        )
        header_lines = [
            "=" * 96,
            f"BENCHMRK {'FORKED' if fork_meta is not None else 'FULL'} PLAYTHROUGH LOG :: {run_id}",
            "=" * 96,
            f"Seed          : {summary.seed} (Red Deck, White Stake, Endless, VANILLA)",
            fork_line,
            f"Edits         : {json.dumps(self.active_applied_edits)}",
            f"Swap Sec      : {swap_sec}s | Total Gen GPU Sec: {total_gen_sec:.2f}s ({total_gen_toks} toks across {live_turns} live turns; {summary.total_model_turns} total incl replay)",
            f"Outcome       : termination={summary.termination_reason} | final_ante={summary.final_ante} | "
            f"blinds_beaten={summary.blinds_beaten} | won_ante8={summary.won_ante8}",
            f"Best Hand     : {summary.best_hand_str} (turn={summary.best_hand_turn_idx})",
            f"Legality      : live={live_legal_turns}/{live_turns} (invalid={live_invalid_turns}) | "
            f"overall={summary.legal_turns}/{summary.total_model_turns} | errors={summary.error_breakdown}",
            "=" * 96,
            "",
        ]
        txt_path.write_text("\n".join(header_lines + turn_logs) + "\n", encoding="utf-8")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "run_id": run_id,
            "seed": summary.seed,
            "forked_from": fork_meta,
            "txt_path": str(txt_path),
            "jsonl_path": str(jsonl_path),
            "swap_sec": swap_sec,
            "total_gen_sec": round(total_gen_sec, 2),
            "total_gen_toks": total_gen_toks,
            "tok_per_sec": round(total_gen_toks / max(total_gen_sec, 1e-6), 1),
            "toks_per_verify_step": round(total_gen_toks / max(total_verify_steps, 1), 2) if total_verify_steps > 0 else 1.0,
            "termination_reason": summary.termination_reason,
            "final_ante": summary.final_ante,
            "blinds_beaten": summary.blinds_beaten,
            "won_ante8": summary.won_ante8,
            "best_hand_str": summary.best_hand_str,
            "live_turns": live_turns,
            "live_legal_turns": live_legal_turns,
            "live_invalid_turns": live_invalid_turns,
            "total_turns": summary.total_model_turns,
            "legal_turns": summary.legal_turns,
            "invalid_turns": summary.invalid_turns,
            "error_breakdown": summary.error_breakdown,
        }


def main() -> None:
    _set_below_normal_priority()
    RPC_DIR.mkdir(parents=True, exist_ok=True)
    for stale in (REQ_PATH, RESP_PATH, READY_PATH):
        if stale.exists():
            stale.unlink()

    sess = ResidentModelSession()
    _atomic_write_json(
        READY_PATH,
        {
            "pid": os.getpid(),
            "status": "ready",
            "initial_load_sec": sess.base_meta.get("load_sec", 0.0),
            "device": sess.device,
        },
    )
    print(f"RESIDENT_READY pid={os.getpid()} load={sess.base_meta.get('load_sec', 0.0)}s", flush=True)

    while True:
        if not REQ_PATH.exists():
            time.sleep(0.15)
            continue
        try:
            raw_text = REQ_PATH.read_text(encoding="utf-8")
            req = json.loads(raw_text)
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
            print("RESIDENT_SHUTDOWN", flush=True)
            break

        try:
            if cmd == "ping":
                res = {"pong": True, "pid": os.getpid()}
            elif cmd == "dump_mlp_neurons":
                edit_pts = [str(x).strip() for x in (req.get("edit_pts") or []) if str(x).strip()]
                sess.set_edits(edit_pts)
                li = int(req.get("layer", 23))
                idxs = [int(x) for x in req["neuron_indices"]]
                out_path = Path(req["out_path"])
                out_path.parent.mkdir(parents=True, exist_ok=True)
                mlp = sess.model.model.layers[li].mlp
                if hasattr(mlp, "gate_up_proj"):
                    inter = int(mlp.inter)
                    wg = mlp.gate_up_proj.weight.data[:inter][idxs].detach().cpu().float()
                    wu = mlp.gate_up_proj.weight.data[inter:][idxs].detach().cpu().float()
                else:
                    wg = mlp.gate_proj.weight.data[idxs].detach().cpu().float()
                    wu = mlp.up_proj.weight.data[idxs].detach().cpu().float()
                wd = mlp.down_proj.weight.data[:, idxs].detach().cpu().float()
                torch.save({"layer": li, "indices": idxs, "W_gate": wg, "W_up": wu, "W_down": wd}, out_path)
                res = {"out_path": str(out_path), "n": len(idxs)}
            elif cmd == "dump_attn_kv":
                edit_pts = [str(x).strip() for x in (req.get("edit_pts") or []) if str(x).strip()]
                sess.set_edits(edit_pts)
                layers = [int(x) for x in req.get("layers", [19, 23])]
                out_path = Path(req["out_path"])
                out_path.parent.mkdir(parents=True, exist_ok=True)
                if req.get("replay_jsonl"):
                    sc = _build_replay_scenario(
                        replay_jsonl=str(req["replay_jsonl"]),
                        replay_turn=int(req["replay_turn"]),
                    )
                    if req.get("user_prompt_replace"):
                        up = sc.user_prompt
                        for old_s, new_s in req["user_prompt_replace"]:
                            if old_s not in up:
                                raise ValueError(f"user_prompt_replace target not found: {old_s[:80]!r}")
                            up = up.replace(old_s, new_s, 1)
                        sc.user_prompt = up
                else:
                    sc = Scenario(
                        name=str(req.get("run_id") or "custom"),
                        rung="custom", description="custom",
                        system_prompt=str(req.get("custom_system_prompt") or ""),
                        user_prompt=str(req["custom_user_prompt"]),
                        expected_tools=[], gold_hint="", game=None, episode_key=None, pv={}, legal_actions=[],
                    )
                base_prompt_str = _format_chat_prompt(sess.tok, sc.system_prompt, sc.user_prompt)
                chunks = req.get("probe_prefix_chunks")
                if chunks is not None:
                    id_list = sess.tok(base_prompt_str, add_special_tokens=False)["input_ids"]
                    for ch in chunks:
                        if ch:
                            id_list.extend(sess.tok(str(ch), add_special_tokens=False)["input_ids"])
                    in_ids = torch.tensor([id_list], dtype=torch.long, device=sess.device)
                else:
                    prompt_str = base_prompt_str + str(req.get("probe_prefix") or "")
                    in_ids = sess.tok(prompt_str, return_tensors="pt", add_special_tokens=False)["input_ids"].to(sess.device)
                tok_strs = [sess.tok.decode([int(i)]) for i in in_ids[0].tolist()]
                cap: dict[int, dict[str, torch.Tensor]] = {}
                hooks = []
                for li in layers:
                    layer_mod = sess.model.model.layers[li]
                    attn_mod = layer_mod.self_attn
                    def _mk(idx, am):
                        def _hk(_m, _inp, out):
                            h = out[0] if isinstance(out, tuple) else out  # [1, T, 2048]
                            with torch.no_grad():
                                if hasattr(am, "qkv_proj"):
                                    qkv = am.qkv_proj(h)
                                    q0, k0, v0 = int(am.q_out), int(am.k_out), int(am.v_out)
                                    q_raw = qkv[..., :q0]
                                    k_raw = qkv[..., q0:q0 + k0]
                                    v_raw = qkv[..., q0 + k0:q0 + k0 + v0]
                                else:
                                    q_raw = am.q_proj(h)
                                    k_raw = am.k_proj(h)
                                    v_raw = am.v_proj(h)
                                T = h.shape[1]
                                hd = int(am.head_dim)
                                q_sp, g_sp = torch.chunk(q_raw.view(1, T, -1, hd * 2), 2, dim=-1)
                                q_n = am.q_norm(q_sp[0, -1])  # [8, 256]
                                k_n = am.k_norm(k_raw.view(1, T, -1, hd)[0])  # [T, 2, 256]
                                v_t = v_raw.view(1, T, -1, hd)[0]  # [T, 2, 256]
                                cap[idx] = {
                                    "h_in_last": h[0, -1].detach().cpu().to(torch.bfloat16),
                                    "Q_norm_last": q_n.detach().cpu().to(torch.bfloat16),
                                    "gate_last": g_sp[0, -1].detach().cpu().to(torch.bfloat16),
                                    "K_norm_all": k_n.detach().cpu().to(torch.bfloat16),
                                    "V_all": v_t.detach().cpu().to(torch.bfloat16),
                                    "q_norm_w": am.q_norm.weight.detach().cpu().float(),
                                    "k_norm_w": am.k_norm.weight.detach().cpu().float(),
                                }
                        return _hk
                    def _mk_mlp(idx):
                        def _hk_m(_m, _inp, out):
                            h = out[0] if isinstance(out, tuple) else out
                            cap.setdefault(idx, {})["mlp_in_last"] = h[0, -1].detach().cpu().to(torch.bfloat16)
                        return _hk_m
                    hooks.append(layer_mod.input_layernorm.register_forward_hook(_mk(li, attn_mod)))
                    hooks.append(layer_mod.post_attention_layernorm.register_forward_hook(_mk_mlp(li)))
                try:
                    with torch.no_grad():
                        sess.model(input_ids=in_ids, use_cache=False)
                finally:
                    for hk in hooks:
                        hk.remove()
                torch.save({"tok_strs": tok_strs, "layers": cap}, out_path)
                res = {"out_path": str(out_path), "seq_len": len(tok_strs), "layers": layers}
            elif cmd == "microscope":
                res = sess.handle_microscope(req)
            elif cmd == "fast_probe":
                res = sess.handle_fast_probe(req)
            elif cmd == "english_gate":
                res = sess.handle_english_gate(req)
            elif cmd == "episode":
                res = sess.handle_episode(req)
            else:
                raise ValueError(f"Unknown cmd: {cmd}")
            _atomic_write_json(RESP_PATH, {"req_id": req_id, "ok": True, "cmd": cmd, "result": res})
            print(f"DONE req={req_id} cmd={cmd} run={res.get('run_id', '-')}", flush=True)
        except Exception as exc:
            import traceback

            _atomic_write_json(
                RESP_PATH,
                {"req_id": req_id, "ok": False, "cmd": cmd, "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()},
            )
            print(f"ERR req={req_id} cmd={cmd}: {type(exc).__name__}: {exc}", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
