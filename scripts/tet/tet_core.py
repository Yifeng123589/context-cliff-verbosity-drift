"""Track-Every-Token (TET) v2.0 Core Engine — Residual-Stream Takeover & Cross-Model White-Box Tracer.

Designed to answer the central mechanistic question across model scales & families
(Qwen2.5-0.5B/1.5B/3B/7B/14B vs. Meta-Llama-3.1-8B-Instruct):
  "Attention dilution at long context is universal — AFTER attention is diluted,
   WHO takes over the residual stream (Attention vs. MLP boilerplate prior),
   at WHICH relative depth, and WHY do 7B/14B drift while 3B and Llama-3.1-8B resist?"

Key v2.0 upgrades over v1.0:
  1. Hybrid SDPA Prefill + Eager Step-0/Decode (auto-detected): 5x-10x faster & zero O(T^2) VRAM
     at 16k-30k tokens on 7B / Llama-8B / 14B, while preserving 100% exact (L, H, T_ctx) attention
     on EVERY generated token INCLUDING Step 0!
  2. Ultra-lightweight `--profile takeover` (~200-400 KB per 30k run vs. 1.5 GB in v1 full):
     saves streaming steps.jsonl + compact step0_vectors.pt (for 512-vs-30k residual bifurcation
     analysis) + head_zone_mass.pt — run 50 items x 4 models and download the entire suite in <1 min!
  3. Residual-Stream Takeover Telemetry at every step & layer:
     - Exact additive Contrastive DLA onto 5 targets:
         [chosen, runner_up (Top1-Top2 margin), eos (<|im_end|>/<|eot_id|>), gold_tok0, boilerplate_top]
     - Exact scalar rollups: sum_attn_chosen, sum_mlp_chosen, mlp_takeover_index,
       sum_attn_gold, sum_mlp_boiler, attn_vs_mlp_margin
     - Attention-MLP Tug-of-War Cosine: cos(attn_out[l], mlp_out[l]) & ||mlp||/||attn|| ratio
     - 10-bin depth-normalized profiles (0%..100%) to overlay 24L/28L/32L/36L/48L models directly!
  4. Native Qwen2.5 + Llama-3.1 support (smart Instruct EOS selection: <|im_end|> / <|eot_id|>).
"""
from __future__ import annotations

import gc
import inspect
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from safetensors.torch import save_file as _save_safetensors
    HAS_SAFETENSORS = True
except Exception:
    HAS_SAFETENSORS = False


ZONES = [
    "bos_sink",
    "chat_template",
    "system",
    "evidence",
    "distractor",
    "question",
    "tail_instr",
    "generated",
    "other",
]
ZONE_TO_IDX = {z: i for i, z in enumerate(ZONES)}

# Canonical UNPROMPTED boilerplate opener banks (excludes schema prefixes like "答案"/"Answer")
BOILERPLATE_OPENERS_ZH = [
    "根据", "依据", "按照", "材料", "上述", "从", "在", "这篇", "该", "由", "据", "综合",
]
BOILERPLATE_OPENERS_EN = [
    "Based", "According", "The", "In", "From", "As", "Based on", "It", "Per",
]


@dataclass
class TraceConfig:
    """Controls storage granularity and white-box observables."""

    max_new_tokens: int = 64
    do_sample: bool = False
    temperature: float = 1.0
    top_p: float = 1.0
    top_k_final: int = 20
    top_k_layer: int = 3
    top_k_neurons: int = 12
    top_k_attn_tokens: int = 6
    neuron_active_thresh: float = 0.1
    lang: str = "zh"  # "zh" or "en" (selects boilerplate bank)

    # Prefill strategy
    attn_mode: str = "auto"  # auto (hybrid sdpa->eager if supported else chunked eager), hybrid, eager
    prefill_full_attn_max: int = 1536
    prefill_chunk_size: int = 512

    # Storage switches
    save_prefill_jsonl: bool = False  # huge at 30k (~4MB/run); enabled in 'full'/'extreme', off in 'takeover'
    save_step0_vectors: bool = True   # tiny (~150-300 KB): Step-0 (L+1,D) resid + (L,D) attn/mlp for bifurcation!
    save_head_zone_mass: bool = True  # tiny (~50-200 KB): (G, L, H, Z) float16
    save_tensors: bool = False        # bulk raw tensors (prefill/decode hidden, attn, mlp_act)
    tensor_dtype: str = "float16"
    tensor_format: str = "auto"
    save_prefill_hidden: bool = False
    save_prefill_sublayers: bool = False
    save_prefill_attn: bool = False
    force_full_prefill_attn: bool = False
    save_prefill_mlp_act: bool = False
    save_decode_hidden: bool = False
    save_decode_sublayers: bool = False
    save_decode_mlp_act: bool = False
    save_decode_attn: bool = False
    save_full_decode_logits: bool = False
    record_mlp_neurons_json: bool = True  # lightweight per-step top-k neuron summary in steps.jsonl

    watch_strings: list[str] = field(default_factory=lambda: ["\n"])


def build_profile_config(profile: str, **overrides: Any) -> TraceConfig:
    """Storage & speed profiles:
      - 'takeover' (v2 DEFAULT): Ultra-fast & tiny (~200-400 KB/run even at 30k on 7B/Llama-8B!).
          Hybrid SDPA prefill + exact Step-0/decode eager attention + full Contrastive DLA +
          Attn-MLP tug-of-war + 10-bin depth profiles + step0_vectors + head_zone_mass.
      - 'compact'  : Like takeover + full decode_attn_weights (G, L, H, T_max).
      - 'full'     : v1-style full lossless decode tensors + prefill hidden/sublayers + prefill attn (<=1536).
      - 'extreme'  : Everything in 'full' + prefill MLP neurons + full vocab decode logits.
    """
    cfg = TraceConfig()
    if profile == "takeover":
        cfg.save_prefill_jsonl = False
        cfg.save_step0_vectors = True
        cfg.save_head_zone_mass = True
        cfg.save_tensors = False
    elif profile == "compact":
        cfg.save_prefill_jsonl = True
        cfg.save_step0_vectors = True
        cfg.save_head_zone_mass = True
        cfg.save_tensors = True
        cfg.save_decode_attn = True
    elif profile == "full":
        cfg.save_prefill_jsonl = True
        cfg.save_step0_vectors = True
        cfg.save_head_zone_mass = True
        cfg.save_tensors = True
        cfg.save_prefill_hidden = True
        cfg.save_prefill_sublayers = True
        cfg.save_prefill_attn = True
        cfg.save_decode_hidden = True
        cfg.save_decode_sublayers = True
        cfg.save_decode_mlp_act = True
        cfg.save_decode_attn = True
    elif profile == "extreme":
        cfg = build_profile_config("full")
        cfg.save_prefill_mlp_act = True
        cfg.save_full_decode_logits = True
    else:
        raise ValueError(f"Unknown profile: {profile!r}. Expected 'takeover', 'compact', 'full', or 'extreme'.")

    for k, v in overrides.items():
        if v is not None and hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


def _to_storage_dtype(t: torch.Tensor, dtype_name: str) -> torch.Tensor:
    if dtype_name == "bfloat16":
        return t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    t_f32 = torch.clamp(t.detach().float(), min=-65500.0, max=65500.0)
    return t_f32.to(device="cpu", dtype=torch.float16).contiguous()


def _bin_10(vals: list[float]) -> list[float]:
    """Resample any L-length layer curve (L=24/28/32/36/48) into 10 uniform depth bins [0..1]."""
    n = len(vals)
    if n == 0:
        return [0.0] * 10
    out: list[float] = []
    for b in range(10):
        lo = (b * n) / 10.0
        hi = ((b + 1) * n) / 10.0
        i0 = int(math.floor(lo))
        i1 = max(i0 + 1, int(math.ceil(hi)))
        sl = vals[i0 : min(i1, n)]
        out.append(round(sum(sl) / len(sl), 4) if sl else 0.0)
    return out


def _find_all_spans(haystack: str, needle: str) -> list[tuple[int, int]]:
    if not needle:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    while True:
        idx = haystack.find(needle, start)
        if idx == -1:
            break
        spans.append((idx, idx + len(needle)))
        start = idx + len(needle)
    return spans


def tag_prompt_tokens(
    tokenizer: AutoTokenizer,
    prompt_text: str,
    zone_texts: dict[str, list[str]] | None = None,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Tokenize prompt_text and assign every token a semantic zone based on character spans."""
    enc = tokenizer(prompt_text, add_special_tokens=False, return_offsets_mapping=True)
    input_ids: list[int] = enc["input_ids"]
    offsets: list[tuple[int, int]] = enc["offset_mapping"]

    n_chars = len(prompt_text)
    char_zone = ["other"] * n_chars

    for marker in (
        "<|im_start|>system\n",
        "<|im_start|>user\n",
        "<|im_start|>assistant\n",
        "<|im_end|>\n",
        "<|im_end|>",
        "<|begin_of_text|>",
        "<|start_header_id|>system<|end_header_id|>\n\n",
        "<|start_header_id|>user<|end_header_id|>\n\n",
        "<|start_header_id|>assistant<|end_header_id|>\n\n",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|eot_id|>",
        "<bos>",
        "<start_of_turn>user\n",
        "<start_of_turn>model\n",
        "<end_of_turn>\n",
        "<end_of_turn>",
    ):
        for s, e in _find_all_spans(prompt_text, marker):
            for i in range(s, e):
                char_zone[i] = "chat_template"

    # Paint broad zones first; higher-priority zones overwrite (evidence > tail_instr > question > system > distractor)
    paint_order = ["distractor", "system", "question", "tail_instr", "evidence"]
    if zone_texts:
        for z in paint_order:
            for sub in zone_texts.get(z, []):
                for s, e in _find_all_spans(prompt_text, sub):
                    for i in range(s, e):
                        char_zone[i] = z

    # Identify leading prefix header tokens (e.g. pos 0..2 '<|im_start|>system\n' on Qwen2.5,
    # or pos 0..4 '<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n' on Llama-3.1)
    # so models whose attention sink shifts from pos=0 to pos=2 ('\n') are measured identically!
    token_records: list[dict[str, Any]] = []
    in_leading_prefix = True
    for idx, (tid, (cs, ce)) in enumerate(zip(input_ids, offsets)):
        tok_str = tokenizer.decode([tid], skip_special_tokens=False)
        if cs < ce and cs < n_chars:
            counts: dict[str, int] = {}
            for ci in range(cs, min(ce, n_chars)):
                cz = char_zone[ci]
                counts[cz] = counts.get(cz, 0) + 1
            raw_zone = max(counts.items(), key=lambda kv: kv[1])[0]
        else:
            raw_zone = "chat_template"

        if idx == 0:
            zone = "bos_sink"
        elif in_leading_prefix and idx <= 5 and raw_zone in ("chat_template", "other"):
            zone = "bos_sink"
        else:
            in_leading_prefix = False
            zone = raw_zone

        token_records.append(
            {
                "pos": idx,
                "token_id": int(tid),
                "text": tok_str,
                "char_span": [int(cs), int(ce)],
                "zone": zone,
                "zone_id": ZONE_TO_IDX.get(zone, ZONE_TO_IDX["other"]),
            }
        )
    return input_ids, token_records


class _LayerHookRecorder:
    """Attaches lightweight PyTorch hooks to every Transformer layer of a Qwen2/Llama model."""

    def __init__(self, model: AutoModelForCausalLM, capture_mlp_act: bool = True) -> None:
        self.model = model
        self.layers = model.model.layers
        self.num_layers = len(self.layers)
        self.capture_mlp_act = capture_mlp_act
        self.enabled = False
        self.handles: list[Any] = []
        self.reset_step()
        self._register()

    def reset_step(self) -> None:
        n = self.num_layers
        self.attn_out: list[torch.Tensor | None] = [None] * n
        self.mlp_out: list[torch.Tensor | None] = [None] * n
        self.mlp_act: list[torch.Tensor | None] = [None] * n
        self.resid_out: list[torch.Tensor | None] = [None] * n

    def _register(self) -> None:
        for l_idx, layer in enumerate(self.layers):

            def _make_attn_hook(idx: int):
                def _hook(_mod, _inp, out):
                    if not self.enabled:
                        return
                    t = out[0] if isinstance(out, tuple) else out
                    self.attn_out[idx] = t.detach()
                return _hook

            def _make_mlp_hook(idx: int):
                def _hook(_mod, _inp, out):
                    if not self.enabled:
                        return
                    t = out[0] if isinstance(out, tuple) else out
                    self.mlp_out[idx] = t.detach()
                return _hook

            def _make_down_pre_hook(idx: int):
                def _pre_hook(_mod, inp):
                    if not self.enabled or not self.capture_mlp_act:
                        return
                    self.mlp_act[idx] = inp[0].detach()
                return _pre_hook

            def _make_layer_hook(idx: int):
                def _hook(_mod, _inp, out):
                    if not self.enabled:
                        return
                    t = out[0] if isinstance(out, tuple) else out
                    self.resid_out[idx] = t.detach()
                return _hook

            # Gemma-2/3 applies post_attention_layernorm & post_feedforward_layernorm BEFORE adding to residual stream
            if hasattr(layer, "post_feedforward_layernorm") and hasattr(layer, "post_attention_layernorm"):
                self.handles.append(layer.post_attention_layernorm.register_forward_hook(_make_attn_hook(l_idx)))
                self.handles.append(layer.post_feedforward_layernorm.register_forward_hook(_make_mlp_hook(l_idx)))
            else:
                self.handles.append(layer.self_attn.register_forward_hook(_make_attn_hook(l_idx)))
                self.handles.append(layer.mlp.register_forward_hook(_make_mlp_hook(l_idx)))
            if hasattr(layer.mlp, "down_proj"):
                self.handles.append(layer.mlp.down_proj.register_forward_pre_hook(_make_down_pre_hook(l_idx)))
            self.handles.append(layer.register_forward_hook(_make_layer_hook(l_idx)))

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


def _parse_ver(v: str) -> tuple[int, int]:
    parts = v.split(".")
    try:
        return int(parts[0]), int(parts[1])
    except Exception:
        return (0, 0)


class TokenTracker:
    """Universal Qwen2.5 / Llama-3.1 white-box tracer with Hybrid SDPA->Eager acceleration."""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        dtype: str = "bfloat16",
        attn_mode: str = "auto",
    ) -> None:
        self.model_path = str(model_path)
        self.device = device if torch.cuda.is_available() else "cpu"
        torch_dtype = torch.bfloat16 if (dtype == "bfloat16" and self.device == "cuda") else torch.float32
        if dtype == "float16" and self.device == "cuda":
            torch_dtype = torch.float16
        self.torch_dtype = torch_dtype

        t0 = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)

        # Transformers >= 4.48 unifies attention classes and supports dynamic sdpa <-> eager switching!
        # Exception: architectures with attn_logit_softcapping (e.g. Gemma-2) MUST stay in eager mode so
        # tanh soft-capping is never silently skipped by SDPA kernels!
        cfg_pre = AutoConfig.from_pretrained(model_path, trust_remote_code=False)
        has_attn_softcap = getattr(cfg_pre, "attn_logit_softcapping", None) is not None
        tf_ver = _parse_ver(transformers.__version__)
        try_hybrid = (not has_attn_softcap) and (attn_mode in ("auto", "hybrid")) and (tf_ver >= (4, 48)) and (self.device == "cuda")
        init_attn = "sdpa" if try_hybrid else "eager"

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            attn_implementation=init_attn,
        ).to(self.device)
        self.model.eval()
        self.load_seconds = time.time() - t0

        # Verify dynamic sdpa <-> eager switching via a tiny 2-token dry run
        self.supports_dynamic_attn = False
        if try_hybrid:
            if self._verify_dynamic_eager_switch():
                self.supports_dynamic_attn = True
            else:
                print("[TET] Dynamic sdpa->eager switch unsupported; reloading in eager mode...", flush=True)
                del self.model
                gc.collect()
                torch.cuda.empty_cache()
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    torch_dtype=torch_dtype,
                    attn_implementation="eager",
                ).to(self.device)
                self.model.eval()

        cfg = self.model.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.hidden_size = int(cfg.hidden_size)
        self.num_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(getattr(cfg, "num_key_value_heads", self.num_heads))
        self.intermediate_size = int(getattr(cfg, "intermediate_size", 0))
        self.vocab_size = int(cfg.vocab_size)
        self.rms_eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
        self.is_gemma = "gemma" in str(getattr(cfg, "model_type", "")).lower()
        self.embed_scale = math.sqrt(self.hidden_size) if self.is_gemma else 1.0
        self.final_logit_softcapping = getattr(cfg, "final_logit_softcapping", None)

        # Smart Instruct EOS detection: prefer <|im_end|> (Qwen), <|eot_id|> (Llama-3), or <end_of_turn> (Gemma-2)
        eos_ids = self.model.generation_config.eos_token_id
        if isinstance(eos_ids, int):
            self.eos_ids = [eos_ids]
        elif isinstance(eos_ids, (list, tuple)):
            self.eos_ids = [int(x) for x in eos_ids]
        else:
            self.eos_ids = [int(self.tokenizer.eos_token_id)]

        self.primary_eos_id = self.eos_ids[0]
        for special_stop in ("<|im_end|>", "<|eot_id|>", "<end_of_turn>"):
            sid = self.tokenizer.convert_tokens_to_ids(special_stop)
            if isinstance(sid, int) and sid >= 0:
                if special_stop == "<end_of_turn>" and self.is_gemma and sid not in self.eos_ids:
                    self.eos_ids.append(sid)
                if sid in self.eos_ids:
                    self.primary_eos_id = sid
                    break

        nl_ids = self.tokenizer.encode("\n", add_special_tokens=False)
        self.newline_id = int(nl_ids[0]) if nl_ids else -1

        # Precompute boilerplate token IDs for Chinese & English
        self.boiler_ids_zh = self._encode_bank(BOILERPLATE_OPENERS_ZH)
        self.boiler_ids_en = self._encode_bank(BOILERPLATE_OPENERS_EN)

        fwd_params = set(inspect.signature(self.model.forward).parameters)
        self._accepts_cache_pos = "cache_position" in fwd_params

        mode_str = "HYBRID (SDPA prefill -> Eager decode)" if self.supports_dynamic_attn else "CHUNKED-EAGER"
        print(
            f"[TET v2.0] Loaded {Path(model_path).name} on {self.device} ({torch_dtype}, {mode_str}) in {self.load_seconds:.1f}s | "
            f"L={self.num_layers}, D={self.hidden_size}, H={self.num_heads} (KV={self.num_kv_heads}), "
            f"MLP={self.intermediate_size}, V={self.vocab_size}, primary_EOS={self.primary_eos_id} (all={self.eos_ids})",
            flush=True,
        )

    def _encode_bank(self, words: list[str]) -> list[int]:
        seen: set[int] = set()
        out: list[int] = []
        for w in words:
            ids = self.tokenizer.encode(w, add_special_tokens=False)
            if ids and int(ids[0]) not in seen:
                seen.add(int(ids[0]))
                out.append(int(ids[0]))
        return out

    def _set_attn_impl(self, impl: str) -> None:
        if not self.supports_dynamic_attn:
            return
        if hasattr(self.model, "set_attn_implementation"):
            self.model.set_attn_implementation(impl)
        else:
            self.model.config._attn_implementation = impl

    @torch.inference_mode()
    def _verify_dynamic_eager_switch(self) -> bool:
        try:
            self.supports_dynamic_attn = True
            self._set_attn_impl("eager")
            dummy = torch.tensor([[1, 2]], dtype=torch.long, device=self.device)
            out = self.model(input_ids=dummy, output_attentions=True, use_cache=False, return_dict=True)
            ok = (out.attentions is not None) and (len(out.attentions) > 0) and (out.attentions[0] is not None)
            self._set_attn_impl("sdpa")
            del out, dummy
            return ok
        except Exception:
            self.supports_dynamic_attn = False
            return False

    @torch.inference_mode()
    def _project_logit_lens(self, h_stack: torch.Tensor) -> torch.Tensor:
        normed = self.model.model.norm(h_stack)
        return self.model.lm_head(normed)

    @torch.inference_mode()
    def _compute_dla(
        self,
        h_final: torch.Tensor,
        components: list[torch.Tensor],
        target_token_ids: list[int],
    ) -> list[list[float]]:
        """Exact additive Direct Logit Attribution through frozen final RMSNorm denominator."""
        h_f32 = h_final.float()
        rms = torch.sqrt(h_f32.pow(2).mean() + self.rms_eps)
        gamma = self.model.model.norm.weight.detach().float()
        if self.is_gemma:
            gamma = 1.0 + gamma
        w_u = self.model.lm_head.weight[target_token_ids].detach().float()  # (K, D)
        proj = (w_u * gamma.unsqueeze(0)) / rms  # (K, D)
        comp_mat = torch.stack([c.float() for c in components], dim=0)  # (M, D)
        dla = comp_mat @ proj.T  # (M, K)
        return dla.cpu().tolist()

    @staticmethod
    def _align_attn_to_len(attentions: tuple[torch.Tensor, ...], target_len: int, q_pos: int = -1) -> torch.Tensor:
        """Align per-layer attention rows (H, K_layer) to target_len (handles sliding-window layers like Gemma-2 W=4096)."""
        aligned: list[torch.Tensor] = []
        for a in attentions:
            row = a[0, :, q_pos, :].detach()  # (H, K_layer)
            k_len = row.shape[-1]
            if k_len > target_len:
                row = row[:, :target_len]
            elif k_len < target_len:
                # Sliding-window layer keeps only the most recent k_len tokens; earlier tokens receive 0.0 mass!
                pad = torch.zeros((row.shape[0], target_len - k_len), dtype=row.dtype, device=row.device)
                row = torch.cat([pad, row], dim=-1)
            aligned.append(row)
        return torch.stack(aligned, dim=0)

    @staticmethod
    def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
        af = a.float()
        bf = b.float()
        denom = (af.norm() * bf.norm()).item()
        if denom < 1e-12:
            return 0.0
        return float(torch.dot(af, bf).item() / denom)

    @staticmethod
    def _summarize_mlp_act(act_vec: torch.Tensor, top_k: int, thresh: float) -> dict[str, Any]:
        v = act_vec.float()
        abs_v = v.abs()
        active_frac = float((abs_v > thresh).float().mean().item())
        l2 = float(v.norm().item())
        top_vals, top_idx = torch.topk(abs_v, k=min(top_k, v.numel()))
        signed_vals = v[top_idx].cpu().tolist()
        return {
            "active_frac": round(active_frac, 4),
            "l2": round(l2, 4),
            "max_abs": round(float(top_vals[0].item()), 4),
            "top_neurons": [[int(i), round(float(val), 3)] for i, val in zip(top_idx.cpu().tolist(), signed_vals)],
        }

    def _compute_zone_attention(
        self,
        attn_lh_t: torch.Tensor,
        zone_ids: torch.Tensor,
        top_k_tok: int,
    ) -> tuple[list[dict[str, float]], list[float], list[list[list[float]]], torch.Tensor]:
        L, H, T = attn_lh_t.shape
        num_zones = len(ZONES)
        one_hot = F.one_hot(zone_ids, num_classes=num_zones).float()  # (T, Z)
        head_zone_mass = torch.matmul(attn_lh_t, one_hot)  # (L, H, Z)

        p_clamped = attn_lh_t.clamp_min(1e-12)
        head_ent = -(p_clamped * torch.log2(p_clamped)).sum(dim=-1)  # (L, H)
        layer_ent = head_ent.mean(dim=-1).cpu().tolist()

        layer_zm = head_zone_mass.mean(dim=1).cpu().tolist()  # (L, Z)
        layer_zone_dicts: list[dict[str, float]] = []
        for l_idx in range(L):
            d = {}
            for z_idx, z_name in enumerate(ZONES):
                val = layer_zm[l_idx][z_idx]
                if val > 1e-5:
                    d[z_name] = round(val, 5)
            layer_zone_dicts.append(d)

        mean_attn_lt = attn_lh_t.mean(dim=1)  # (L, T)
        k = min(top_k_tok, T)
        top_w, top_p = torch.topk(mean_attn_lt, k=k, dim=-1)
        layer_top_tokens: list[list[list[float]]] = []
        for l_idx in range(L):
            layer_top_tokens.append(
                [[int(p), round(float(w), 5)] for p, w in zip(top_p[l_idx].cpu().tolist(), top_w[l_idx].cpu().tolist())]
            )

        return layer_zone_dicts, [round(float(x), 4) for x in layer_ent], layer_top_tokens, head_zone_mass

    def _sample_next_token(self, logits_1d: torch.Tensor, cfg: TraceConfig) -> int:
        if not cfg.do_sample or cfg.temperature <= 0.0:
            return int(torch.argmax(logits_1d).item())
        scaled = logits_1d.float() / cfg.temperature
        probs = F.softmax(scaled, dim=-1)
        if cfg.top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            mask = cum_probs - sorted_probs > cfg.top_p
            sorted_probs[mask] = 0.0
            sorted_probs /= sorted_probs.sum()
            chosen_in_sorted = torch.multinomial(sorted_probs, num_samples=1)
            return int(sorted_idx[chosen_in_sorted].item())
        return int(torch.multinomial(probs, num_samples=1).item())

    def _record_decode_step(
        self,
        step_idx: int,
        global_pos: int,
        embed_vec: torch.Tensor,
        resid_vecs: list[torch.Tensor],
        attn_out_vecs: list[torch.Tensor],
        mlp_out_vecs: list[torch.Tensor],
        mlp_act_vecs: list[torch.Tensor | None],
        attn_lh_t: torch.Tensor,
        final_logits: torch.Tensor,
        zone_id_list: list[int],
        watch_map: dict[str, int],
        boiler_ids: list[int],
        gold_tok0_id: int,
        cfg: TraceConfig,
    ) -> tuple[int, dict[str, Any], torch.Tensor]:
        L = self.num_layers

        # 1. Final distribution & runner-up
        final_probs = F.softmax(final_logits.float(), dim=-1)
        chosen_id = self._sample_next_token(final_logits, cfg)
        chosen_text = self.tokenizer.decode([chosen_id], skip_special_tokens=False)
        chosen_prob = float(final_probs[chosen_id].clamp_min(1e-12).item())
        chosen_surprisal = float(-math.log2(chosen_prob))
        final_entropy = float(-(final_probs.clamp_min(1e-12) * torch.log2(final_probs.clamp_min(1e-12))).sum().item())

        tk_vals, tk_ids = torch.topk(final_probs, k=min(cfg.top_k_final, self.vocab_size))
        tk_ids_list = tk_ids.cpu().tolist()
        tk_vals_list = tk_vals.cpu().tolist()
        runner_up_id = int(tk_ids_list[1]) if tk_ids_list[0] == chosen_id and len(tk_ids_list) > 1 else int(tk_ids_list[0])
        runner_up_text = self.tokenizer.decode([runner_up_id], skip_special_tokens=False)

        top_k_final = [
            {
                "id": int(tid),
                "text": self.tokenizer.decode([int(tid)], skip_special_tokens=False),
                "prob": round(float(p), 6),
                "logit": round(float(final_logits[int(tid)].item()), 4),
            }
            for tid, p in zip(tk_ids_list, tk_vals_list)
        ]
        margin_top1_top2 = float((tk_vals[0] - tk_vals[1]).item()) if len(tk_vals) > 1 else 1.0

        # Identify highest-logit boilerplate opener token in the current language bank
        if boiler_ids:
            b_logits = final_logits[boiler_ids]
            b_best_idx = int(torch.argmax(b_logits).item())
            boiler_top_id = boiler_ids[b_best_idx]
        else:
            boiler_top_id = runner_up_id
        boiler_top_text = self.tokenizer.decode([boiler_top_id], skip_special_tokens=False)
        boiler_total_prob = float(final_probs[boiler_ids].sum().item()) if boiler_ids else 0.0
        eos_total_prob = float(final_probs[self.eos_ids].sum().item())

        gold_eval_id = gold_tok0_id if gold_tok0_id >= 0 else runner_up_id
        gold_eval_text = self.tokenizer.decode([gold_eval_id], skip_special_tokens=False) if gold_tok0_id >= 0 else ""

        # 2. Full Logit Lens across ALL L+1 checkpoints
        h_all = torch.stack([embed_vec] + resid_vecs, dim=0)  # (L+1, D)
        lens_logits = self._project_logit_lens(h_all)  # (L+1, V)
        lens_probs = F.softmax(lens_logits.float(), dim=-1)

        lens_entropy = -(lens_probs.clamp_min(1e-12) * torch.log2(lens_probs.clamp_min(1e-12))).sum(dim=-1)
        lens_chosen_p = lens_probs[:, chosen_id]
        lens_eos_p = lens_probs[:, self.primary_eos_id]
        lens_gold_p = lens_probs[:, gold_eval_id] if gold_tok0_id >= 0 else None
        lens_boiler_p = lens_probs[:, boiler_top_id]

        lens_chosen_rank = (lens_logits > lens_logits[:, chosen_id].unsqueeze(1)).sum(dim=-1).cpu().tolist()
        lens_eos_rank = (lens_logits > lens_logits[:, self.primary_eos_id].unsqueeze(1)).sum(dim=-1).cpu().tolist()

        lk_vals, lk_ids = torch.topk(lens_probs, k=min(cfg.top_k_layer, self.vocab_size), dim=-1)
        lens_top1_text = [self.tokenizer.decode([int(x)], skip_special_tokens=False) for x in lk_ids[:, 0].cpu().tolist()]
        lens_top1_prob = [round(float(x), 5) for x in lk_vals[:, 0].cpu().tolist()]

        watch_final: dict[str, dict[str, Any]] = {}
        for wname, wid in watch_map.items():
            w_p = float(final_probs[wid].item())
            w_rank = int((final_logits > final_logits[wid]).sum().item())
            watch_final[wname] = {"id": wid, "prob": round(w_p, 6), "rank": w_rank, "logit": round(float(final_logits[wid].item()), 4)}
        watch_final["eos_all_prob"] = {"prob": round(eos_total_prob, 6)}
        watch_final["boiler_top"] = {
            "id": boiler_top_id,
            "text": boiler_top_text,
            "prob": round(float(final_probs[boiler_top_id].item()), 6),
            "bank_total_prob": round(boiler_total_prob, 6),
            "rank": int((final_logits > final_logits[boiler_top_id]).sum().item()),
            "logit": round(float(final_logits[boiler_top_id].item()), 4),
        }

        # 3. Residual Geometry & Attention-MLP Tug-of-War
        resid_norms = [round(float(h_all[i].float().norm().item()), 4) for i in range(L + 1)]
        attn_norms = [round(float(attn_out_vecs[l].float().norm().item()), 4) for l in range(L)]
        mlp_norms = [round(float(mlp_out_vecs[l].float().norm().item()), 4) for l in range(L)]
        mlp_attn_ratio = [round(mlp_norms[l] / max(attn_norms[l], 1e-4), 4) for l in range(L)]
        step_cos = [round(self._cosine(h_all[l], h_all[l + 1]), 5) for l in range(L)]
        attn_resid_cos = [round(self._cosine(attn_out_vecs[l], h_all[l]), 5) for l in range(L)]
        mlp_resid_cos = [round(self._cosine(mlp_out_vecs[l], h_all[l] + attn_out_vecs[l]), 5) for l in range(L)]
        attn_mlp_cos = [round(self._cosine(attn_out_vecs[l], mlp_out_vecs[l]), 5) for l in range(L)]

        # 4. Exact Additive Contrastive DLA onto 5 Targets:
        #    [0: chosen, 1: runner_up, 2: primary_eos, 3: gold_tok0, 4: boiler_top]
        dla_targets = [chosen_id, runner_up_id, self.primary_eos_id, gold_eval_id, boiler_top_id]
        dla_components = [embed_vec] + attn_out_vecs + mlp_out_vecs
        dla_mat = self._compute_dla(resid_vecs[-1], dla_components, dla_targets)

        def _extract(col: int) -> tuple[float, list[float], list[float]]:
            emb_v = round(dla_mat[0][col], 4)
            att_v = [round(dla_mat[1 + l][col], 4) for l in range(L)]
            mlp_v = [round(dla_mat[1 + L + l][col], 4) for l in range(L)]
            return emb_v, att_v, mlp_v

        emb_ch, attn_ch, mlp_ch = _extract(0)
        emb_ru, attn_ru, mlp_ru = _extract(1)
        emb_eo, attn_eo, mlp_eo = _extract(2)
        emb_gd, attn_gd, mlp_gd = _extract(3)
        emb_bl, attn_bl, mlp_bl = _extract(4)

        # Contrastive margin DLA: (chosen - runner_up) -> WHO WON THE TOKEN RACE?
        attn_margin = [round(attn_ch[l] - attn_ru[l], 4) for l in range(L)]
        mlp_margin = [round(mlp_ch[l] - mlp_ru[l], 4) for l in range(L)]

        # Contrastive takeover DLA: (boiler_top - gold_tok0) -> WHO PUSHED BOILERPLATE OVER GOLD?
        attn_boiler_vs_gold = [round(attn_bl[l] - attn_gd[l], 4) for l in range(L)]
        mlp_boiler_vs_gold = [round(mlp_bl[l] - mlp_gd[l], 4) for l in range(L)]

        # Scalar Takeover Summary Indices (the cross-model comparison heart!)
        sum_attn_ch = sum(attn_ch)
        sum_mlp_ch = sum(mlp_ch)
        abs_denom = sum(abs(x) for x in attn_ch) + sum(abs(x) for x in mlp_ch) + 1e-6
        mlp_takeover_idx = (sum_mlp_ch - sum_attn_ch) / abs_denom  # [-1 = Attn-driven, +1 = MLP-driven]

        sum_attn_margin = sum(attn_margin)
        sum_mlp_margin = sum(mlp_margin)
        sum_attn_gold = sum(attn_gd) if gold_tok0_id >= 0 else 0.0
        sum_mlp_gold = sum(mlp_gd) if gold_tok0_id >= 0 else 0.0
        sum_attn_boiler = sum(attn_bl)
        sum_mlp_boiler = sum(mlp_bl)

        # Late-half (top 40% depth) MLP takeover — where SFT boilerplate priors concentrate!
        late_start = int(L * 0.6)
        late_mlp_chosen = sum(mlp_ch[late_start:])
        late_attn_chosen = sum(attn_ch[late_start:])
        late_mlp_boiler = sum(mlp_bl[late_start:])
        late_attn_gold = sum(attn_gd[late_start:]) if gold_tok0_id >= 0 else 0.0

        # 5. Attention zone mass + entropy + top attended positions
        zone_ids_t = torch.tensor(zone_id_list, dtype=torch.long, device=attn_lh_t.device)
        layer_zone_mass, layer_attn_entropy, layer_top_tokens, head_zone_mass = self._compute_zone_attention(
            attn_lh_t.float(), zone_ids_t, cfg.top_k_attn_tokens
        )

        key_zone_top_heads: dict[str, list[list[Any]]] = {}
        for kz in ("system", "evidence", "tail_instr", "bos_sink"):
            z_idx = ZONE_TO_IDX[kz]
            flat = head_zone_mass[:, :, z_idx].reshape(-1)
            if float(flat.max().item()) > 1e-4:
                tv, ti = torch.topk(flat, k=min(5, flat.numel()))
                key_zone_top_heads[kz] = [
                    [int(idx // self.num_heads), int(idx % self.num_heads), round(float(val), 4)]
                    for idx, val in zip(ti.cpu().tolist(), tv.cpu().tolist())
                ]

        # Also detect exact prefix attention sink position within pos 0..5 (catches pos=0 vs pos=2 '\n' shifts!)
        prefix_lim = min(6, attn_lh_t.shape[-1])
        prefix_mean = attn_lh_t[:, :, :prefix_lim].float().mean(dim=(0, 1))  # (prefix_lim,)
        sink_pos = int(torch.argmax(prefix_mean).item())
        sink_mass = round(float(prefix_mean[sink_pos].item()), 5)

        # 6. Optional compact MLP neuron summary
        mlp_summary = []
        if cfg.record_mlp_neurons_json:
            for l in range(L):
                if mlp_act_vecs[l] is not None:
                    mlp_summary.append(self._summarize_mlp_act(mlp_act_vecs[l], cfg.top_k_neurons, cfg.neuron_active_thresh))

        # 7. Depth-normalized 10-bin profiles (aligns 24L / 28L / 32L / 36L / 48L models!)
        depth_bins_10 = {
            "attn_chosen": _bin_10(attn_ch),
            "mlp_chosen": _bin_10(mlp_ch),
            "attn_margin": _bin_10(attn_margin),
            "mlp_margin": _bin_10(mlp_margin),
            "attn_gold": _bin_10(attn_gd) if gold_tok0_id >= 0 else [0.0] * 10,
            "mlp_gold": _bin_10(mlp_gd) if gold_tok0_id >= 0 else [0.0] * 10,
            "attn_boiler": _bin_10(attn_bl),
            "mlp_boiler": _bin_10(mlp_bl),
            "attn_mlp_cos": _bin_10(attn_mlp_cos),
            "mlp_attn_ratio": _bin_10(mlp_attn_ratio),
            "attn_evidence": _bin_10([d.get("evidence", 0.0) for d in layer_zone_mass]),
            "attn_system": _bin_10([d.get("system", 0.0) for d in layer_zone_mass]),
            "attn_bos_sink": _bin_10([d.get("bos_sink", 0.0) for d in layer_zone_mass]),
            "attn_tail_instr": _bin_10([d.get("tail_instr", 0.0) for d in layer_zone_mass]),
        }

        step_record: dict[str, Any] = {
            "step": step_idx,
            "pos": global_pos,
            "token_id": chosen_id,
            "text": chosen_text,
            "runner_up": {"id": runner_up_id, "text": runner_up_text},
            "gold_tok0": {"id": gold_tok0_id, "text": gold_eval_text},
            "boiler_top": {"id": boiler_top_id, "text": boiler_top_text},
            "is_eos": chosen_id in self.eos_ids,
            "is_boilerplate_token": chosen_id in boiler_ids,
            "prob": round(chosen_prob, 6),
            "surprisal_bits": round(chosen_surprisal, 4),
            "entropy_bits": round(final_entropy, 4),
            "margin_top1_top2": round(margin_top1_top2, 5),
            "top_k": top_k_final,
            "watch": watch_final,
            "takeover_summary": {
                "sum_attn_chosen": round(sum_attn_ch, 4),
                "sum_mlp_chosen": round(sum_mlp_ch, 4),
                "mlp_takeover_index": round(mlp_takeover_idx, 4),
                "sum_attn_margin": round(sum_attn_margin, 4),
                "sum_mlp_margin": round(sum_mlp_margin, 4),
                "sum_attn_gold": round(sum_attn_gold, 4),
                "sum_mlp_gold": round(sum_mlp_gold, 4),
                "sum_attn_boiler": round(sum_attn_boiler, 4),
                "sum_mlp_boiler": round(sum_mlp_boiler, 4),
                "late_attn_chosen": round(late_attn_chosen, 4),
                "late_mlp_chosen": round(late_mlp_chosen, 4),
                "late_attn_gold": round(late_attn_gold, 4),
                "late_mlp_boiler": round(late_mlp_boiler, 4),
                "mean_attn_mlp_cos": round(sum(attn_mlp_cos) / L, 4),
                "late_attn_mlp_cos": round(sum(attn_mlp_cos[late_start:]) / max(L - late_start, 1), 4),
            },
            "logit_lens": {
                "top1_text": lens_top1_text,
                "top1_prob": lens_top1_prob,
                "chosen_prob": [round(float(x), 5) for x in lens_chosen_p.cpu().tolist()],
                "chosen_rank": [int(x) for x in lens_chosen_rank],
                "eos_prob": [round(float(x), 5) for x in lens_eos_p.cpu().tolist()],
                "eos_rank": [int(x) for x in lens_eos_rank],
                "gold_prob": [round(float(x), 5) for x in lens_gold_p.cpu().tolist()] if lens_gold_p is not None else [],
                "boiler_prob": [round(float(x), 5) for x in lens_boiler_p.cpu().tolist()],
                "entropy_bits": [round(float(x), 4) for x in lens_entropy.cpu().tolist()],
            },
            "geometry": {
                "resid_norm": resid_norms,
                "attn_norm": attn_norms,
                "mlp_norm": mlp_norms,
                "mlp_attn_ratio": mlp_attn_ratio,
                "layer_step_cos": step_cos,
                "attn_resid_cos": attn_resid_cos,
                "mlp_resid_cos": mlp_resid_cos,
                "attn_mlp_cos": attn_mlp_cos,
            },
            "dla": {
                "embed_chosen_eos": [emb_ch, emb_eo],
                "embed_gold_boiler": [emb_gd, emb_bl],
                "attn_chosen": attn_ch,
                "mlp_chosen": mlp_ch,
                "attn_margin": attn_margin,
                "mlp_margin": mlp_margin,
                "attn_eos": attn_eo,
                "mlp_eos": mlp_eo,
                "attn_gold": attn_gd,
                "mlp_gold": mlp_gd,
                "attn_boiler": attn_bl,
                "mlp_boiler": mlp_bl,
                "attn_boiler_vs_gold": attn_boiler_vs_gold,
                "mlp_boiler_vs_gold": mlp_boiler_vs_gold,
            },
            "attention": {
                "layer_zone_mass": layer_zone_mass,
                "layer_entropy_bits": layer_attn_entropy,
                "layer_top_tokens": layer_top_tokens,
                "key_zone_top_heads": key_zone_top_heads,
                "prefix_sink_peak": [sink_pos, sink_mass],
            },
            "depth_bins_10": depth_bins_10,
            "mlp_neurons": mlp_summary,
        }

        return chosen_id, step_record, head_zone_mass.detach().cpu()

    @torch.inference_mode()
    def trace_prompt(
        self,
        out_dir: str | Path,
        prompt_text: str,
        cfg: TraceConfig | None = None,
        zone_texts: dict[str, list[str]] | None = None,
        extra_meta: dict[str, Any] | None = None,
        gold_answers: list[str] | None = None,
    ) -> dict[str, Any]:
        cfg = cfg or TraceConfig()
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t_start = time.time()

        # 1. Tokenize & tag semantic zones
        prompt_ids, prompt_tok_records = tag_prompt_tokens(self.tokenizer, prompt_text, zone_texts=zone_texts)
        T_prompt = len(prompt_ids)
        if T_prompt < 2:
            raise ValueError(f"Prompt too short ({T_prompt} tokens).")
        zone_id_list = [rec["zone_id"] for rec in prompt_tok_records]

        # Watch tokens + gold first token + boilerplate bank
        watch_map: dict[str, int] = {"eos": self.primary_eos_id}
        if self.newline_id >= 0:
            watch_map["newline"] = self.newline_id
        for ws in cfg.watch_strings:
            if ws == "\n":
                continue
            wids = self.tokenizer.encode(ws, add_special_tokens=False)
            if wids:
                watch_map[f"watch:{ws}"] = int(wids[0])

        gold_tok0_id = -1
        if gold_answers:
            for g_idx, g in enumerate(gold_answers[:2]):
                gids = self.tokenizer.encode(g.strip(), add_special_tokens=False)
                if gids:
                    watch_map[f"gold_{g_idx}_tok0"] = int(gids[0])
                    if g_idx == 0:
                        gold_tok0_id = int(gids[0])

        boiler_ids = self.boiler_ids_zh if cfg.lang == "zh" else self.boiler_ids_en

        recorder = _LayerHookRecorder(
            self.model,
            capture_mlp_act=(cfg.record_mlp_neurons_json or cfg.save_decode_mlp_act or cfg.save_prefill_mlp_act),
        )

        prefill_hidden_chunks: list[torch.Tensor] = []
        prefill_attn_out_chunks: list[torch.Tensor] = []
        prefill_mlp_out_chunks: list[torch.Tensor] = []
        prefill_mlp_act_chunks: list[torch.Tensor] = []
        prefill_attn_full_cpu: torch.Tensor | None = None

        need_pf_stats = cfg.save_prefill_jsonl
        prefill_surprisal: list[float | None] = [None] * T_prompt
        prefill_entropy: list[float | None] = [None] * T_prompt
        prefill_norm_embed: list[float] = []
        prefill_norm_final: list[float] = []

        # =====================================================================
        # PHASE 1: FAST PREFILL
        #   - In `takeover` mode with dynamic SDPA: single blazing-fast SDPA pass on [0 : T_prompt - 1]
        #     (hooks DISABLED during body prefill -> zero extra memory!), then 1-token Eager pass on [T_prompt - 1]!
        #   - Otherwise (full prefill tensors or older transformers): chunked eager or full eager.
        # =====================================================================
        t_pf0 = time.time()
        want_full_prefill_attn = cfg.save_tensors and cfg.save_prefill_attn and (
            cfg.force_full_prefill_attn or T_prompt <= cfg.prefill_full_attn_max
        )
        need_body_hooks = need_pf_stats or (
            cfg.save_tensors and (cfg.save_prefill_hidden or cfg.save_prefill_sublayers or cfg.save_prefill_mlp_act)
        )

        past_key_values = None
        prev_chunk_last_logits: torch.Tensor | None = None

        step0_embed: torch.Tensor | None = None
        step0_resid: list[torch.Tensor] = []
        step0_attn_out: list[torch.Tensor] = []
        step0_mlp_out: list[torch.Tensor] = []
        step0_mlp_act: list[torch.Tensor | None] = []
        step0_attn_lh_t: torch.Tensor | None = None
        step0_logits: torch.Tensor | None = None

        def _run_prefill_slice(s: int, e: int, need_attn: bool, enable_hooks: bool, use_sdpa: bool) -> None:
            nonlocal past_key_values, prev_chunk_last_logits, prefill_attn_full_cpu
            nonlocal step0_embed, step0_resid, step0_attn_out, step0_mlp_out, step0_mlp_act, step0_attn_lh_t, step0_logits

            c_len = e - s
            chunk_ids = torch.tensor([prompt_ids[s:e]], dtype=torch.long, device=self.device)
            attn_mask = torch.ones((1, e), dtype=torch.long, device=self.device)
            pos_ids = torch.arange(s, e, dtype=torch.long, device=self.device).unsqueeze(0)

            self._set_attn_impl("sdpa" if use_sdpa else "eager")
            recorder.reset_step()
            recorder.enabled = enable_hooks
            embed_h = (self.model.model.embed_tokens(chunk_ids).detach() * self.embed_scale) if enable_hooks else None

            fwd_kwargs: dict[str, Any] = dict(
                input_ids=chunk_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                past_key_values=past_key_values,
                use_cache=True,
                output_attentions=need_attn,
                output_hidden_states=False,
                return_dict=True,
            )
            if self._accepts_cache_pos:
                fwd_kwargs["cache_position"] = torch.arange(s, e, dtype=torch.long, device=self.device)
            # Memory optimization: skip computing full (c_len, 151936) logits when not needed!
            if (not need_pf_stats) and (e < T_prompt) and ("logits_to_keep" in inspect.signature(self.model.forward).parameters):
                fwd_kwargs["logits_to_keep"] = 1

            out = self.model(**fwd_kwargs)
            recorder.enabled = False
            past_key_values = out.past_key_values

            if need_pf_stats:
                logits_chunk = out.logits[0]
                probs_chunk = F.softmax(logits_chunk.float(), dim=-1)
                ent_chunk = -(probs_chunk.clamp_min(1e-12) * torch.log2(probs_chunk.clamp_min(1e-12))).sum(dim=-1)
                for ci in range(c_len):
                    gpos = s + ci
                    prefill_entropy[gpos] = round(float(ent_chunk[ci].item()), 4)
                    if gpos > 0:
                        target_id = prompt_ids[gpos]
                        if ci == 0 and prev_chunk_last_logits is not None:
                            p_prev = F.softmax(prev_chunk_last_logits.float(), dim=-1)[target_id].clamp_min(1e-12).item()
                        else:
                            p_prev = probs_chunk[ci - 1, target_id].clamp_min(1e-12).item()
                        prefill_surprisal[gpos] = round(float(-math.log2(p_prev)), 4)
                prev_chunk_last_logits = logits_chunk[-1].detach().clone()
                assert embed_h is not None
                prefill_norm_embed.extend([round(float(x), 3) for x in embed_h[0].float().norm(dim=-1).cpu().tolist()])
                prefill_norm_final.extend([round(float(x), 3) for x in recorder.resid_out[-1][0].float().norm(dim=-1).cpu().tolist()])
                del probs_chunk, ent_chunk

            if enable_hooks and cfg.save_tensors:
                assert embed_h is not None
                if cfg.save_prefill_hidden:
                    h_list = [embed_h[0]] + [recorder.resid_out[l][0] for l in range(self.num_layers)]
                    prefill_hidden_chunks.append(_to_storage_dtype(torch.stack(h_list, dim=0), cfg.tensor_dtype))
                if cfg.save_prefill_sublayers:
                    ao = torch.stack([recorder.attn_out[l][0] for l in range(self.num_layers)], dim=0)
                    mo = torch.stack([recorder.mlp_out[l][0] for l in range(self.num_layers)], dim=0)
                    prefill_attn_out_chunks.append(_to_storage_dtype(ao, cfg.tensor_dtype))
                    prefill_mlp_out_chunks.append(_to_storage_dtype(mo, cfg.tensor_dtype))
                if cfg.save_prefill_mlp_act and recorder.mlp_act[0] is not None:
                    ma = torch.stack([recorder.mlp_act[l][0] for l in range(self.num_layers)], dim=0)
                    prefill_mlp_act_chunks.append(_to_storage_dtype(ma, cfg.tensor_dtype))

            if need_attn and out.attentions is not None and s == 0 and e == T_prompt:
                attn_stack = torch.stack([a[0] for a in out.attentions], dim=0)
                prefill_attn_full_cpu = _to_storage_dtype(attn_stack, cfg.tensor_dtype)

            if e == T_prompt:
                assert embed_h is not None
                step0_embed = embed_h[0, -1].detach().clone()
                step0_resid = [recorder.resid_out[l][0, -1].detach().clone() for l in range(self.num_layers)]
                step0_attn_out = [recorder.attn_out[l][0, -1].detach().clone() for l in range(self.num_layers)]
                step0_mlp_out = [recorder.mlp_out[l][0, -1].detach().clone() for l in range(self.num_layers)]
                step0_mlp_act = [
                    recorder.mlp_act[l][0, -1].detach().clone() if recorder.mlp_act[l] is not None else None
                    for l in range(self.num_layers)
                ]
                step0_logits = out.logits[0, -1].detach().clone()
                if out.attentions is not None:
                    step0_attn_lh_t = self._align_attn_to_len(out.attentions, e, q_pos=-1)

            del out

        try:
            if want_full_prefill_attn:
                _run_prefill_slice(0, T_prompt, need_attn=True, enable_hooks=True, use_sdpa=False)
            elif self.supports_dynamic_attn and not need_body_hooks:
                # BLAZING FAST PATH (takeover mode on 7B/Llama-8B/14B):
                # Chunked SDPA prefill (chunk=2048) on [0 : T_prompt - 1] with hooks OFF -> minimal VRAM!
                body_end = T_prompt - 1
                sdpa_chunk = 2048
                pos = 0
                while pos < body_end:
                    nxt = min(pos + sdpa_chunk, body_end)
                    _run_prefill_slice(pos, nxt, need_attn=False, enable_hooks=False, use_sdpa=True)
                    pos = nxt
                # Exact 1-token Eager step on [T_prompt - 1] with hooks ON & output_attentions=True!
                _run_prefill_slice(T_prompt - 1, T_prompt, need_attn=True, enable_hooks=True, use_sdpa=False)
            else:
                # Chunked prefill (SDPA if supported, else eager) on [0 : T_prompt - 1]
                body_end = T_prompt - 1
                pos = 0
                while pos < body_end:
                    nxt = min(pos + cfg.prefill_chunk_size, body_end)
                    _run_prefill_slice(pos, nxt, need_attn=False, enable_hooks=need_body_hooks, use_sdpa=self.supports_dynamic_attn)
                    pos = nxt
                _run_prefill_slice(T_prompt - 1, T_prompt, need_attn=True, enable_hooks=True, use_sdpa=False)

            t_prefill = time.time() - t_pf0

            if cfg.save_prefill_jsonl:
                with (out_path / "prefill_tokens.jsonl").open("w", encoding="utf-8") as f_pf:
                    for i, rec in enumerate(prompt_tok_records):
                        row = dict(rec)
                        row["self_surprisal_bits"] = prefill_surprisal[i]
                        row["next_entropy_bits"] = prefill_entropy[i]
                        row["embed_norm"] = prefill_norm_embed[i]
                        row["final_resid_norm"] = prefill_norm_final[i]
                        f_pf.write(json.dumps(row, ensure_ascii=False) + "\n")

            # =====================================================================
            # PHASE 2: STEP-BY-STEP WHITE-BOX DECODING (Eager q_len=1)
            # =====================================================================
            t_dec0 = time.time()
            self._set_attn_impl("eager")

            generated_ids: list[int] = []
            generated_texts: list[str] = []
            decode_hidden_list: list[torch.Tensor] = []
            decode_attn_out_list: list[torch.Tensor] = []
            decode_mlp_out_list: list[torch.Tensor] = []
            decode_mlp_act_list: list[torch.Tensor] = []
            decode_attn_weights_list: list[torch.Tensor] = []
            decode_head_zone_list: list[torch.Tensor] = []
            decode_full_logits_list: list[torch.Tensor] = []

            # Save Step-0 compact vectors for exact cross-budget bifurcation analysis!
            step0_vec_bundle: dict[str, torch.Tensor] = {}
            if cfg.save_step0_vectors and step0_embed is not None:
                step0_vec_bundle["step0_resid"] = _to_storage_dtype(torch.stack([step0_embed] + step0_resid, dim=0), cfg.tensor_dtype)
                step0_vec_bundle["step0_attn_out"] = _to_storage_dtype(torch.stack(step0_attn_out, dim=0), cfg.tensor_dtype)
                step0_vec_bundle["step0_mlp_out"] = _to_storage_dtype(torch.stack(step0_mlp_out, dim=0), cfg.tensor_dtype)

            # Keep a lightweight lookup of top-attended prompt tokens for meta/viewer even when prefill_tokens.jsonl is omitted
            attended_prompt_lookup: dict[int, dict[str, Any]] = {}

            steps_file = (out_path / "steps.jsonl").open("w", encoding="utf-8")
            try:
                cur_embed = step0_embed
                cur_resid = step0_resid
                cur_attn_out = step0_attn_out
                cur_mlp_out = step0_mlp_out
                cur_mlp_act = step0_mlp_act
                cur_attn_lh_t = step0_attn_lh_t
                cur_logits = step0_logits

                for step_idx in range(cfg.max_new_tokens):
                    global_pos = T_prompt + step_idx
                    assert cur_embed is not None and cur_logits is not None and cur_attn_lh_t is not None

                    chosen_id, step_rec, head_zm_cpu = self._record_decode_step(
                        step_idx=step_idx,
                        global_pos=global_pos,
                        embed_vec=cur_embed,
                        resid_vecs=cur_resid,
                        attn_out_vecs=cur_attn_out,
                        mlp_out_vecs=cur_mlp_out,
                        mlp_act_vecs=cur_mlp_act,
                        attn_lh_t=cur_attn_lh_t,
                        final_logits=cur_logits,
                        zone_id_list=zone_id_list,
                        watch_map=watch_map,
                        boiler_ids=boiler_ids,
                        gold_tok0_id=gold_tok0_id,
                        cfg=cfg,
                    )
                    # Record text/zone of any prompt token referenced in layer_top_tokens
                    for top_list in step_rec["attention"]["layer_top_tokens"]:
                        for p_pos, _ in top_list:
                            if p_pos < T_prompt and p_pos not in attended_prompt_lookup:
                                pr = prompt_tok_records[p_pos]
                                attended_prompt_lookup[p_pos] = {"pos": p_pos, "text": pr["text"], "zone": pr["zone"]}

                    steps_file.write(json.dumps(step_rec, ensure_ascii=False) + "\n")
                    steps_file.flush()

                    if cfg.save_head_zone_mass:
                        decode_head_zone_list.append(head_zm_cpu.to(torch.float16))
                    if cfg.save_tensors:
                        if cfg.save_decode_hidden:
                            decode_hidden_list.append(_to_storage_dtype(torch.stack([cur_embed] + cur_resid, dim=0), cfg.tensor_dtype))
                        if cfg.save_decode_sublayers:
                            decode_attn_out_list.append(_to_storage_dtype(torch.stack(cur_attn_out, dim=0), cfg.tensor_dtype))
                            decode_mlp_out_list.append(_to_storage_dtype(torch.stack(cur_mlp_out, dim=0), cfg.tensor_dtype))
                        if cfg.save_decode_mlp_act and cur_mlp_act[0] is not None:
                            decode_mlp_act_list.append(_to_storage_dtype(torch.stack([x for x in cur_mlp_act if x is not None], dim=0), cfg.tensor_dtype))
                        if cfg.save_decode_attn:
                            decode_attn_weights_list.append(_to_storage_dtype(cur_attn_lh_t, cfg.tensor_dtype))
                        if cfg.save_full_decode_logits:
                            decode_full_logits_list.append(_to_storage_dtype(cur_logits, cfg.tensor_dtype))

                    generated_ids.append(chosen_id)
                    generated_texts.append(step_rec["text"])
                    zone_id_list.append(ZONE_TO_IDX["generated"])

                    if chosen_id in self.eos_ids or step_idx + 1 >= cfg.max_new_tokens:
                        break

                    next_input = torch.tensor([[chosen_id]], dtype=torch.long, device=self.device)
                    new_total_len = T_prompt + step_idx + 1
                    attn_mask = torch.ones((1, new_total_len), dtype=torch.long, device=self.device)
                    pos_ids = torch.tensor([[T_prompt + step_idx]], dtype=torch.long, device=self.device)

                    recorder.reset_step()
                    recorder.enabled = True
                    next_embed_h = self.model.model.embed_tokens(next_input).detach() * self.embed_scale

                    fwd_kwargs = dict(
                        input_ids=next_input,
                        attention_mask=attn_mask,
                        position_ids=pos_ids,
                        past_key_values=past_key_values,
                        use_cache=True,
                        output_attentions=True,
                        output_hidden_states=False,
                        return_dict=True,
                    )
                    if self._accepts_cache_pos:
                        fwd_kwargs["cache_position"] = torch.tensor([T_prompt + step_idx], dtype=torch.long, device=self.device)

                    out = self.model(**fwd_kwargs)
                    recorder.enabled = False
                    past_key_values = out.past_key_values

                    cur_embed = next_embed_h[0, 0].detach().clone()
                    cur_resid = [recorder.resid_out[l][0, 0].detach().clone() for l in range(self.num_layers)]
                    cur_attn_out = [recorder.attn_out[l][0, 0].detach().clone() for l in range(self.num_layers)]
                    cur_mlp_out = [recorder.mlp_out[l][0, 0].detach().clone() for l in range(self.num_layers)]
                    cur_mlp_act = [
                        recorder.mlp_act[l][0, 0].detach().clone() if recorder.mlp_act[l] is not None else None
                        for l in range(self.num_layers)
                    ]
                    cur_attn_lh_t = self._align_attn_to_len(out.attentions, new_total_len, q_pos=0)
                    cur_logits = out.logits[0, 0].detach().clone()
                    del out
            finally:
                steps_file.close()

            t_decode = time.time() - t_dec0
        finally:
            recorder.close()

        # =====================================================================
        # PHASE 3: SAVE LIGHTWEIGHT TAKEOVER VECTORS & OPTIONAL BULK TENSORS
        # =====================================================================
        G = len(generated_ids)
        use_st = (cfg.tensor_format == "safetensors") or (cfg.tensor_format == "auto" and HAS_SAFETENSORS)

        # Always-tiny takeover bundle (step0_vectors + head_zone_mass): ~150-400 KB even on 7B@30k!
        takeover_tensors: dict[str, torch.Tensor] = {}
        takeover_tensors.update(step0_vec_bundle)
        if decode_head_zone_list:
            takeover_tensors["decode_head_zone_mass"] = torch.stack(decode_head_zone_list, dim=0).contiguous()

        takeover_file_name: str | None = None
        takeover_bytes = 0
        if takeover_tensors:
            if use_st and HAS_SAFETENSORS:
                tfp = out_path / "takeover_probe.safetensors"
                _save_safetensors(takeover_tensors, str(tfp))
            else:
                tfp = out_path / "takeover_probe.pt"
                torch.save(takeover_tensors, tfp)
            takeover_file_name = tfp.name
            takeover_bytes = tfp.stat().st_size

        # Optional bulk raw tensors (`tensors.safetensors` / `tensors.pt`)
        bulk_tensors: dict[str, torch.Tensor] = {}
        if cfg.save_tensors:
            if prefill_hidden_chunks:
                bulk_tensors["prefill_hidden"] = torch.cat(prefill_hidden_chunks, dim=1)
            if prefill_attn_out_chunks:
                bulk_tensors["prefill_attn_out"] = torch.cat(prefill_attn_out_chunks, dim=1)
                bulk_tensors["prefill_mlp_out"] = torch.cat(prefill_mlp_out_chunks, dim=1)
            if prefill_mlp_act_chunks:
                bulk_tensors["prefill_mlp_act"] = torch.cat(prefill_mlp_act_chunks, dim=1)
            if prefill_attn_full_cpu is not None:
                bulk_tensors["prefill_attn_weights"] = prefill_attn_full_cpu
            if decode_hidden_list:
                bulk_tensors["decode_hidden"] = torch.stack(decode_hidden_list, dim=0)
            if decode_attn_out_list:
                bulk_tensors["decode_attn_out"] = torch.stack(decode_attn_out_list, dim=0)
                bulk_tensors["decode_mlp_out"] = torch.stack(decode_mlp_out_list, dim=0)
            if decode_mlp_act_list:
                bulk_tensors["decode_mlp_act"] = torch.stack(decode_mlp_act_list, dim=0)
            if decode_full_logits_list:
                bulk_tensors["decode_full_logits"] = torch.stack(decode_full_logits_list, dim=0)
            if decode_attn_weights_list:
                t_max = T_prompt + max(G - 1, 0)
                padded = torch.zeros((G, self.num_layers, self.num_heads, t_max), dtype=decode_attn_weights_list[0].dtype)
                for s_i, a_t in enumerate(decode_attn_weights_list):
                    padded[s_i, :, :, : a_t.shape[-1]] = a_t
                bulk_tensors["decode_attn_weights"] = padded

        tensor_file_name: str | None = None
        tensor_file_bytes = 0
        if bulk_tensors:
            if use_st and HAS_SAFETENSORS:
                bfp = out_path / "tensors.safetensors"
                _save_safetensors(bulk_tensors, str(bfp))
            else:
                bfp = out_path / "tensors.pt"
                torch.save(bulk_tensors, bfp)
            tensor_file_name = bfp.name
            tensor_file_bytes = bfp.stat().st_size

        raw_output_text = self.tokenizer.decode(
            [tid for tid in generated_ids if tid not in self.eos_ids],
            skip_special_tokens=False,
        )
        peak_vram_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if self.device == "cuda" else 0.0
        total_sec = time.time() - t_start

        zone_counts: dict[str, int] = {}
        for rec in prompt_tok_records:
            z = rec["zone"]
            zone_counts[z] = zone_counts.get(z, 0) + 1

        meta: dict[str, Any] = {
            "schema_version": "tet_v2.0",
            "model_path": self.model_path,
            "model_name": Path(self.model_path).name,
            "arch": {
                "num_layers": self.num_layers,
                "hidden_size": self.hidden_size,
                "num_heads": self.num_heads,
                "num_kv_heads": self.num_kv_heads,
                "intermediate_size": self.intermediate_size,
                "vocab_size": self.vocab_size,
                "eos_ids": self.eos_ids,
                "primary_eos_id": self.primary_eos_id,
                "dtype": str(self.torch_dtype),
                "dynamic_hybrid_sdpa": self.supports_dynamic_attn,
            },
            "zones": ZONES,
            "zone_token_counts": zone_counts,
            "attended_prompt_lookup": attended_prompt_lookup,
            "prompt_tokens": T_prompt,
            "generated_tokens": G,
            "stopped_by_eos": bool(generated_ids and generated_ids[-1] in self.eos_ids),
            "raw_output_text": raw_output_text,
            "generated_ids": generated_ids,
            "generated_texts": generated_texts,
            "gold_answers": gold_answers or [],
            "gold_tok0_id": gold_tok0_id,
            "watch_map": watch_map,
            "timing": {
                "prefill_sec": round(t_prefill, 3),
                "decode_sec": round(t_decode, 3),
                "total_sec": round(total_sec, 3),
                "decode_tok_per_sec": round(G / max(t_decode, 1e-6), 2),
                "peak_vram_gb": round(peak_vram_gb, 3),
            },
            "storage": {
                "takeover_probe_file": takeover_file_name,
                "takeover_probe_kb": round(takeover_bytes / 1024.0, 1),
                "tensor_file": tensor_file_name,
                "tensor_mb": round(tensor_file_bytes / (1024 ** 2), 2),
                "steps_jsonl_kb": round((out_path / "steps.jsonl").stat().st_size / 1024.0, 1),
            },
            "extra_meta": extra_meta or {},
        }

        with (out_path / "meta.json").open("w", encoding="utf-8") as f_m:
            json.dump(meta, f_m, ensure_ascii=False, indent=2)

        del past_key_values, takeover_tensors, bulk_tensors
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()

        return meta
