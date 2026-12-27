#!/usr/bin/env python3
"""Phase 3: Complete Real Pretrained WikiText-2 Perplexity & Hardware-Exact Quantization Ablation Suite.

Evaluates BOTH real pretrained HuggingFace LLMs:
  - HuggingFaceTB/SmolLM2-135M (seq_len=512, 64 chunks = 32,768 tokens; extended 128 chunks = 65,536 tokens)
  - Qwen/Qwen2.5-0.5B          (seq_len=512, 32 chunks = 16,384 tokens; extended 64 chunks  = 32,768 tokens)
on real WikiText-2 (Salesforce/wikitext, wikitext-2-raw-v1, test split).

Saves results incrementally after EVERY SINGLE RUN to `research_eval/real_ppl_ablations.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

torch.set_num_threads(4)
CACHE_DIR = str((REPO_ROOT / ".cache" / "hf").resolve())
os.environ["HF_HOME"] = CACHE_DIR
os.environ["HF_DATASETS_CACHE"] = CACHE_DIR

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from research_eval.hw_emulation import (
    INV_K10_SQ,
    INT16_MAX,
    INT16_MIN,
    SCALE_Q610,
    build_phi_bam32,
    compute_dyadic_gamma,
    compute_s_tok_4bit,
    cordic_rope_apply_hw,
    deferred_rmsnorm_forward_hw,
    deferred_rmsnorm_int_core,
    quantize_kv_cache_hw,
    quantize_sym_int_group,
    quantize_w4_group,
    shiftflash_attention_hw,
    swiglu_forward_hw,
    verify_all_hw_blocks_bit_exact,
)
from research_eval.shiftflash_sim import (
    shiftflash_attention_scalar_ref,
    shiftflash_attention_vectorized,
)


# ---------------------------------------------------------------------------
# Hardware Configuration Dataclass
# ---------------------------------------------------------------------------
@dataclass
class ShiftFlashConfig:
    name: str
    description: str
    # RMSNorm mode: 'fp32' | 'naive_q610' | 'deferred_0dsp'
    rmsnorm_mode: str = "fp32"
    # RoPE mode: 'fp32' | 'cordic_raw' | 'cordic_preshift3b'
    rope_mode: str = "fp32"
    # SwiGLU mode: 'fp32' | 'q610_raw' | 'preshift_0dsp'
    swiglu_mode: str = "fp32"
    # Attention mode: 'fp32' | 'shiftflash_dual_anchor'
    attn_mode: str = "fp32"
    attn_delta: int = 2
    attn_use_recip_lut: bool = True
    # Linear quantization mode: 'fp32' | 'w4a8'
    linear_mode: str = "fp32"
    w_group_size: int = 32
    # Activation quant granularity for W4A8: 'group' (hardware tile-native) | 'token'
    a_quant_mode: str = "group"
    # Gamma fusion mode (active when linear_mode == 'w4a8'): 'std_2pass' | 'naive_flashnorm' | 'dyadic_gamma'
    gamma_mode: str = "std_2pass"
    # KV cache quantization: 'fp32' | 'fp16' | 'int8_g32' | 'int4_g32'
    kv_mode: str = "fp32"
    # Optional W4A8 quantization of lm_head (default False = standard FP16 lm_head)
    quantize_lm_head: bool = False


# ---------------------------------------------------------------------------
# Global Runtime Context for Custom Attention & Skip Counters
# ---------------------------------------------------------------------------
class _RuntimeStats:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.tiles_skipped = 0
        self.tiles_total = 0
        self.elems_skipped = 0
        self.elems_total = 0
        self.rescales = 0
        self.num_rows = 0


_ACTIVE_CFG: Optional[ShiftFlashConfig] = None
_ACTIVE_STATS = _RuntimeStats()


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def _shiftflash_custom_attention(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    """Unified hardware-exact attention interface registered in transformers ALL_ATTENTION_FUNCTIONS."""
    cfg = _ACTIVE_CFG
    assert cfg is not None

    # Apply KV-cache quantization on post-RoPE K and V BEFORE GQA repeat
    if cfg.kv_mode != "fp32":
        key = quantize_kv_cache_hw(key, cfg.kv_mode, is_key=True)
        value = quantize_kv_cache_hw(value, cfg.kv_mode, is_key=False)

    # Fold offline 1/K_10^2 gain cancellation when CORDIC-RoPE is active
    eff_scaling = scaling * INV_K10_SQ if cfg.rope_mode != "fp32" else scaling

    num_kv_groups = getattr(module, "num_key_value_groups", query.shape[1] // key.shape[1])
    key_states = _repeat_kv(key, num_kv_groups)
    value_states = _repeat_kv(value, num_kv_groups)

    raw_scores = torch.matmul(query, key_states.transpose(2, 3)) * eff_scaling  # (B, H, N, N)

    if cfg.attn_mode == "shiftflash_dual_anchor":
        B, H, N, _ = raw_scores.shape
        sc_flat = raw_scores.reshape(B * H, N, N)
        v_flat = value_states.reshape(B * H, N, -1)
        sf_res = shiftflash_attention_hw(
            sc_flat,
            v_flat,
            schedule="dual_anchor",
            delta=cfg.attn_delta,
            tile_bc=32,
            use_recip_lut=cfg.attn_use_recip_lut,
        )
        _ACTIVE_STATS.tiles_skipped += int(sf_res["tiles_skipped_q"].sum().item())
        _ACTIVE_STATS.tiles_total += int(sf_res["tiles_total_q"].sum().item())
        _ACTIVE_STATS.elems_skipped += int(sf_res["elems_skipped_q"].sum().item())
        _ACTIVE_STATS.elems_total += int(sf_res["elems_total_q"].sum().item())
        _ACTIVE_STATS.rescales += int(sf_res["rescales_q"].sum().item())
        _ACTIVE_STATS.num_rows += B * H * N
        attn_output = sf_res["out"].view(B, H, N, -1).to(query.dtype)
        return attn_output.transpose(1, 2).contiguous(), None
    else:
        # Exact FP32 eager causal attention
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            masked_scores = raw_scores + causal_mask
        else:
            N = raw_scores.shape[-1]
            cm = torch.triu(
                torch.full((N, N), float("-inf"), dtype=raw_scores.dtype, device=raw_scores.device),
                diagonal=1,
            )
            masked_scores = raw_scores + cm.unsqueeze(0).unsqueeze(0)
        attn_weights = F.softmax(masked_scores, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_output = torch.matmul(attn_weights, value_states)
        return attn_output.transpose(1, 2).contiguous(), attn_weights


ALL_ATTENTION_FUNCTIONS.register("shiftflash_hw_ablation", _shiftflash_custom_attention)


# ---------------------------------------------------------------------------
# Hardware-Patched Layer Wrappers (Non-Destructive, Reversible per Config!)
# ---------------------------------------------------------------------------
class QuantLinearWrapper(nn.Module):
    """Wraps a Linear layer with pre-quantized W4 weight (optionally gamma-folded) + A8 activation quant."""

    def __init__(
        self,
        orig_linear: nn.Linear,
        w_group_size: int,
        a_quant_mode: str,
        gamma_fold: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.in_features = orig_linear.in_features
        self.out_features = orig_linear.out_features
        self.w_group_size = w_group_size
        self.a_quant_mode = a_quant_mode

        W = orig_linear.weight.detach().to(torch.float32)
        if gamma_fold is not None:
            W = W * gamma_fold.detach().to(torch.float32).unsqueeze(0)
        self.register_buffer("w_hat", quantize_w4_group(W, w_group_size))
        if orig_linear.bias is not None:
            self.register_buffer("bias_buf", orig_linear.bias.detach().to(torch.float32).clone())
        else:
            self.bias_buf = None

    def forward(self, x: torch.Tensor, deferred_inv_rms: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.a_quant_mode == "group":
            x_q = quantize_sym_int_group(x, bits=8, group_size=self.w_group_size)
        elif self.a_quant_mode == "token":
            x_q = quantize_sym_int_group(x, bits=8, group_size=None)
        elif self.a_quant_mode == "none":
            x_q = x
        else:
            raise ValueError(f"Unknown a_quant_mode: {self.a_quant_mode}")

        y = F.linear(x_q, self.w_hat, None)
        if deferred_inv_rms is not None:
            y = y * deferred_inv_rms
        if self.bias_buf is not None:
            y = y + self.bias_buf
        return y


def _compute_deferred_norm_feed(
    x: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    cfg: ShiftFlashConfig,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Compute (gemm_input, deferred_inv_rms) for an RMSNorm -> Linear(s) boundary.

    Handles all combinations cleanly:
      - Standard 2-pass (`std_2pass` or FP32 linears):
          returns (y_norm_times_gamma, None)
      - Naive FlashNorm (`naive_flashnorm`):
          gamma is already folded into W4; returns (x, fp32_inv_rms)
      - Calibration-Free Dyadic gamma-Migration (`dyadic_gamma`):
          gamma_tilde is already folded into W4; runs Deferred 0-DSP RMSNorm on x
          with 4-bit preshift s_tok (accounting for e_i headroom so x_mig stays inside Q6.10!)
          and returns (x_mig_f32, hw_inv_rms)
    """
    if cfg.linear_mode == "fp32" or cfg.gamma_mode == "std_2pass":
        if cfg.rmsnorm_mode == "fp32":
            xf = x.to(torch.float32)
            var = xf.pow(2).mean(-1, keepdim=True)
            y = xf * torch.rsqrt(var + eps) * gamma
            return y.to(x.dtype), None
        elif cfg.rmsnorm_mode == "naive_q610":
            y, _, _ = deferred_rmsnorm_forward_hw(x, gamma, eps=eps, use_preshift=False)
            return y.to(x.dtype), None
        elif cfg.rmsnorm_mode == "deferred_0dsp":
            y, _, _ = deferred_rmsnorm_forward_hw(x, gamma, eps=eps, use_preshift=True)
            return y.to(x.dtype), None
        else:
            raise ValueError(f"Unknown rmsnorm_mode: {cfg.rmsnorm_mode}")

    elif cfg.gamma_mode == "naive_flashnorm":
        # Pure Naive FlashNorm baseline: 0 replay BRAM, exact 1/rms deferred after GEMM
        if cfg.rmsnorm_mode == "deferred_0dsp":
            _, x_sh_f32, inv_rms_col = deferred_rmsnorm_forward_hw(x, None, eps=eps, use_preshift=True)
            return x_sh_f32.to(x.dtype), inv_rms_col.to(x.dtype)
        else:
            xf = x.to(torch.float32)
            var = xf.pow(2).mean(-1, keepdim=True)
            inv_rms = torch.rsqrt(var + eps)
            return xf.to(x.dtype), inv_rms.to(x.dtype)

    elif cfg.gamma_mode == "dyadic_gamma":
        # Our Calibration-Free Sign-Preserving Dyadic gamma-Migration + Deferred 0-DSP RMSNorm!
        D = x.shape[-1]
        e_i, _ = compute_dyadic_gamma(gamma)  # (D,) int64 in [-3..+3]
        pow2_e = torch.pow(2.0, e_i.to(torch.float64)).to(x.device)

        x_f64 = x.to(torch.float64)
        # Ensure BOTH x_sh AND x_mig = x_sh * 2^e_i fit inside signed 16-bit Q6.10 with 0 saturation!
        # Scale-equivariance: shifting x by 2^(-s_tok) scales inv_rms by 2^(+s_tok), canceling identically!
        max_abs_x = x_f64.abs().amax(dim=-1)
        max_abs_mig = (x_f64.abs() * pow2_e).amax(dim=-1)
        max_req = torch.maximum(max_abs_x, max_abs_mig)
        s_tok = torch.ceil(torch.log2((max_req / 31.99).clamp(min=1.0))).to(torch.int64).clamp(0, 15)

        inv_pow2 = torch.pow(2.0, -s_tok.to(torch.float64)).unsqueeze(-1)
        x_sh = torch.round((x_f64 * inv_pow2) * SCALE_Q610).clamp(INT16_MIN, INT16_MAX).to(torch.int64)

        # Bit-exact 0-DSP integer RMSNorm scalar path (6-bit dyn_sq + CSD 1/D + 32b LOD + 128x12b LUT)
        _, _, inv_rms_scale = deferred_rmsnorm_int_core(x_sh, s_tok, eps=eps, vec_len=D)

        # Bit-exact barrel shift x_mig = sat16(x_sh << e_i) matching sf_deferred_rmsnorm.sv!
        e_b = e_i.to(x.device).view(*([1] * (x_sh.ndim - 1)), D)
        pos_e = e_b.clamp(min=0)
        neg_e = (-e_b).clamp(min=0)
        x_mig = torch.where(
            e_b >= 0,
            torch.bitwise_left_shift(x_sh, pos_e),
            torch.bitwise_right_shift(x_sh, neg_e),
        ).clamp(INT16_MIN, INT16_MAX)

        x_mig_f32 = (x_mig.to(torch.float64) / SCALE_Q610).to(x.dtype)
        inv_rms_col = inv_rms_scale.unsqueeze(-1).to(x.dtype)
        return x_mig_f32, inv_rms_col

    else:
        raise ValueError(f"Unknown gamma_mode: {cfg.gamma_mode}")


class PatchedModelContext:
    """Context manager that applies ShiftFlashConfig cleanly to a HuggingFace Llama/Qwen2 model and restores it on exit."""

    def __init__(self, model: nn.Module, cfg: ShiftFlashConfig) -> None:
        self.model = model
        self.cfg = cfg
        self._saved_forwards: List[Tuple[nn.Module, Any]] = []
        self._saved_attn_impl: Optional[str] = None
        self._phi_bam32 = build_phi_bam32(model.model.rotary_emb.inv_freq)
        self._eps = float(getattr(model.config, "rms_norm_eps", 1e-5))
        self._w4_wrappers: Dict[int, Dict[str, QuantLinearWrapper]] = {}
        self._lm_head_wrapper: Optional[QuantLinearWrapper] = None

    def __enter__(self) -> "PatchedModelContext":
        global _ACTIVE_CFG
        _ACTIVE_CFG = self.cfg
        _ACTIVE_STATS.reset()

        self._saved_attn_impl = self.model.config._attn_implementation
        self.model.config._attn_implementation = "shiftflash_hw_ablation"

        cfg = self.cfg
        eps = self._eps
        phi_bam32 = self._phi_bam32

        # Pre-build W4A8 linear wrappers for all layers if linear_mode == 'w4a8'
        if cfg.linear_mode == "w4a8":
            for li, layer in enumerate(self.model.model.layers):
                g_in = layer.input_layernorm.weight
                g_pa = layer.post_attention_layernorm.weight

                if cfg.gamma_mode == "std_2pass":
                    fold_in, fold_pa = None, None
                elif cfg.gamma_mode == "naive_flashnorm":
                    fold_in, fold_pa = g_in, g_pa
                elif cfg.gamma_mode == "dyadic_gamma":
                    _, fold_in = compute_dyadic_gamma(g_in)
                    _, fold_pa = compute_dyadic_gamma(g_pa)
                else:
                    raise ValueError(f"Unknown gamma_mode: {cfg.gamma_mode}")

                self._w4_wrappers[li] = {
                    "q_proj": QuantLinearWrapper(layer.self_attn.q_proj, cfg.w_group_size, cfg.a_quant_mode, fold_in),
                    "k_proj": QuantLinearWrapper(layer.self_attn.k_proj, cfg.w_group_size, cfg.a_quant_mode, fold_in),
                    "v_proj": QuantLinearWrapper(layer.self_attn.v_proj, cfg.w_group_size, cfg.a_quant_mode, fold_in),
                    "o_proj": QuantLinearWrapper(layer.self_attn.o_proj, cfg.w_group_size, cfg.a_quant_mode, None),
                    "gate_proj": QuantLinearWrapper(layer.mlp.gate_proj, cfg.w_group_size, cfg.a_quant_mode, fold_pa),
                    "up_proj": QuantLinearWrapper(layer.mlp.up_proj, cfg.w_group_size, cfg.a_quant_mode, fold_pa),
                    "down_proj": QuantLinearWrapper(layer.mlp.down_proj, cfg.w_group_size, cfg.a_quant_mode, None),
                }

        if cfg.quantize_lm_head:
            g_fin = self.model.model.norm.weight
            if cfg.gamma_mode == "dyadic_gamma":
                _, fold_fin = compute_dyadic_gamma(g_fin)
            elif cfg.gamma_mode == "naive_flashnorm":
                fold_fin = g_fin
            else:
                fold_fin = None
            # NOTE: QuantLinearWrapper clones/detaches weight so embed_tokens (tied!) is NOT corrupted!
            self._lm_head_wrapper = QuantLinearWrapper(
                self.model.lm_head, cfg.w_group_size, cfg.a_quant_mode, fold_fin
            )

        # Patch each decoder layer cleanly (handles Deferred RMSNorm -> QKV / Gate+Up + CORDIC-RoPE + SwiGLU)
        for li, layer in enumerate(self.model.model.layers):
            self._patch_layer(li, layer, cfg, eps, phi_bam32)

        # Patch final RMSNorm (and optionally lm_head)
        self._patch_final_norm_and_head(cfg, eps)
        return self

    def _save_and_set(self, mod: nn.Module, new_forward) -> None:
        self._saved_forwards.append((mod, mod.forward))
        mod.forward = new_forward

    def _patch_layer(
        self,
        li: int,
        layer: nn.Module,
        cfg: ShiftFlashConfig,
        eps: float,
        phi_bam32: torch.Tensor,
    ) -> None:
        attn = layer.self_attn
        mlp = layer.mlp
        in_norm = layer.input_layernorm
        pa_norm = layer.post_attention_layernorm
        w4_map = self._w4_wrappers.get(li)

        # Store per-layer deferred inv_rms between norm and projections
        state: Dict[str, Optional[torch.Tensor]] = {"in_inv_rms": None, "pa_inv_rms": None}

        # 1. Input RMSNorm
        def new_in_norm_forward(hidden_states: torch.Tensor) -> torch.Tensor:
            feed, inv_rms = _compute_deferred_norm_feed(hidden_states, in_norm.weight, eps, cfg)
            state["in_inv_rms"] = inv_rms
            return feed

        self._save_and_set(in_norm, new_in_norm_forward)

        # 2. Attention forward (supports W4A8 deferred QKV + BAM-32 CORDIC-RoPE + ShiftFlash Attn + W4A8 o_proj)
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb as std_rope

        def new_attn_forward(
            hidden_states: torch.Tensor,
            position_embeddings: Tuple[torch.Tensor, torch.Tensor],
            attention_mask: Optional[torch.Tensor] = None,
            cache=None,
            **kwargs,
        ):
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, attn.head_dim)
            inv_rms = state["in_inv_rms"]
            state["in_inv_rms"] = None

            if w4_map is not None:
                q_proj_out = w4_map["q_proj"](hidden_states, deferred_inv_rms=inv_rms)
                k_proj_out = w4_map["k_proj"](hidden_states, deferred_inv_rms=inv_rms)
                v_proj_out = w4_map["v_proj"](hidden_states, deferred_inv_rms=inv_rms)
            else:
                q_proj_out = attn.q_proj(hidden_states)
                k_proj_out = attn.k_proj(hidden_states)
                v_proj_out = attn.v_proj(hidden_states)

            query_states = q_proj_out.view(hidden_shape).transpose(1, 2)
            key_states = k_proj_out.view(hidden_shape).transpose(1, 2)
            value_states = v_proj_out.view(hidden_shape).transpose(1, 2)

            if cfg.rope_mode == "fp32":
                cos, sin = position_embeddings
                query_states, key_states = std_rope(query_states, key_states, cos, sin)
            else:
                B_cur, _, N_cur, _ = query_states.shape
                pos_ids = kwargs.get("position_ids", None)
                if pos_ids is None:
                    pos_ids = torch.arange(N_cur, device=query_states.device).unsqueeze(0).expand(B_cur, N_cur)
                use_pre = (cfg.rope_mode == "cordic_preshift3b")
                query_states = cordic_rope_apply_hw(query_states, pos_ids, phi_bam32, use_preshift=use_pre)
                key_states = cordic_rope_apply_hw(key_states, pos_ids, phi_bam32, use_preshift=use_pre)

            if cache is not None:
                key_states, value_states = cache.update(key_states, value_states, attn.layer_idx, kwargs=kwargs)

            attn_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
                attn.config._attn_implementation, _shiftflash_custom_attention
            )
            attn_output, attn_weights = attn_interface(
                attn,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0,
                scaling=attn.scaling,
                **kwargs,
            )

            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            if w4_map is not None:
                attn_output = w4_map["o_proj"](attn_output)
            else:
                attn_output = attn.o_proj(attn_output)
            return attn_output, attn_weights

        self._save_and_set(attn, new_attn_forward)

        # 3. Post-Attention RMSNorm
        def new_pa_norm_forward(hidden_states: torch.Tensor) -> torch.Tensor:
            feed, inv_rms = _compute_deferred_norm_feed(hidden_states, pa_norm.weight, eps, cfg)
            state["pa_inv_rms"] = inv_rms
            return feed

        self._save_and_set(pa_norm, new_pa_norm_forward)

        # 4. MLP forward (supports W4A8 deferred Gate/Up + 0-DSP SwiGLU + W4A8 Down)
        def new_mlp_forward(x: torch.Tensor) -> torch.Tensor:
            inv_rms = state["pa_inv_rms"]
            state["pa_inv_rms"] = None

            if w4_map is not None:
                gate = w4_map["gate_proj"](x, deferred_inv_rms=inv_rms)
                up = w4_map["up_proj"](x, deferred_inv_rms=inv_rms)
            else:
                gate = mlp.gate_proj(x)
                up = mlp.up_proj(x)

            if cfg.swiglu_mode == "fp32":
                hidden = mlp.act_fn(gate) * up
            elif cfg.swiglu_mode == "q610_raw":
                hidden = swiglu_forward_hw(gate, up, use_preshift=False)
            elif cfg.swiglu_mode == "preshift_0dsp":
                hidden = swiglu_forward_hw(gate, up, use_preshift=True)
            else:
                raise ValueError(f"Unknown swiglu_mode: {cfg.swiglu_mode}")

            if w4_map is not None:
                return w4_map["down_proj"](hidden)
            else:
                return mlp.down_proj(hidden)

        self._save_and_set(mlp, new_mlp_forward)

    def _patch_final_norm_and_head(self, cfg: ShiftFlashConfig, eps: float) -> None:
        fin_norm = self.model.model.norm
        lm_head = self.model.lm_head
        lm_wrap = self._lm_head_wrapper
        fin_state: Dict[str, Optional[torch.Tensor]] = {"inv_rms": None}

        if lm_wrap is not None:
            # Deferred norm into W4A8 lm_head
            def new_fin_norm(hidden_states: torch.Tensor) -> torch.Tensor:
                feed, inv_rms = _compute_deferred_norm_feed(hidden_states, fin_norm.weight, eps, cfg)
                fin_state["inv_rms"] = inv_rms
                return feed

            def new_lm_head(hidden_states: torch.Tensor) -> torch.Tensor:
                inv_rms = fin_state["inv_rms"]
                fin_state["inv_rms"] = None
                return lm_wrap(hidden_states, deferred_inv_rms=inv_rms)

            self._save_and_set(fin_norm, new_fin_norm)
            self._save_and_set(lm_head, new_lm_head)
        else:
            # FP16/FP32 lm_head: apply requested RMSNorm hardware mode on final_norm
            def new_fin_norm_std(hidden_states: torch.Tensor) -> torch.Tensor:
                if cfg.rmsnorm_mode == "fp32":
                    xf = hidden_states.to(torch.float32)
                    var = xf.pow(2).mean(-1, keepdim=True)
                    return (xf * torch.rsqrt(var + eps) * fin_norm.weight).to(hidden_states.dtype)
                elif cfg.rmsnorm_mode == "naive_q610":
                    y, _, _ = deferred_rmsnorm_forward_hw(hidden_states, fin_norm.weight, eps=eps, use_preshift=False)
                    return y.to(hidden_states.dtype)
                elif cfg.rmsnorm_mode == "deferred_0dsp":
                    y, _, _ = deferred_rmsnorm_forward_hw(hidden_states, fin_norm.weight, eps=eps, use_preshift=True)
                    return y.to(hidden_states.dtype)
                else:
                    raise ValueError(f"Unknown rmsnorm_mode: {cfg.rmsnorm_mode}")

            self._save_and_set(fin_norm, new_fin_norm_std)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        global _ACTIVE_CFG
        for mod, orig_fwd in reversed(self._saved_forwards):
            mod.forward = orig_fwd
        self._saved_forwards.clear()
        if self._saved_attn_impl is not None:
            self.model.config._attn_implementation = self._saved_attn_impl
        self._w4_wrappers.clear()
        self._lm_head_wrapper = None
        _ACTIVE_CFG = None


# ---------------------------------------------------------------------------
# Evaluation Engine (Exact PPL + Top-1 Token Agreement + Mean Logit Cosine + Skip %)
# ---------------------------------------------------------------------------
def load_wikitext2_tokens(tokenizer) -> torch.Tensor:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test", cache_dir=CACHE_DIR)
    text = "\n\n".join(ds["text"])
    return tokenizer(text, return_tensors="pt")["input_ids"][0]


def evaluate_config(
    model: nn.Module,
    token_ids: torch.Tensor,
    cfg: ShiftFlashConfig,
    seq_len: int,
    num_chunks: int,
    batch_size: int = 2,
    ref_baseline: Optional[Dict[str, Any]] = None,
    save_ref_outputs: bool = False,
    start_chunk: int = 0,
    return_raw_sums: bool = False,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Evaluate a ShiftFlashConfig on chunks `[start_chunk, start_chunk + num_chunks)` of length `seq_len`.

    Computes exact NLL/PPL, exact top-1 argmax token agreement vs FP32 baseline,
    mean logit cosine similarity vs FP32 baseline, and exact attention V-skip rates.
    """
    t0 = time.time()
    total_nll = 0.0
    total_pred = 0
    top1_match = 0
    top1_total = 0
    cos_sum = 0.0
    cos_count = 0

    saved_argmax: List[torch.Tensor] = []
    COS_CHUNKS = min(4, num_chunks)
    saved_logits_fp16: List[torch.Tensor] = []

    end_chunk_total = start_chunk + num_chunks
    with PatchedModelContext(model, cfg):
        with torch.no_grad():
            for start_c in range(start_chunk, end_chunk_total, batch_size):
                end_c = min(start_c + batch_size, end_chunk_total)
                B_cur = end_c - start_c
                batch = torch.stack(
                    [token_ids[c * seq_len : (c + 1) * seq_len] for c in range(start_c, end_c)],
                    dim=0,
                )
                logits = model(batch).logits  # (B, L, V)
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = batch[:, 1:].contiguous()

                loss_sum = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    reduction="sum",
                ).item()
                total_nll += loss_sum
                total_pred += shift_labels.numel()

                pred_top1 = shift_logits.argmax(dim=-1).to(torch.int32)  # (B, L-1)
                if save_ref_outputs:
                    for bi in range(B_cur):
                        c_idx = start_c + bi
                        saved_argmax.append(pred_top1[bi].cpu())
                        if c_idx < COS_CHUNKS:
                            saved_logits_fp16.append(shift_logits[bi].to(torch.float16).cpu())
                elif ref_baseline is not None:
                    for bi in range(B_cur):
                        c_idx = start_c + bi
                        ref_top1 = ref_baseline["argmax"][c_idx]
                        top1_match += int((pred_top1[bi].cpu() == ref_top1).sum().item())
                        top1_total += int(ref_top1.numel())
                        if c_idx < len(ref_baseline["logits_fp16"]):
                            ref_l = ref_baseline["logits_fp16"][c_idx].to(torch.float32)
                            cur_l = shift_logits[bi].cpu().to(torch.float32)
                            cos = F.cosine_similarity(cur_l, ref_l, dim=-1, eps=1e-12)
                            cos_sum += float(cos.sum().item())
                            cos_count += int(cos.numel())

    elapsed = time.time() - t0
    avg_nll = total_nll / total_pred
    ppl = math.exp(min(avg_nll, 50.0))  # guard overflow on catastrophic collapse

    metrics: Dict[str, Any] = {
        "name": cfg.name,
        "description": cfg.description,
        "config": asdict(cfg),
        "seq_len": seq_len,
        "num_chunks": num_chunks,
        "total_tokens": num_chunks * seq_len,
        "predicted_tokens": total_pred,
        "avg_nll": round(avg_nll, 6),
        "ppl": round(ppl, 4) if avg_nll < 50.0 else float("inf"),
        "elapsed_sec": round(elapsed, 2),
    }

    if ref_baseline is not None:
        ref_ppl = ref_baseline["ppl"]
        metrics["delta_ppl"] = round(ppl - ref_ppl, 4) if avg_nll < 50.0 else float("inf")
        metrics["rel_ppl_pct"] = round(100.0 * (ppl - ref_ppl) / ref_ppl, 4) if avg_nll < 50.0 else float("inf")
        metrics["top1_token_agreement_pct"] = round(100.0 * top1_match / max(top1_total, 1), 4)
        metrics["mean_logit_cosine"] = round(cos_sum / max(cos_count, 1), 6) if cos_count > 0 else None
        metrics["logit_cosine_tokens"] = cos_count
    else:
        metrics["delta_ppl"] = 0.0
        metrics["rel_ppl_pct"] = 0.0
        metrics["top1_token_agreement_pct"] = 100.0
        metrics["mean_logit_cosine"] = 1.0
        metrics["logit_cosine_tokens"] = COS_CHUNKS * (seq_len - 1)

    if _ACTIVE_STATS.tiles_total > 0:
        metrics["avg_tile_v_skip_pct"] = round(
            100.0 * _ACTIVE_STATS.tiles_skipped / _ACTIVE_STATS.tiles_total, 4
        )
        metrics["avg_elem_pv_skip_pct"] = round(
            100.0 * _ACTIVE_STATS.elems_skipped / _ACTIVE_STATS.elems_total, 4
        )
        metrics["avg_rescales_per_row"] = round(
            _ACTIVE_STATS.rescales / max(_ACTIVE_STATS.num_rows, 1), 4
        )
    else:
        metrics["avg_tile_v_skip_pct"] = None
        metrics["avg_elem_pv_skip_pct"] = None
        metrics["avg_rescales_per_row"] = None

    if return_raw_sums:
        metrics["_raw"] = {
            "total_nll": total_nll,
            "total_pred": total_pred,
            "top1_match": top1_match,
            "top1_total": top1_total,
            "cos_sum": cos_sum,
            "cos_count": cos_count,
            "tiles_skipped": _ACTIVE_STATS.tiles_skipped,
            "tiles_total": _ACTIVE_STATS.tiles_total,
            "elems_skipped": _ACTIVE_STATS.elems_skipped,
            "elems_total": _ACTIVE_STATS.elems_total,
            "rescales": _ACTIVE_STATS.rescales,
            "num_rows": _ACTIVE_STATS.num_rows,
            "elapsed_sec": elapsed,
        }

    ref_out = None
    if save_ref_outputs:
        ref_out = {
            "ppl": ppl,
            "argmax": saved_argmax,
            "logits_fp16": saved_logits_fp16,
        }
    return metrics, ref_out


# ---------------------------------------------------------------------------
# Bit-Exact Scalar Cross-Check on Real Qwen2.5-0.5B Slice
# ---------------------------------------------------------------------------
def verify_shiftflash_bit_exact_on_real_qwen_slice(model: nn.Module, token_ids: torch.Tensor) -> bool:
    """Verify shiftflash_sim vectorized == pure-Python scalar on a REAL Qwen2.5-0.5B Layer 0 slice."""
    captured = {}

    def cap_attn(module, q, k, v, mask, scaling, dropout=0.0, **kw):
        nrep = q.shape[1] // k.shape[1]
        kr = _repeat_kv(k, nrep)
        vr = _repeat_kv(v, nrep)
        sc = torch.matmul(q, kr.transpose(2, 3)) * scaling
        if module.layer_idx == 0 and "sc" not in captured:
            captured["sc"] = sc[0, :3, :128, :128].detach().clone()
            captured["v"] = vr[0, :3, :128, :].detach().clone()
        N = sc.shape[-1]
        cm = torch.triu(torch.full((N, N), float("-inf"), dtype=sc.dtype), diagonal=1)
        w = F.softmax(sc + cm, dim=-1)
        return torch.matmul(w, vr).transpose(1, 2).contiguous(), w

    ALL_ATTENTION_FUNCTIONS.register("tmp_qwen_scalar_check", cap_attn)
    orig_impl = model.config._attn_implementation
    model.config._attn_implementation = "tmp_qwen_scalar_check"
    try:
        with torch.no_grad():
            _ = model(token_ids[:128].unsqueeze(0))
    finally:
        model.config._attn_implementation = orig_impl

    sub_s = captured["sc"]
    sub_v = captured["v"]
    for sched in ("forward", "reverse", "dual_anchor"):
        vec = shiftflash_attention_vectorized(sub_s, sub_v, sched, delta=2, return_int_accum=True)
        ref = shiftflash_attention_scalar_ref(sub_s, sub_v, sched, delta=2)
        assert torch.equal(vec["O_all"], ref["O_all"]), f"Qwen real slice O_all mismatch {sched}"
        assert torch.equal(vec["l_all"], ref["l_all"]), f"Qwen real slice l_all mismatch {sched}"
        assert torch.equal(vec["tiles_skipped_q"], ref["tiles_skipped_q"])
        assert torch.equal(vec["elems_skipped_q"], ref["elems_skipped_q"])
        assert torch.equal(vec["rescales_q"], ref["rescales_q"])
    print("  [PASS] Bit-exact scalar vs vectorized verified on REAL Qwen2.5-0.5B Layer 0 slice (3x128x128)!", flush=True)
    return True


# ---------------------------------------------------------------------------
# Ablation Matrix Builder
# ---------------------------------------------------------------------------
def build_ablation_configs(model_key: str) -> List[ShiftFlashConfig]:
    """Build the complete Groups A, B, C ablation matrix for a model."""
    # Note: on Qwen2.5-0.5B, we include BOTH raw Q6.10 CORDIC-RoPE (A3) AND 3-bit preshifted
    # CORDIC-RoPE (A3b) because Phase 2/3 profiling discovered Qwen2.5 has |K|=218.84 from k_proj.bias!
    # Uniform 0-DSP hardware config across both models: 3-bit scale-equivariant preshift on CORDIC-RoPE
    # (Group A evaluates BOTH raw Q6.10 A3 and 3-bit preshifted A3b to prove the Qwen2.5 |K|=219 fix!)
    best_rope = "cordic_preshift3b"

    cfgs: List[ShiftFlashConfig] = [
        # === Group A: Individual Zero-DSP Non-GEMM Component Isolation (FP32 Weights) ===
        ShiftFlashConfig(
            name="A0_fp32_baseline",
            description="Exact FP32 baseline reference",
        ),
        ShiftFlashConfig(
            name="A1_naive_q610_rmsnorm_no_preshift",
            description="Naive Q6.10 RMSNorm (+/-32 clip, NO preshift) — proves collapse on massive activations",
            rmsnorm_mode="naive_q610",
        ),
        ShiftFlashConfig(
            name="A2_deferred_0dsp_rmsnorm_preshift4b",
            description="Deferred 0-DSP RMSNorm (4-bit preshift s_tok in [0..15], 6-bit dyn_sq, CSD 1/D, 32b LOD + 128x12b rsqrt LUT)",
            rmsnorm_mode="deferred_0dsp",
        ),
        ShiftFlashConfig(
            name="A3_cordic_rope_bam32_10stage",
            description="Zero-DSP BAM-32 10-Stage CORDIC-RoPE (raw Q6.10) + offline 1/K_10^2 gain folding",
            rope_mode="cordic_raw",
        ),
        ShiftFlashConfig(
            name="A3b_cordic_rope_bam32_10stage_preshift3b",
            description="Zero-DSP BAM-32 10-Stage CORDIC-RoPE + 3-bit scale-equivariant preshift s_rope in [0..7] (eliminates Qwen2.5 |K|=219 clipping)",
            rope_mode="cordic_preshift3b",
        ),
        ShiftFlashConfig(
            name="A4a_swiglu_q610_no_preshift",
            description="Zero-DSP Fixed exp_030 SwiGLU + 0-DSP Booth Gate Multiply in raw Q6.10 (+/-32 clip)",
            swiglu_mode="q610_raw",
        ),
        ShiftFlashConfig(
            name="A4b_swiglu_preshifted_0dsp",
            description="Zero-DSP Fixed exp_030 SwiGLU + 0-DSP Booth Gate Multiply with 2-bit per-token preshift (0 DSP)",
            swiglu_mode="preshift_0dsp",
        ),
        ShiftFlashConfig(
            name="A5_shiftflash_attn_dual_anchor_delta2",
            description="Zero-DSP Dual-Anchor Shift-Rescaled FlashAttention (tile_bc=32, f=5, r=6, p=12, o_guard=4, delta=2, tau=11)",
            attn_mode="shiftflash_dual_anchor",
            attn_delta=2,
        ),
        ShiftFlashConfig(
            name="A5b_shiftflash_attn_dual_anchor_delta3",
            description="Zero-DSP Dual-Anchor Shift-Rescaled FlashAttention (delta=3, tau=12)",
            attn_mode="shiftflash_dual_anchor",
            attn_delta=3,
        ),
        ShiftFlashConfig(
            name="A5c_shiftflash_attn_dual_anchor_delta1",
            description="Zero-DSP Dual-Anchor Shift-Rescaled FlashAttention (delta=1, tau=10 — aggressive V-skip Pareto point)",
            attn_mode="shiftflash_dual_anchor",
            attn_delta=1,
        ),
        ShiftFlashConfig(
            name="A6_all_4_0dsp_nongemm_fp32w_delta2",
            description="ALL FOUR Zero-DSP Non-GEMM Engines Combined (A2 + best A3 + A4b + A5 delta=2) with FP32 weights",
            rmsnorm_mode="deferred_0dsp",
            rope_mode=best_rope,
            swiglu_mode="preshift_0dsp",
            attn_mode="shiftflash_dual_anchor",
            attn_delta=2,
        ),
        ShiftFlashConfig(
            name="A6b_all_4_0dsp_nongemm_fp32w_delta3",
            description="ALL FOUR Zero-DSP Non-GEMM Engines Combined (A2 + best A3 + A4b + A5b delta=3) with FP32 weights",
            rmsnorm_mode="deferred_0dsp",
            rope_mode=best_rope,
            swiglu_mode="preshift_0dsp",
            attn_mode="shiftflash_dual_anchor",
            attn_delta=3,
        ),
        # === Group B: FlashNorm + W4A8 Quantization Showdown (Group-32 & Group-128) ===
        ShiftFlashConfig(
            name="B1_w4a8_g32_std_2pass",
            description="Standard 2-Pass FP32 RMSNorm + W4A8 Group-32 (requires replay BRAM & stall)",
            rmsnorm_mode="fp32",
            linear_mode="w4a8",
            w_group_size=32,
            a_quant_mode="group",
            gamma_mode="std_2pass",
        ),
        ShiftFlashConfig(
            name="B2_w4a8_g32_naive_flashnorm",
            description="Naive FlashNorm gamma-folding into W4A8 Group-32 (0 replay BRAM)",
            rmsnorm_mode="fp32",
            linear_mode="w4a8",
            w_group_size=32,
            a_quant_mode="group",
            gamma_mode="naive_flashnorm",
        ),
        ShiftFlashConfig(
            name="B3_w4a8_g32_dyadic_gamma_ours",
            description="Calibration-Free Dyadic gamma-Migration + Deferred 0-DSP RMSNorm + W4A8 Group-32 (0 DSP, 0 replay BRAM, 0 cal)",
            rmsnorm_mode="deferred_0dsp",
            linear_mode="w4a8",
            w_group_size=32,
            a_quant_mode="group",
            gamma_mode="dyadic_gamma",
        ),
        ShiftFlashConfig(
            name="B4_w4a8_g128_std_2pass",
            description="Standard 2-Pass FP32 RMSNorm + W4A8 Group-128",
            rmsnorm_mode="fp32",
            linear_mode="w4a8",
            w_group_size=128,
            a_quant_mode="group",
            gamma_mode="std_2pass",
        ),
        ShiftFlashConfig(
            name="B5_w4a8_g128_naive_flashnorm",
            description="Naive FlashNorm gamma-folding into W4A8 Group-128 (0 replay BRAM)",
            rmsnorm_mode="fp32",
            linear_mode="w4a8",
            w_group_size=128,
            a_quant_mode="group",
            gamma_mode="naive_flashnorm",
        ),
        ShiftFlashConfig(
            name="B6_w4a8_g128_dyadic_gamma_ours",
            description="Calibration-Free Dyadic gamma-Migration + Deferred 0-DSP RMSNorm + W4A8 Group-128 (0 DSP, 0 replay BRAM, 0 cal)",
            rmsnorm_mode="deferred_0dsp",
            linear_mode="w4a8",
            w_group_size=128,
            a_quant_mode="group",
            gamma_mode="dyadic_gamma",
        ),
        # === Group C: KV-Cache Quantization & Full End-to-End ShiftFlash-Former ===
        ShiftFlashConfig(
            name="C1_full_shiftflash_w4a8_g32_fpkv",
            description="Full End-to-End ShiftFlash-Former (W4A8 G32 + Dyadic gamma + Deferred 0-DSP RMSNorm + BAM-32 CORDIC-RoPE + Dual-Anchor ShiftFlash d=2 + 0-DSP SwiGLU) + FP16 KV",
            rmsnorm_mode="deferred_0dsp",
            rope_mode=best_rope,
            swiglu_mode="preshift_0dsp",
            attn_mode="shiftflash_dual_anchor",
            attn_delta=2,
            linear_mode="w4a8",
            w_group_size=32,
            a_quant_mode="group",
            gamma_mode="dyadic_gamma",
            kv_mode="fp16",
        ),
        ShiftFlashConfig(
            name="C2_full_shiftflash_w4a8_g32_int8kv",
            description="FLAGSHIP COMPLETE HARDWARE MODEL: Full End-to-End ShiftFlash-Former + INT8 Group-32 KV Cache",
            rmsnorm_mode="deferred_0dsp",
            rope_mode=best_rope,
            swiglu_mode="preshift_0dsp",
            attn_mode="shiftflash_dual_anchor",
            attn_delta=2,
            linear_mode="w4a8",
            w_group_size=32,
            a_quant_mode="group",
            gamma_mode="dyadic_gamma",
            kv_mode="int8_g32",
        ),
        ShiftFlashConfig(
            name="C3_full_shiftflash_w4a8_g32_int4kv",
            description="Full End-to-End ShiftFlash-Former + INT4 Group-32 KV Cache (proves INT8 KV is Pareto knee)",
            rmsnorm_mode="deferred_0dsp",
            rope_mode=best_rope,
            swiglu_mode="preshift_0dsp",
            attn_mode="shiftflash_dual_anchor",
            attn_delta=2,
            linear_mode="w4a8",
            w_group_size=32,
            a_quant_mode="group",
            gamma_mode="dyadic_gamma",
            kv_mode="int4_g32",
        ),
    ]

    if model_key == "smollm2_135m":
        cfgs.append(
            ShiftFlashConfig(
                name="C2_with_w4_lm_head",
                description="Extra ablation: Flagship C2 + W4A8 Group-32 lm_head (detached from FP16 embed_tokens)",
                rmsnorm_mode="deferred_0dsp",
                rope_mode=best_rope,
                swiglu_mode="preshift_0dsp",
                attn_mode="shiftflash_dual_anchor",
                attn_delta=2,
                linear_mode="w4a8",
                w_group_size=32,
                a_quant_mode="group",
                gamma_mode="dyadic_gamma",
                kv_mode="int8_g32",
                quantize_lm_head=True,
            )
        )
    if model_key == "qwen2_5_0_5b":
        cfgs.append(
            ShiftFlashConfig(
                name="C2b_full_shiftflash_w4a8_g32_int8kv_tile_perchK",
                description="Hardware fix for Qwen2.5 |K|=219 bias outliers: Tile-streaming per-channel INT8 K (Bc=32) + per-token G32 INT8 V (identical scale overhead, 0 DSP)",
                rmsnorm_mode="deferred_0dsp",
                rope_mode=best_rope,
                swiglu_mode="preshift_0dsp",
                attn_mode="shiftflash_dual_anchor",
                attn_delta=2,
                linear_mode="w4a8",
                w_group_size=32,
                a_quant_mode="group",
                gamma_mode="dyadic_gamma",
                kv_mode="int8_k_t32_v_g32",
            )
        )
    return cfgs


def run_pilot_diagnostic() -> None:
    """Fast 4-chunk pilot on BOTH models to check RoPE preshift, A8 token vs group, and RECIP_LUT."""
    print("=== PILOT DIAGNOSTIC (4 chunks x 512) ===", flush=True)
    verify_all_hw_blocks_bit_exact()

    for mkey, mid in [("smollm2_135m", "HuggingFaceTB/SmolLM2-135M"), ("qwen2_5_0_5b", "Qwen/Qwen2.5-0.5B")]:
        print(f"\n--- Pilot: {mid} ---", flush=True)
        tok = AutoTokenizer.from_pretrained(mid, cache_dir=CACHE_DIR)
        ids = load_wikitext2_tokens(tok)
        model = AutoModelForCausalLM.from_pretrained(mid, cache_dir=CACHE_DIR, dtype=torch.float32)
        model.eval()
        if mkey == "qwen2_5_0_5b":
            verify_shiftflash_bit_exact_on_real_qwen_slice(model, ids)

        pilot_cfgs = [
            ShiftFlashConfig("A0_fp32", "FP32"),
            ShiftFlashConfig("A1_naive_rms", "Naive Q6.10 RMS", rmsnorm_mode="naive_q610"),
            ShiftFlashConfig("A2_0dsp_rms", "Deferred 0-DSP RMS", rmsnorm_mode="deferred_0dsp"),
            ShiftFlashConfig("A3_rope_raw", "CORDIC RoPE raw Q6.10", rope_mode="cordic_raw"),
            ShiftFlashConfig("A3b_rope_pre3b", "CORDIC RoPE preshift 3b", rope_mode="cordic_preshift3b"),
            ShiftFlashConfig("A4a_swiglu_raw", "SwiGLU raw Q6.10", swiglu_mode="q610_raw"),
            ShiftFlashConfig("A4b_swiglu_pre", "SwiGLU preshift 0-DSP", swiglu_mode="preshift_0dsp"),
            ShiftFlashConfig("A5_sf_d2_lut", "ShiftFlash d=2 + RECIP_LUT", attn_mode="shiftflash_dual_anchor", attn_delta=2, attn_use_recip_lut=True),
            ShiftFlashConfig("A5_sf_d2_f64", "ShiftFlash d=2 + f64 div", attn_mode="shiftflash_dual_anchor", attn_delta=2, attn_use_recip_lut=False),
            ShiftFlashConfig("B1_g32_2pass_grpA8", "B1 G32 std2p grpA8", linear_mode="w4a8", w_group_size=32, a_quant_mode="group", gamma_mode="std_2pass"),
            ShiftFlashConfig("B2_g32_naive_grpA8", "B2 G32 naive grpA8", linear_mode="w4a8", w_group_size=32, a_quant_mode="group", gamma_mode="naive_flashnorm"),
            ShiftFlashConfig("B3_g32_dyadic_grpA8", "B3 G32 dyadic grpA8", rmsnorm_mode="deferred_0dsp", linear_mode="w4a8", w_group_size=32, a_quant_mode="group", gamma_mode="dyadic_gamma"),
            ShiftFlashConfig("B1_g32_2pass_tokA8", "B1 G32 std2p tokA8", linear_mode="w4a8", w_group_size=32, a_quant_mode="token", gamma_mode="std_2pass"),
            ShiftFlashConfig("B2_g32_naive_tokA8", "B2 G32 naive tokA8", linear_mode="w4a8", w_group_size=32, a_quant_mode="token", gamma_mode="naive_flashnorm"),
            ShiftFlashConfig("B3_g32_dyadic_tokA8", "B3 G32 dyadic tokA8", rmsnorm_mode="deferred_0dsp", linear_mode="w4a8", w_group_size=32, a_quant_mode="token", gamma_mode="dyadic_gamma"),
        ]
        ref = None
        for i, c in enumerate(pilot_cfgs):
            m, r = evaluate_config(model, ids, c, seq_len=512, num_chunks=4, batch_size=2, ref_baseline=ref, save_ref_outputs=(i == 0))
            if i == 0:
                ref = r
            print(
                f"  {c.name:24s} | PPL={m['ppl']:9.4f} (dPPL={m['delta_ppl']:+8.4f}, {m['rel_ppl_pct']:+7.2f}%) | "
                f"top1={m['top1_token_agreement_pct']:6.2f}% | cos={m['mean_logit_cosine']} | "
                f"skip={m['avg_tile_v_skip_pct']} | {m['elapsed_sec']:.1f}s",
                flush=True,
            )
        del model
        gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Run fast 4-chunk pilot diagnostic on both models")
    parser.add_argument("--model", choices=["all", "smollm2_135m", "qwen2_5_0_5b"], default="all")
    parser.add_argument("--batch-size", type=int, default=4, help="Chunk batch size (default 4 for 4-vCPU throughput)")
    parser.add_argument("--resume", action="store_true", help="Resume from existing research_eval/real_ppl_ablations.json")
    parser.add_argument("--only", type=str, default="", help="Comma-separated list of config names to run (plus A0 ref)")
    parser.add_argument("--max-wall-sec", type=float, default=420.0, help="Soft wall-clock budget per invocation before clean stop (default 420s)")
    args = parser.parse_args()

    if args.pilot:
        run_pilot_diagnostic()
        return

    t_all = time.time()
    print("=== Phase 3: ShiftFlash-Former Real Pretrained WikiText-2 PPL & Quantization Ablation Suite ===", flush=True)
    verify_all_hw_blocks_bit_exact()

    out_path = REPO_ROOT / "research_eval" / "real_ppl_ablations.json"
    if args.resume and out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        results = {
            "metadata": {
                "dataset": "Salesforce/wikitext",
                "dataset_config": "wikitext-2-raw-v1",
                "split": "test",
                "seq_len": 512,
                "torch_version": torch.__version__,
                "num_threads": torch.get_num_threads(),
                "bit_exact_hw_verified": True,
                "lm_head_quantization_policy": "Standard AWQ/GPTQ/SmoothQuant protocol: all Transformer block linears (q,k,v,o,gate,up,down) quantized to W4A8; embed_tokens and lm_head kept FP16, plus explicit C2_with_w4_lm_head ablation on SmolLM2-135M.",
                "a8_quantization_policy": "Hardware-native group-wise symmetric INT8 (aligned with W4 group_size tiles) to isolate massive-activation outlier channels without crushing non-outlier channels; token-wise A8 failure diagnostic also documented.",
            },
            "models": {},
        }

    def save_checkpoint() -> None:
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(results, indent=2), encoding="utf-8")
        tmp.replace(out_path)

    model_specs = [
        {
            "key": "smollm2_135m",
            "hf_id": "HuggingFaceTB/SmolLM2-135M",
            "std_chunks": 64,
            "ext_chunks": 128,
        },
        {
            "key": "qwen2_5_0_5b",
            "hf_id": "Qwen/Qwen2.5-0.5B",
            "std_chunks": 32,
            "ext_chunks": 64,
        },
    ]

    only_set = set(x.strip() for x in args.only.split(",") if x.strip()) if args.only else set()
    budget_hit = False

    for spec in model_specs:
        mkey = spec["key"]
        if args.model != "all" and mkey != args.model:
            continue

        hf_id = spec["hf_id"]
        std_chunks = spec["std_chunks"]
        ext_chunks = spec["ext_chunks"]
        print(f"\n==================== {hf_id} (std={std_chunks} chunks, ext={ext_chunks} chunks) ====================", flush=True)

        tok = AutoTokenizer.from_pretrained(hf_id, cache_dir=CACHE_DIR)
        ids = load_wikitext2_tokens(tok)
        model = AutoModelForCausalLM.from_pretrained(hf_id, cache_dir=CACHE_DIR, dtype=torch.float32)
        model.eval()

        m_entry = results["models"].setdefault(
            mkey,
            {
                "hf_id": hf_id,
                "std_chunks": std_chunks,
                "std_tokens": std_chunks * 512,
                "ext_chunks": ext_chunks,
                "ext_tokens": ext_chunks * 512,
                "ablations": {},
                "extended_validation": {},
            },
        )

        if mkey == "qwen2_5_0_5b" and not m_entry.get("qwen_real_slice_bit_exact_verified"):
            m_entry["qwen_real_slice_bit_exact_verified"] = verify_shiftflash_bit_exact_on_real_qwen_slice(model, ids)
            save_checkpoint()

        cfgs = build_ablation_configs(mkey)
        a0_cfg = cfgs[0]
        ref_cache_path = REPO_ROOT / "research_eval" / f".ref_cache_{mkey}.pt"

        # Load cached A0 reference outputs if resuming, else compute A0 once and cache!
        if args.resume and ref_cache_path.exists() and a0_cfg.name in m_entry["ablations"]:
            ref_std = torch.load(ref_cache_path, weights_only=False)
            print(f"  [CACHE] Loaded {ref_cache_path.name} (A0 PPL={ref_std['ppl']:.4f})", flush=True)
        else:
            print(f"  [RUN] {mkey} :: {a0_cfg.name} ({std_chunks} chunks x 512)...", flush=True)
            a0_m, ref_std = evaluate_config(
                model, ids, a0_cfg, seq_len=512, num_chunks=std_chunks,
                batch_size=args.batch_size, ref_baseline=None, save_ref_outputs=True,
            )
            m_entry["ablations"][a0_cfg.name] = a0_m
            torch.save(ref_std, ref_cache_path)
            save_checkpoint()
            print(
                f"  [DONE] {a0_cfg.name:40s} | PPL={a0_m['ppl']:8.4f} | {a0_m['elapsed_sec']:5.1f}s",
                flush=True,
            )

        for cfg in cfgs[1:]:
            if only_set and cfg.name not in only_set:
                continue
            if args.resume and cfg.name in m_entry["ablations"] and not only_set:
                print(f"  [SKIP] {mkey} :: {cfg.name} (already in JSON)", flush=True)
                continue

            if (time.time() - t_all) >= args.max_wall_sec:
                print(f"  [BUDGET] Soft wall-clock limit {args.max_wall_sec:.0f}s reached before {cfg.name}; stopping cleanly for resume.", flush=True)
                budget_hit = True
                break

            print(f"  [RUN] {mkey} :: {cfg.name} ({std_chunks} chunks x 512)...", flush=True)
            m, _ = evaluate_config(
                model, ids, cfg, seq_len=512, num_chunks=std_chunks,
                batch_size=args.batch_size, ref_baseline=ref_std, save_ref_outputs=False,
            )
            m_entry["ablations"][cfg.name] = m
            save_checkpoint()
            skip_str = f"skip={m['avg_tile_v_skip_pct']:.2f}%/{m['avg_elem_pv_skip_pct']:.2f}%" if m["avg_tile_v_skip_pct"] is not None else "skip=N/A"
            print(
                f"  [DONE] {cfg.name:40s} | PPL={m['ppl']:8.4f} ({m['delta_ppl']:+7.4f}, {m['rel_ppl_pct']:+6.2f}%) | "
                f"top1={m['top1_token_agreement_pct']:6.2f}% | cos={m['mean_logit_cosine']} | {skip_str} | {m['elapsed_sec']:5.1f}s",
                flush=True,
            )

        del ref_std
        gc.collect()

        if budget_hit:
            del model
            gc.collect()
            break

        # Extended Slice Validation (128 chunks SmolLM2 / 64 chunks Qwen2.5) on FP32 Baseline + Flagship C2
        ext_needed = (not only_set) or ("EXTENDED" in only_set)
        if ext_needed:
            c2_cfg = next(c for c in cfgs if c.name == "C2_full_shiftflash_w4a8_g32_int8kv")
            ref_ext_cache = REPO_ROOT / "research_eval" / f".ref_cache_ext_{mkey}.pt"
            if not (args.resume and "C2_full_shiftflash_w4a8_g32_int8kv" in m_entry["extended_validation"]):
                if (time.time() - t_all) >= args.max_wall_sec:
                    print(f"  [BUDGET] Soft wall-clock limit reached before EXTENDED validation; stopping cleanly for resume.", flush=True)
                    budget_hit = True
                    del model
                    gc.collect()
                    break

                if args.resume and ref_ext_cache.exists() and "A0_fp32_baseline" in m_entry["extended_validation"]:
                    ref_ext = torch.load(ref_ext_cache, weights_only=False)
                    print(f"  [CACHE EXT] Loaded {ref_ext_cache.name} (A0 EXT PPL={ref_ext['ppl']:.4f})", flush=True)
                else:
                    print(f"\n  [EXTENDED] {mkey} :: A0_fp32_baseline ({ext_chunks} chunks = {ext_chunks*512} tokens)...", flush=True)
                    ext_a0, ref_ext = evaluate_config(
                        model, ids, a0_cfg, seq_len=512, num_chunks=ext_chunks,
                        batch_size=args.batch_size, ref_baseline=None, save_ref_outputs=True,
                    )
                    m_entry["extended_validation"]["A0_fp32_baseline"] = ext_a0
                    torch.save(ref_ext, ref_ext_cache)
                    save_checkpoint()
                    print(f"  [DONE EXT] A0_fp32_baseline | PPL={ext_a0['ppl']:8.4f} | {ext_a0['elapsed_sec']:5.1f}s", flush=True)

                if (time.time() - t_all) >= args.max_wall_sec:
                    print(f"  [BUDGET] Soft wall-clock limit reached before EXTENDED C2; stopping cleanly for resume.", flush=True)
                    budget_hit = True
                    del ref_ext, model
                    gc.collect()
                    break

                if mkey == "qwen2_5_0_5b" and ext_chunks == 64:
                    # Run 64 chunks in two 100%-exact additive 32-chunk halves to stay comfortably under 600s!
                    half_cache = REPO_ROOT / "research_eval" / f".ext_c2_half1_{mkey}.json"
                    if args.resume and half_cache.exists():
                        h1_raw = json.loads(half_cache.read_text(encoding="utf-8"))
                        print(f"  [CACHE EXT H1] Loaded {half_cache.name} (chunks 0..31)", flush=True)
                    else:
                        print(f"  [EXTENDED H1] {mkey} :: C2 chunks 0..31...", flush=True)
                        m_h1, _ = evaluate_config(
                            model, ids, c2_cfg, seq_len=512, num_chunks=32,
                            batch_size=args.batch_size, ref_baseline=ref_ext,
                            save_ref_outputs=False, start_chunk=0, return_raw_sums=True,
                        )
                        h1_raw = m_h1["_raw"]
                        half_cache.write_text(json.dumps(h1_raw, indent=2), encoding="utf-8")
                        print(f"  [DONE EXT H1] chunks 0..31 PPL={m_h1['ppl']:.4f} ({h1_raw['elapsed_sec']:.1f}s)", flush=True)

                    if (time.time() - t_all) >= args.max_wall_sec:
                        print(f"  [BUDGET] Soft wall-clock limit reached before EXTENDED C2 H2; stopping cleanly for resume.", flush=True)
                        budget_hit = True
                        del ref_ext, model
                        gc.collect()
                        break

                    print(f"  [EXTENDED H2] {mkey} :: C2 chunks 32..63...", flush=True)
                    m_h2, _ = evaluate_config(
                        model, ids, c2_cfg, seq_len=512, num_chunks=32,
                        batch_size=args.batch_size, ref_baseline=ref_ext,
                        save_ref_outputs=False, start_chunk=32, return_raw_sums=True,
                    )
                    h2_raw = m_h2["_raw"]
                    tot_nll = h1_raw["total_nll"] + h2_raw["total_nll"]
                    tot_pred = h1_raw["total_pred"] + h2_raw["total_pred"]
                    avg_nll = tot_nll / tot_pred
                    ppl_all = math.exp(avg_nll)
                    ref_ppl = ref_ext["ppl"]
                    tot_t1m = h1_raw["top1_match"] + h2_raw["top1_match"]
                    tot_t1t = h1_raw["top1_total"] + h2_raw["top1_total"]
                    tot_cs = h1_raw["cos_sum"] + h2_raw["cos_sum"]
                    tot_cc = h1_raw["cos_count"] + h2_raw["cos_count"]
                    tot_ts = h1_raw["tiles_skipped"] + h2_raw["tiles_skipped"]
                    tot_tt = h1_raw["tiles_total"] + h2_raw["tiles_total"]
                    tot_es = h1_raw["elems_skipped"] + h2_raw["elems_skipped"]
                    tot_et = h1_raw["elems_total"] + h2_raw["elems_total"]
                    tot_rs = h1_raw["rescales"] + h2_raw["rescales"]
                    tot_nr = h1_raw["num_rows"] + h2_raw["num_rows"]
                    ext_c2 = {
                        "name": c2_cfg.name,
                        "description": c2_cfg.description,
                        "config": asdict(c2_cfg),
                        "seq_len": 512,
                        "num_chunks": 64,
                        "total_tokens": 64 * 512,
                        "predicted_tokens": tot_pred,
                        "avg_nll": round(avg_nll, 6),
                        "ppl": round(ppl_all, 4),
                        "elapsed_sec": round(h1_raw["elapsed_sec"] + h2_raw["elapsed_sec"], 2),
                        "delta_ppl": round(ppl_all - ref_ppl, 4),
                        "rel_ppl_pct": round(100.0 * (ppl_all - ref_ppl) / ref_ppl, 4),
                        "top1_token_agreement_pct": round(100.0 * tot_t1m / max(tot_t1t, 1), 4),
                        "mean_logit_cosine": round(tot_cs / max(tot_cc, 1), 6) if tot_cc > 0 else None,
                        "logit_cosine_tokens": tot_cc,
                        "avg_tile_v_skip_pct": round(100.0 * tot_ts / max(tot_tt, 1), 4),
                        "avg_elem_pv_skip_pct": round(100.0 * tot_es / max(tot_et, 1), 4),
                        "avg_rescales_per_row": round(tot_rs / max(tot_nr, 1), 4),
                    }
                else:
                    print(f"  [EXTENDED] {mkey} :: C2_full_shiftflash_w4a8_g32_int8kv ({ext_chunks} chunks = {ext_chunks*512} tokens)...", flush=True)
                    ext_c2, _ = evaluate_config(
                        model, ids, c2_cfg, seq_len=512, num_chunks=ext_chunks,
                        batch_size=args.batch_size, ref_baseline=ref_ext, save_ref_outputs=False,
                    )
                m_entry["extended_validation"]["C2_full_shiftflash_w4a8_g32_int8kv"] = ext_c2
                save_checkpoint()
                print(
                    f"  [DONE EXT] C2_full_shiftflash_w4a8_g32_int8kv | PPL={ext_c2['ppl']:8.4f} "
                    f"({ext_c2['delta_ppl']:+7.4f}, {ext_c2['rel_ppl_pct']:+6.2f}%) | "
                    f"top1={ext_c2['top1_token_agreement_pct']:6.2f}% | cos={ext_c2['mean_logit_cosine']} | "
                    f"skip={ext_c2['avg_tile_v_skip_pct']:.2f}%/{ext_c2['avg_elem_pv_skip_pct']:.2f}% | {ext_c2['elapsed_sec']:5.1f}s",
                    flush=True,
                )
                del ref_ext

        del model
        gc.collect()

    results["metadata"]["last_batch_wall_clock_sec"] = round(time.time() - t_all, 2)
    save_checkpoint()
    status_str = "PAUSED_FOR_RESUME" if budget_hit else "COMPLETE"
    print(f"\n=== PHASE 3 BATCH {status_str} in {results['metadata']['last_batch_wall_clock_sec']:.1f}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
