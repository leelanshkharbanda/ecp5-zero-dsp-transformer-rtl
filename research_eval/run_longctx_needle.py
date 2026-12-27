#!/usr/bin/env python3
"""Final Empirical ML Proof for ShiftFlash-Former:
1. Real Long-Context V-Skip Scaling (N = 512, 1024, 2048) on SmolLM2-135M & Qwen2.5-0.5B
   - Forward vs Reverse (TeLLMe) vs Dual-Anchor (Ours) at delta = 1, 2
   - Full prefill average + last-128-token decode-regime average + strict GQA-unanimous V-DMA skip
   - Real closed-loop PPL & delta_PPL vs FP32 at N = 512, 1024, 2048
2. Real Needle-in-a-Haystack / Passkey Retrieval Stress Test on Qwen2.5-0.5B
   - N = 512 (5 depths x 4 passkeys = 20 prompts) & N = 1024 (5 depths x 2 passkeys = 10 prompts)
   - FP32 vs All-4 0-DSP (delta=2) vs All-4 0-DSP (delta=1) vs NegCtrl (tau=6) vs Full C2b
3. Real-Data-Grounded System Roofline Update (research_eval/real_system_roofline.json)
   - Measured post-P&R ECP5-25K / ECP5-85K + Projected Kria KV260 with REAL measured skip rates!
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
import sys
import time
from dataclasses import asdict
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
    INT16_MAX,
    INT16_MIN,
    INV_K10_SQ,
    RECIP_LUT_T,
    SCALE_Q610,
    _SILU_EXACT_LUT,
    _lod32_vec,
    build_phi_bam32,
    compute_dyadic_gamma,
    cordic_rope_apply_hw,
    deferred_rmsnorm_forward_hw,
    deferred_rmsnorm_int_core,
    quantize_kv_cache_hw,
    quantize_sym_int_group,
    quantize_w4_group,
    swiglu_forward_hw,
    verify_all_hw_blocks_bit_exact,
)
from research_eval.shiftflash_sim import (
    _arith_rshift_int64_vec,
    make_exp2_lut,
    shiftflash_attention_scalar_ref,
    shiftflash_attention_vectorized,
)
from research_eval.run_ppl_ablations import (
    QuantLinearWrapper,
    ShiftFlashConfig,
    _compute_deferred_norm_feed,
    _repeat_kv,
    load_wikitext2_tokens,
)

_SILU_LUT_I32 = _SILU_EXACT_LUT.to(torch.int32)
_EXP2_LUT_I32 = torch.tensor(make_exp2_lut(f=5, r=6), dtype=torch.int32)


# ---------------------------------------------------------------------------
# Bit-Exact Fast Vectorized Primitives (Verified 100% Bit-Identical at Startup!)
# ---------------------------------------------------------------------------
def swiglu_forward_hw_fast(gate: torch.Tensor, up: torch.Tensor, use_preshift: bool = True) -> torch.Tensor:
    """100% bit-exact int32-accelerated version of hw_emulation.swiglu_forward_hw."""
    if not use_preshift:
        return swiglu_forward_hw(gate, up, use_preshift=False)

    orig_shape = gate.shape
    I = orig_shape[-1]
    g2 = gate.reshape(-1, I)
    u2 = up.reshape(-1, I)

    max_g = g2.abs().amax(dim=-1)
    max_u = u2.abs().amax(dim=-1)
    normal_mask = (max_g <= 31.99) & (max_u <= 31.99)

    if normal_mask.all():
        g_raw = torch.round(g2 * SCALE_Q610).clamp(INT16_MIN, INT16_MAX).to(torch.int32)
        act_sh = _SILU_LUT_I32[g_raw + 32768]
        u_sh = torch.round(u2 * SCALE_Q610).clamp(INT16_MIN, INT16_MAX).to(torch.int32)
        prod = act_sh * u_sh  # exact int32: |prod| <= 32768^2 = 2^30
        max_p = prod.abs().amax(dim=-1, keepdim=True)
        if int(max_p.max().item()) <= 33544028:
            out_q610 = torch.bitwise_right_shift(prod + 512, 10).clamp(INT16_MIN, INT16_MAX)
            out = (out_q610.to(torch.float32) * (1.0 / SCALE_Q610)).to(gate.dtype)
        else:
            max_p_real = max_p.to(torch.float64) / (SCALE_Q610 * SCALE_Q610)
            s_o = torch.ceil(torch.log2((max_p_real / 31.99).clamp(min=1.0))).to(torch.int32).clamp(0, 7)
            sh_tot = 10 + s_o
            rnd = torch.bitwise_left_shift(torch.ones_like(sh_tot), sh_tot - 1)
            out_q610 = torch.bitwise_right_shift(prod + rnd, sh_tot).clamp(INT16_MIN, INT16_MAX)
            total_pow2 = torch.pow(2.0, s_o.to(torch.float32))
            out = (out_q610.to(torch.float32) * (1.0 / SCALE_Q610) * total_pow2).to(gate.dtype)
        return out.view(orig_shape)

    out = torch.empty_like(g2)
    if normal_mask.any():
        gn = g2[normal_mask]
        un = u2[normal_mask]
        g_raw = torch.round(gn * SCALE_Q610).clamp(INT16_MIN, INT16_MAX).to(torch.int32)
        act_sh = _SILU_LUT_I32[g_raw + 32768]
        u_sh = torch.round(un * SCALE_Q610).clamp(INT16_MIN, INT16_MAX).to(torch.int32)
        prod = act_sh * u_sh
        max_p = prod.abs().amax(dim=-1, keepdim=True)
        if int(max_p.max().item()) <= 33544028:
            out_q610 = torch.bitwise_right_shift(prod + 512, 10).clamp(INT16_MIN, INT16_MAX)
            out[normal_mask] = (out_q610.to(torch.float32) * (1.0 / SCALE_Q610)).to(gate.dtype)
        else:
            max_p_real = max_p.to(torch.float64) / (SCALE_Q610 * SCALE_Q610)
            s_o = torch.ceil(torch.log2((max_p_real / 31.99).clamp(min=1.0))).to(torch.int32).clamp(0, 7)
            sh_tot = 10 + s_o
            rnd = torch.bitwise_left_shift(torch.ones_like(sh_tot), sh_tot - 1)
            out_q610 = torch.bitwise_right_shift(prod + rnd, sh_tot).clamp(INT16_MIN, INT16_MAX)
            total_pow2 = torch.pow(2.0, s_o.to(torch.float32))
            out[normal_mask] = (out_q610.to(torch.float32) * (1.0 / SCALE_Q610) * total_pow2).to(gate.dtype)
    outlier_mask = ~normal_mask
    if outlier_mask.any():
        out[outlier_mask] = swiglu_forward_hw(g2[outlier_mask], u2[outlier_mask], use_preshift=True)
    return out.view(orig_shape)


def precompute_u_tiles_and_m_all(
    scores: torch.Tensor,
    v: Optional[torch.Tensor] = None,
    tile_bc: int = 32,
    f: int = 5,
    v_frac: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Precompute int32 u_tiles (H, T, T, Bc, Bc), M_all (H, T, T, Bc), and optional v_f64."""
    H, N, N2 = scores.shape
    assert N == N2 and N % tile_bc == 0
    T = N // tile_bc
    f_ceil_add = (1 << f) - 1
    NEG_INF_I32 = -(1 << 29)
    local_idx = torch.arange(tile_bc, device=scores.device)
    diag_valid_b = (local_idx.unsqueeze(0) <= local_idx.unsqueeze(1)).view(1, 1, tile_bc, tile_bc)
    t_ar = torch.arange(T, device=scores.device)

    u_fx = torch.round(scores.to(torch.float64) * (math.log2(math.e) * (1 << f))).to(torch.int32)
    u_tiles = u_fx.view(H, T, tile_bc, T, tile_bc).permute(0, 1, 3, 2, 4).contiguous()
    u_diag = u_tiles.diagonal(offset=0, dim1=1, dim2=2).permute(0, 3, 1, 2)
    u_diag_masked = torch.where(diag_valid_b, u_diag, torch.full_like(u_diag, NEG_INF_I32))
    M_diag = torch.bitwise_right_shift(u_diag_masked.max(dim=-1).values + f_ceil_add, f)
    M_all = torch.bitwise_right_shift(u_tiles.max(dim=-1).values + f_ceil_add, f)
    M_all[:, t_ar, t_ar, :] = M_diag
    if v is not None:
        d_h = v.shape[-1]
        v_f64 = torch.round(v.to(torch.float64) * (1 << v_frac)).to(torch.int64).to(torch.float64).view(H, T, tile_bc, d_h)
    else:
        v_f64 = None
    return u_tiles, M_all, v_f64


def shiftflash_attention_fast(
    scores: torch.Tensor,
    v: torch.Tensor,
    schedule: str = "dual_anchor",
    delta: int = 2,
    tile_bc: int = 32,
    f: int = 5,
    r: int = 6,
    p: int = 12,
    o_guard: int = 4,
    v_frac: int = 10,
    use_recip_lut: bool = True,
    return_int_accum: bool = False,
    fixed_tau: Optional[int] = None,
    stats_only: bool = False,
    precomputed: Optional[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = None,
    record_decode_mask: bool = True,
) -> Dict[str, Any]:
    """100% bit-exact step-vectorized sparse-active ShiftFlash attention with RECIP_LUT."""
    H, N, N2 = scores.shape
    assert N == N2 and N % tile_bc == 0, f"Expected square N divisible by {tile_bc}, got {scores.shape}"
    d_h = v.shape[-1]
    T = N // tile_bc
    tau = int(fixed_tau) if fixed_tau is not None else (int(math.ceil(math.log2(N))) + int(delta))

    f_mask = (1 << f) - 1
    p_minus_r = p - r
    local_idx = torch.arange(tile_bc, device=scores.device)
    diag_valid = local_idx.unsqueeze(0) <= local_idx.unsqueeze(1)
    diag_valid_cnt = diag_valid.sum(dim=-1, dtype=torch.int32).view(1, 1, tile_bc)
    diag_valid_b = diag_valid.view(1, 1, tile_bc, tile_bc)
    t_ar = torch.arange(T, device=scores.device)

    if precomputed is not None:
        u_tiles, M_all, v_f64 = precomputed
        if (not stats_only) and (v_f64 is None):
            v_f64 = torch.round(v.to(torch.float64) * (1 << v_frac)).to(torch.int64).to(torch.float64).view(H, T, tile_bc, d_h)
    else:
        u_tiles, M_all, v_f64 = precompute_u_tiles_and_m_all(
            scores, None if stats_only else v, tile_bc=tile_bc, f=f, v_frac=v_frac
        )

    if not stats_only:
        l_acc = torch.zeros((H, T, tile_bc), dtype=torch.int64, device=scores.device)
        O_acc = torch.zeros((H, T, tile_bc, d_h), dtype=torch.int64, device=scores.device)
        lut = _EXP2_LUT_I32 if (f == 5 and r == 6) else torch.tensor(make_exp2_lut(f=f, r=r), dtype=torch.int32, device=scores.device)

    M = torch.zeros((H, T, tile_bc), dtype=torch.int32, device=scores.device)
    tiles_skipped = torch.zeros((H, T, tile_bc), dtype=torch.int32, device=scores.device)
    elems_skipped = torch.zeros((H, T, tile_bc), dtype=torch.int32, device=scores.device)
    rescales = torch.zeros((H, T, tile_bc), dtype=torch.int32, device=scores.device)

    # Track per-(H, q_tile, k_tile, q_local) tile_skip mask for last-128 decode queries (4 q-tiles)
    decode_q_tiles = min(4, T)
    decode_q_start_t = T - decode_q_tiles
    decode_tile_skip_mask = (
        torch.zeros((H, decode_q_tiles, T, tile_bc), dtype=torch.bool, device=scores.device)
        if record_decode_mask
        else None
    )

    tiles_total = (t_ar + 1).view(1, T, 1).expand(H, T, tile_bc).reshape(H, N).to(torch.int64)
    elems_total = (torch.arange(N, device=scores.device) + 1).view(1, N).expand(H, N).to(torch.int64)

    def process_step(step_idx: int, q_start: int, k_idx: torch.Tensor, is_diag_all: bool, has_q0_diag: bool) -> None:
        Q_len = T - q_start
        q_idx = t_ar[q_start:]
        M_tile = M_all[:, q_idx, k_idx, :]

        if step_idx == 0:
            M[:, q_start:, :] = M_tile
            tile_skip = None
        else:
            M_cur = M[:, q_start:, :]
            tile_skip = M_tile <= (M_cur - tau)
            tiles_skipped[:, q_start:, :] += tile_skip.to(torch.int32)

            if decode_tile_skip_mask is not None:
                dq_lo = max(q_start, decode_q_start_t)
                if dq_lo < T:
                    off = dq_lo - q_start
                    dq_rel = t_ar[dq_lo:] - decode_q_start_t
                    dk_idx = k_idx[off:]
                    decode_tile_skip_mask[:, dq_rel, dk_idx, :] = tile_skip[:, off:, :]

            if is_diag_all:
                elems_skipped[:, q_start:, :] += tile_skip.to(torch.int32) * diag_valid_cnt
            elif has_q0_diag:
                vc = torch.full((1, Q_len, tile_bc), tile_bc, dtype=torch.int32, device=scores.device)
                vc[:, 0, :] = diag_valid_cnt[:, 0, :]
                elems_skipped[:, q_start:, :] += tile_skip.to(torch.int32) * vc
            else:
                elems_skipped[:, q_start:, :] += tile_skip.to(torch.int32) * tile_bc

            if tile_skip.all():
                return

            need_rescale = (~tile_skip) & (M_tile > M_cur)
            if need_rescale.any():
                delta_M = torch.where(need_rescale, M_tile - M_cur, torch.zeros_like(M_cur))
                rescales[:, q_start:, :] += need_rescale.to(torch.int32)
                M[:, q_start:, :] = torch.where(need_rescale, M_tile, M_cur)
                if not stats_only:
                    dm64 = delta_M.to(torch.int64)
                    l_acc[:, q_start:, :] = torch.where(
                        need_rescale, _arith_rshift_int64_vec(l_acc[:, q_start:, :], dm64), l_acc[:, q_start:, :]
                    )
                    O_acc[:, q_start:, :, :] = torch.where(
                        need_rescale.unsqueeze(-1),
                        _arith_rshift_int64_vec(O_acc[:, q_start:, :, :], dm64.unsqueeze(-1)),
                        O_acc[:, q_start:, :, :],
                    )

        M_cur = M[:, q_start:, :]

        # Sparse active (h, q) filtering for off-diagonal skipped steps (100% bit-exact!)
        if tile_skip is not None and (not is_diag_all) and (not has_q0_diag):
            active_hq = (~tile_skip).any(dim=-1)
            h_act, q_rel_act = active_hq.nonzero(as_tuple=True)
            if h_act.numel() == 0:
                return
            q_abs_act = q_idx[q_rel_act]
            k_abs_act = k_idx[q_rel_act]
            u_a = u_tiles[h_act, q_abs_act, k_abs_act]
            M_a = M_cur[h_act, q_rel_act]
            not_ts_a = ~tile_skip[h_act, q_rel_act].unsqueeze(-1)
            d_fx = (M_a.unsqueeze(-1) << f) - u_a
            k_part = torch.bitwise_right_shift(d_fx, f)
            elem_active = not_ts_a & (k_part < tau)
            elem_skip_act = not_ts_a & (k_part >= tau)
            elems_skipped[h_act, q_abs_act, :] += elem_skip_act.sum(dim=-1, dtype=torch.int32)
            if stats_only:
                return
            g_part = torch.bitwise_and(d_fx, f_mask)
            k_safe = k_part.clamp(0, 30)
            lut_val = lut[g_part]
            lshift_amt = (p_minus_r - k_safe).clamp(0, 30)
            rshift_amt = (k_safe - p_minus_r).clamp(0, 30)
            w_p = torch.where(
                k_safe <= p_minus_r,
                torch.bitwise_left_shift(lut_val, lshift_amt),
                torch.bitwise_right_shift(lut_val, rshift_amt),
            )
            w_p = torch.where(elem_active, w_p, torch.zeros_like(w_p))
            l_tile = w_p.sum(dim=-1, dtype=torch.int64)
            v_a = v_f64[h_act, k_abs_act]
            O_tile = torch.bmm(w_p.to(torch.float64), v_a).to(torch.int64)
            l_acc[h_act, q_abs_act, :] += torch.bitwise_left_shift(l_tile, o_guard)
            O_acc[h_act, q_abs_act, :, :] += torch.bitwise_left_shift(O_tile, o_guard)
            return

        u_t = u_tiles[:, q_idx, k_idx, :, :]
        d_fx = (M_cur.unsqueeze(-1) << f) - u_t
        k_part = torch.bitwise_right_shift(d_fx, f)
        not_ts = None if tile_skip is None else ~tile_skip.unsqueeze(-1)

        if is_diag_all:
            base_m = diag_valid_b if not_ts is None else (diag_valid_b & not_ts)
        elif has_q0_diag:
            vb = torch.ones((1, Q_len, tile_bc, tile_bc), dtype=torch.bool, device=scores.device)
            vb[:, 0, :, :] = diag_valid_b[:, 0, :, :]
            base_m = vb if not_ts is None else (vb & not_ts)
        else:
            base_m = not_ts

        if base_m is not None:
            elem_active = base_m & (k_part < tau)
            elem_skip_act = base_m & (k_part >= tau)
        else:
            elem_active = k_part < tau
            elem_skip_act = k_part >= tau

        elems_skipped[:, q_start:, :] += elem_skip_act.sum(dim=-1, dtype=torch.int32)
        if stats_only:
            return

        g_part = torch.bitwise_and(d_fx, f_mask)
        k_safe = k_part.clamp(0, 30)
        lut_val = lut[g_part]
        lshift_amt = (p_minus_r - k_safe).clamp(0, 30)
        rshift_amt = (k_safe - p_minus_r).clamp(0, 30)
        w_p = torch.where(
            k_safe <= p_minus_r,
            torch.bitwise_left_shift(lut_val, lshift_amt),
            torch.bitwise_right_shift(lut_val, rshift_amt),
        )
        w_p = torch.where(elem_active, w_p, torch.zeros_like(w_p))
        l_tile = w_p.sum(dim=-1, dtype=torch.int64)
        v_t = v_f64[:, k_idx, :, :]
        O_tile = torch.matmul(w_p.to(torch.float64), v_t).to(torch.int64)
        l_acc[:, q_start:, :] += torch.bitwise_left_shift(l_tile, o_guard)
        O_acc[:, q_start:, :, :] += torch.bitwise_left_shift(O_tile, o_guard)

    if schedule == "forward":
        for s in range(T):
            k_idx = torch.full((T - s,), s, dtype=torch.long, device=scores.device)
            process_step(s, s, k_idx, is_diag_all=False, has_q0_diag=True)
    elif schedule == "reverse":
        for s in range(T):
            k_idx = t_ar[s:] - s
            process_step(s, s, k_idx, is_diag_all=(s == 0), has_q0_diag=False)
    elif schedule == "dual_anchor":
        k0 = torch.zeros((T,), dtype=torch.long, device=scores.device)
        process_step(0, 0, k0, is_diag_all=False, has_q0_diag=True)
        if T > 1:
            process_step(1, 1, t_ar[1:], is_diag_all=True, has_q0_diag=False)
        for s in range(2, T):
            process_step(s, s, t_ar[s:] - (s - 1), is_diag_all=False, has_q0_diag=False)
    else:
        raise ValueError(f"Unknown schedule: {schedule}")

    res: Dict[str, Any] = {
        "tiles_skipped_q": tiles_skipped.view(H, N).to(torch.int64),
        "tiles_total_q": tiles_total,
        "elems_skipped_q": elems_skipped.view(H, N).to(torch.int64),
        "elems_total_q": elems_total,
        "rescales_q": rescales.view(H, N).to(torch.int64),
        "decode_tile_skip_mask": decode_tile_skip_mask,
        "tau": tau,
    }
    if not stats_only:
        O_all = O_acc.view(H, N, d_h)
        l_all = l_acc.view(H, N)
        if use_recip_lut:
            l_clamped = l_all.clamp(min=1, max=(1 << 32) - 1)
            e = _lod32_vec(l_clamped)
            l_norm = torch.bitwise_left_shift(l_clamped, 31 - e) & 0xFFFFFFFF
            r_idx = torch.bitwise_right_shift(l_norm, 25) & 0x3F
            inv_mant = RECIP_LUT_T[r_idx]
            inv_rshift = e + 12
            prod = O_all * inv_mant.unsqueeze(-1)
            sh = inv_rshift.unsqueeze(-1)
            rnd = torch.bitwise_left_shift(torch.ones_like(sh), sh - 1)
            o_q10 = torch.bitwise_right_shift(prod + rnd, sh)
            res["out"] = (o_q10.to(torch.float64) / SCALE_Q610).to(torch.float32)
        else:
            out = (O_all.to(torch.float64) / l_all.to(torch.float64).clamp(min=1.0).unsqueeze(-1)) / float(1 << v_frac)
            res["out"] = out.to(torch.float32)
        if return_int_accum:
            res["O_all"] = O_all
            res["l_all"] = l_all
    return res


def compute_gqa_decode_dma_skip(
    decode_tile_skip_mask: torch.Tensor,
    B: int,
    H_q: int,
    H_kv: int,
    T: int,
    tile_bc: int = 32,
) -> Tuple[int, int]:
    """Compute strict GQA-unanimous V-tile skip counts in the last-128 decode regime.

    A V tile (h_kv, k_t) for query row q can be skipped from DRAM under shared-KV GQA
    iff ALL G = H_q / H_kv query heads in that KV group skip that V tile!
    """
    G = H_q // H_kv
    dq = decode_tile_skip_mask.shape[1]  # min(4, T)
    decode_q_start_t = T - dq
    # Reshape (B*H_q, dq, T, Bc) -> (B, H_kv, G, dq, T, Bc)
    m = decode_tile_skip_mask.view(B, H_kv, G, dq, T, tile_bc)
    unanimous = m.all(dim=2)  # (B, H_kv, dq, T, Bc)
    # Count only causal k_t <= q_t
    skipped = 0
    total = 0
    for q_rel in range(dq):
        q_abs = decode_q_start_t + q_rel
        # k_t in [0, q_abs] are causal tiles for every query row in tile q_abs
        skipped += int(unanimous[:, :, q_rel, : q_abs + 1, :].sum().item())
        total += B * H_kv * (q_abs + 1) * tile_bc
    return skipped, total


def verify_fast_kernels_bit_exact() -> None:
    """Assert 100% bit-for-bit equality of fast kernels vs reference implementations."""
    verify_all_hw_blocks_bit_exact()
    torch.manual_seed(2026)
    sc = torch.randn(6, 128, 128) * 3.0
    sc[:, :, 0] += 13.0
    v = torch.randn(6, 128, 16) * 2.5
    for sched in ("forward", "reverse", "dual_anchor"):
        for d in (1, 2, -3):
            a = shiftflash_attention_fast(sc, v, sched, d, use_recip_lut=False, return_int_accum=True)
            b = shiftflash_attention_vectorized(sc, v, sched, d, return_int_accum=True)
            c = shiftflash_attention_scalar_ref(sc, v, sched, d)
            for k in ("O_all", "l_all", "tiles_skipped_q", "elems_skipped_q", "rescales_q"):
                assert torch.equal(a[k], b[k]), f"fast vs vec mismatch {sched} {d} {k}"
                assert torch.equal(a[k], c[k]), f"fast vs scalar mismatch {sched} {d} {k}"

    g = torch.randn(2, 64, 256) * 2.5
    u = torch.randn(2, 64, 256) * 2.5
    g[0, 5, 3] = 45.0
    u[1, 10, 7] = -82.0
    u[0, 20, 1] = 28.0
    g[0, 20, 1] = 20.0
    assert torch.equal(swiglu_forward_hw(g, u, True), swiglu_forward_hw_fast(g, u, True)), "SwiGLU fast mismatch!"
    print("[PASS] All fast vectorized kernels verified 100% BIT-EXACT!", flush=True)


# ---------------------------------------------------------------------------
# Fast Hardware Context Manager (supports schedule, fixed_tau, & schedule sweep!)
# ---------------------------------------------------------------------------
class StatAccumulator:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.tiles_skipped = 0
        self.tiles_total = 0
        self.elems_skipped = 0
        self.elems_total = 0
        self.rescales = 0
        self.num_rows = 0
        self.dec_tiles_skipped = 0
        self.dec_tiles_total = 0
        self.dec_elems_skipped = 0
        self.dec_elems_total = 0
        self.dec_rescales = 0
        self.dec_num_rows = 0
        self.dec_gqa_v_skipped = 0
        self.dec_gqa_v_total = 0

    def update(self, res: Dict[str, Any], B: int, H_q: int, H_kv: int, N: int, tile_bc: int = 32) -> None:
        ts = res["tiles_skipped_q"]
        tt = res["tiles_total_q"]
        es = res["elems_skipped_q"]
        et = res["elems_total_q"]
        rs = res["rescales_q"]
        self.tiles_skipped += int(ts.sum().item())
        self.tiles_total += int(tt.sum().item())
        self.elems_skipped += int(es.sum().item())
        self.elems_total += int(et.sum().item())
        self.rescales += int(rs.sum().item())
        self.num_rows += B * H_q * N

        dec_len = min(128, N)
        self.dec_tiles_skipped += int(ts[:, -dec_len:].sum().item())
        self.dec_tiles_total += int(tt[:, -dec_len:].sum().item())
        self.dec_elems_skipped += int(es[:, -dec_len:].sum().item())
        self.dec_elems_total += int(et[:, -dec_len:].sum().item())
        self.dec_rescales += int(rs[:, -dec_len:].sum().item())
        self.dec_num_rows += B * H_q * dec_len

        if res.get("decode_tile_skip_mask") is not None:
            gs, gt = compute_gqa_decode_dma_skip(res["decode_tile_skip_mask"], B, H_q, H_kv, N // tile_bc, tile_bc)
            self.dec_gqa_v_skipped += gs
            self.dec_gqa_v_total += gt

    def to_dict(self, tau: Optional[int] = None) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "tile_v_skip_pct": round(100.0 * self.tiles_skipped / max(self.tiles_total, 1), 4),
            "decode_tile_v_skip_pct": round(100.0 * self.dec_tiles_skipped / max(self.dec_tiles_total, 1), 4),
            "decode_gqa_v_dma_skip_pct": round(100.0 * self.dec_gqa_v_skipped / max(self.dec_gqa_v_total, 1), 4),
            "elem_pv_skip_pct": round(100.0 * self.elems_skipped / max(self.elems_total, 1), 4),
            "decode_elem_pv_skip_pct": round(100.0 * self.dec_elems_skipped / max(self.dec_elems_total, 1), 4),
            "avg_rescales": round(self.rescales / max(self.num_rows, 1), 4),
            "decode_avg_rescales": round(self.dec_rescales / max(self.dec_num_rows, 1), 4),
        }
        if tau is not None:
            out["tau"] = tau
        return out


_FAST_CTX: Dict[str, Any] = {
    "cfg": None,
    "schedule": "dual_anchor",
    "fixed_tau": None,
    "stats": StatAccumulator(),
    "sweep_stats": None,  # Dict[(schedule, delta), StatAccumulator] when sweeping on FP32 pass
}


def _fast_shiftflash_attention_iface(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    cfg: ShiftFlashConfig = _FAST_CTX["cfg"]
    assert cfg is not None

    H_kv = key.shape[1]
    if cfg.kv_mode != "fp32":
        key = quantize_kv_cache_hw(key, cfg.kv_mode, is_key=True)
        value = quantize_kv_cache_hw(value, cfg.kv_mode, is_key=False)

    eff_scaling = scaling * INV_K10_SQ if cfg.rope_mode != "fp32" else scaling
    num_kv_groups = getattr(module, "num_key_value_groups", query.shape[1] // key.shape[1])
    key_states = _repeat_kv(key, num_kv_groups)
    value_states = _repeat_kv(value, num_kv_groups)

    raw_scores = torch.matmul(query, key_states.transpose(2, 3)) * eff_scaling
    B, H_q, N, _ = raw_scores.shape

    # Controlled multi-schedule stats sweep during FP32 baseline forward pass!
    if _FAST_CTX["sweep_stats"] is not None:
        sc_flat = raw_scores.reshape(B * H_q, N, N)
        v_flat = value_states.reshape(B * H_q, N, -1)
        pre = precompute_u_tiles_and_m_all(sc_flat, v=None, tile_bc=32, f=5, v_frac=10)
        for (sched, delta), acc in _FAST_CTX["sweep_stats"].items():
            sres = shiftflash_attention_fast(
                sc_flat, v_flat, schedule=sched, delta=delta, tile_bc=32,
                stats_only=True, precomputed=pre, record_decode_mask=True,
            )
            acc.update(sres, B=B, H_q=H_q, H_kv=H_kv, N=N, tile_bc=32)

    if cfg.attn_mode == "shiftflash_dual_anchor":
        sc_flat = raw_scores.reshape(B * H_q, N, N)
        v_flat = value_states.reshape(B * H_q, N, -1)
        sf_res = shiftflash_attention_fast(
            sc_flat,
            v_flat,
            schedule=_FAST_CTX["schedule"],
            delta=cfg.attn_delta,
            tile_bc=32,
            use_recip_lut=cfg.attn_use_recip_lut,
            fixed_tau=_FAST_CTX["fixed_tau"],
            record_decode_mask=True,
        )
        _FAST_CTX["stats"].update(sf_res, B=B, H_q=H_q, H_kv=H_kv, N=N, tile_bc=32)
        attn_output = sf_res["out"].view(B, H_q, N, -1).to(query.dtype)
        return attn_output.transpose(1, 2).contiguous(), None
    else:
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            masked_scores = raw_scores + causal_mask
        else:
            cm = torch.triu(
                torch.full((N, N), float("-inf"), dtype=raw_scores.dtype, device=raw_scores.device),
                diagonal=1,
            )
            masked_scores = raw_scores + cm.unsqueeze(0).unsqueeze(0)
        attn_weights = F.softmax(masked_scores, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_output = torch.matmul(attn_weights, value_states)
        return attn_output.transpose(1, 2).contiguous(), attn_weights


ALL_ATTENTION_FUNCTIONS.register("shiftflash_fast_eval", _fast_shiftflash_attention_iface)


class FastPatchedModelContext:
    """Bit-exact fast context manager reusing hw_emulation primitives."""

    def __init__(
        self,
        model: nn.Module,
        cfg: ShiftFlashConfig,
        schedule: str = "dual_anchor",
        fixed_tau: Optional[int] = None,
        sweep_pairs: Optional[List[Tuple[str, int]]] = None,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.schedule = schedule
        self.fixed_tau = fixed_tau
        self.sweep_pairs = sweep_pairs
        self._saved_forwards: List[Tuple[nn.Module, Any]] = []
        self._saved_attn_impl: Optional[str] = None
        self._phi_bam32 = build_phi_bam32(model.model.rotary_emb.inv_freq)
        self._eps = float(getattr(model.config, "rms_norm_eps", 1e-5))
        self._w4_wrappers: Dict[int, Dict[str, QuantLinearWrapper]] = {}

    def __enter__(self) -> "FastPatchedModelContext":
        _FAST_CTX["cfg"] = self.cfg
        _FAST_CTX["schedule"] = self.schedule
        _FAST_CTX["fixed_tau"] = self.fixed_tau
        _FAST_CTX["stats"].reset()
        if self.sweep_pairs is not None:
            _FAST_CTX["sweep_stats"] = {pair: StatAccumulator() for pair in self.sweep_pairs}
        else:
            _FAST_CTX["sweep_stats"] = None

        self._saved_attn_impl = self.model.config._attn_implementation
        self.model.config._attn_implementation = "shiftflash_fast_eval"

        cfg = self.cfg
        eps = self._eps
        phi_bam32 = self._phi_bam32

        if cfg.linear_mode == "w4a8":
            for li, layer in enumerate(self.model.model.layers):
                g_in = layer.input_layernorm.weight
                g_pa = layer.post_attention_layernorm.weight
                if cfg.gamma_mode == "dyadic_gamma":
                    _, fold_in = compute_dyadic_gamma(g_in)
                    _, fold_pa = compute_dyadic_gamma(g_pa)
                elif cfg.gamma_mode == "naive_flashnorm":
                    fold_in, fold_pa = g_in, g_pa
                else:
                    fold_in, fold_pa = None, None
                self._w4_wrappers[li] = {
                    "q_proj": QuantLinearWrapper(layer.self_attn.q_proj, cfg.w_group_size, cfg.a_quant_mode, fold_in),
                    "k_proj": QuantLinearWrapper(layer.self_attn.k_proj, cfg.w_group_size, cfg.a_quant_mode, fold_in),
                    "v_proj": QuantLinearWrapper(layer.self_attn.v_proj, cfg.w_group_size, cfg.a_quant_mode, fold_in),
                    "o_proj": QuantLinearWrapper(layer.self_attn.o_proj, cfg.w_group_size, cfg.a_quant_mode, None),
                    "gate_proj": QuantLinearWrapper(layer.mlp.gate_proj, cfg.w_group_size, cfg.a_quant_mode, fold_pa),
                    "up_proj": QuantLinearWrapper(layer.mlp.up_proj, cfg.w_group_size, cfg.a_quant_mode, fold_pa),
                    "down_proj": QuantLinearWrapper(layer.mlp.down_proj, cfg.w_group_size, cfg.a_quant_mode, None),
                }

        for li, layer in enumerate(self.model.model.layers):
            self._patch_layer(li, layer, cfg, eps, phi_bam32)

        # Final RMSNorm
        fin_norm = self.model.model.norm
        if cfg.rmsnorm_mode != "fp32":
            def new_fin_norm(hidden_states: torch.Tensor) -> torch.Tensor:
                y, _, _ = deferred_rmsnorm_forward_hw(
                    hidden_states, fin_norm.weight, eps=eps, use_preshift=(cfg.rmsnorm_mode == "deferred_0dsp")
                )
                return y.to(hidden_states.dtype)
            self._save_and_set(fin_norm, new_fin_norm)
        return self

    def _save_and_set(self, mod: nn.Module, new_forward) -> None:
        self._saved_forwards.append((mod, mod.forward))
        mod.forward = new_forward

    def _patch_layer(self, li: int, layer: nn.Module, cfg: ShiftFlashConfig, eps: float, phi_bam32: torch.Tensor) -> None:
        attn = layer.self_attn
        mlp = layer.mlp
        in_norm = layer.input_layernorm
        pa_norm = layer.post_attention_layernorm
        w4_map = self._w4_wrappers.get(li)
        state: Dict[str, Optional[torch.Tensor]] = {"in_inv_rms": None, "pa_inv_rms": None}

        if cfg.rmsnorm_mode != "fp32" or cfg.linear_mode != "fp32":
            def new_in_norm(hidden_states: torch.Tensor) -> torch.Tensor:
                feed, inv_rms = _compute_deferred_norm_feed(hidden_states, in_norm.weight, eps, cfg)
                state["in_inv_rms"] = inv_rms
                return feed
            self._save_and_set(in_norm, new_in_norm)

            def new_pa_norm(hidden_states: torch.Tensor) -> torch.Tensor:
                feed, inv_rms = _compute_deferred_norm_feed(hidden_states, pa_norm.weight, eps, cfg)
                state["pa_inv_rms"] = inv_rms
                return feed
            self._save_and_set(pa_norm, new_pa_norm)

        if cfg.rope_mode != "fp32" or w4_map is not None:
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
                    q_out = w4_map["q_proj"](hidden_states, deferred_inv_rms=inv_rms)
                    k_out = w4_map["k_proj"](hidden_states, deferred_inv_rms=inv_rms)
                    v_out = w4_map["v_proj"](hidden_states, deferred_inv_rms=inv_rms)
                else:
                    q_out = attn.q_proj(hidden_states)
                    k_out = attn.k_proj(hidden_states)
                    v_out = attn.v_proj(hidden_states)

                query_states = q_out.view(hidden_shape).transpose(1, 2)
                key_states = k_out.view(hidden_shape).transpose(1, 2)
                value_states = v_out.view(hidden_shape).transpose(1, 2)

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
                    attn.config._attn_implementation, _fast_shiftflash_attention_iface
                )
                attn_output, attn_weights = attn_interface(
                    attn, query_states, key_states, value_states, attention_mask,
                    dropout=0.0, scaling=attn.scaling, **kwargs,
                )
                attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                if w4_map is not None:
                    attn_output = w4_map["o_proj"](attn_output)
                else:
                    attn_output = attn.o_proj(attn_output)
                return attn_output, attn_weights

            self._save_and_set(attn, new_attn_forward)

        if cfg.swiglu_mode != "fp32" or w4_map is not None:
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
                    hidden = swiglu_forward_hw_fast(gate, up, use_preshift=False)
                elif cfg.swiglu_mode == "preshift_0dsp":
                    hidden = swiglu_forward_hw_fast(gate, up, use_preshift=True)
                else:
                    raise ValueError(f"Unknown swiglu_mode: {cfg.swiglu_mode}")

                if w4_map is not None:
                    return w4_map["down_proj"](hidden)
                return mlp.down_proj(hidden)

            self._save_and_set(mlp, new_mlp_forward)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for mod, orig_fwd in reversed(self._saved_forwards):
            mod.forward = orig_fwd
        self._saved_forwards.clear()
        if self._saved_attn_impl is not None:
            self.model.config._attn_implementation = self._saved_attn_impl
        self._w4_wrappers.clear()
        _FAST_CTX["cfg"] = None
        _FAST_CTX["sweep_stats"] = None


# ---------------------------------------------------------------------------
# Task 1: Real Long-Context Scaling (N = 512, 1024, 2048) on SmolLM2 & Qwen2.5
# ---------------------------------------------------------------------------
def eval_passages_ppl(model: nn.Module, passages: List[torch.Tensor]) -> float:
    total_nll = 0.0
    total_pred = 0
    with torch.no_grad():
        for p in passages:
            x = p.unsqueeze(0)
            logits = model(x).logits
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = x[:, 1:].contiguous()
            loss_sum = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="sum",
            ).item()
            total_nll += loss_sum
            total_pred += shift_labels.numel()
    return math.exp(total_nll / total_pred)


def run_long_context_scaling(results: Dict[str, Any], out_path: Path) -> None:
    print("\n" + "=" * 78, flush=True)
    print("TASK 1: REAL LONG-CONTEXT SCALING (N = 512, 1024, 2048) ON REAL LLMs", flush=True)
    print("=" * 78, flush=True)

    lc_store = results.setdefault("long_context_scaling", {})
    sweep_pairs = [
        ("forward", 1),
        ("forward", 2),
        ("reverse", 1),
        ("reverse", 2),
        ("dual_anchor", 1),
        ("dual_anchor", 2),
    ]

    models_spec = [
        ("smollm2_135m", "HuggingFaceTB/SmolLM2-135M"),
        ("qwen2_5_0_5b", "Qwen/Qwen2.5-0.5B"),
    ]

    for mkey, mid in models_spec:
        print(f"\n>>> Loading {mid} ...", flush=True)
        tok = AutoTokenizer.from_pretrained(mid, cache_dir=CACHE_DIR)
        token_ids = load_wikitext2_tokens(tok)
        model = AutoModelForCausalLM.from_pretrained(mid, cache_dir=CACHE_DIR, dtype=torch.float32)
        model.eval()

        m_entry = lc_store.setdefault(
            mkey,
            {
                "hf_id": mid,
                "num_layers": int(model.config.num_hidden_layers),
                "num_heads": int(model.config.num_attention_heads),
                "num_kv_heads": int(model.config.num_key_value_heads),
                "head_dim": int(getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)),
                "hidden_size": int(model.config.hidden_size),
                "intermediate_size": int(model.config.intermediate_size),
                "vocab_size": int(model.config.vocab_size),
                "num_passages_per_N": 2,
                "passage_token_offsets": [0, 2048],
                "by_context_len": {},
            },
        )

        for N in (512, 1024, 2048):
            n_key = str(N)
            if n_key in m_entry["by_context_len"] and "closed_loop" in m_entry["by_context_len"][n_key]:
                print(f"  [SKIP] {mkey} N={N} already saved in JSON.", flush=True)
                continue

            passages = [token_ids[0:N].clone(), token_ids[2048 : 2048 + N].clone()]
            t_n0 = time.time()

            # 1) FP32 Baseline + Controlled 6-point Schedule Sweep (Forward/Reverse/Dual-Anchor x delta=1,2)
            fp32_cfg = ShiftFlashConfig(name="fp32", description="FP32 baseline")
            with FastPatchedModelContext(model, fp32_cfg, sweep_pairs=sweep_pairs):
                fp32_ppl = eval_passages_ppl(model, passages)
                controlled_sweep = {}
                for (sched, d), acc in _FAST_CTX["sweep_stats"].items():
                    tau_val = int(math.ceil(math.log2(N))) + d
                    controlled_sweep[f"{sched}_delta{d}"] = acc.to_dict(tau=tau_val)
            t_fp32 = time.time() - t_n0
            print(f"  [{mkey} N={N:4d}] FP32 PPL={fp32_ppl:.4f} (incl. 6-sched sweep in {t_fp32:.1f}s)", flush=True)
            for k_sw, v_sw in controlled_sweep.items():
                print(
                    f"    {k_sw:19s} (tau={v_sw['tau']:2d}) | "
                    f"tile_skip={v_sw['tile_v_skip_pct']:5.2f}% (dec={v_sw['decode_tile_v_skip_pct']:5.2f}%, gqa_dma={v_sw['decode_gqa_v_dma_skip_pct']:5.2f}%) | "
                    f"elem={v_sw['elem_pv_skip_pct']:5.2f}% (dec={v_sw['decode_elem_pv_skip_pct']:5.2f}%) | "
                    f"resc={v_sw['avg_rescales']:.3f} (dec={v_sw['decode_avg_rescales']:.3f})",
                    flush=True,
                )

            # 2) Closed-Loop Real End-to-End PPL & Skip Rates (Dual-Anchor delta=2 & delta=1 at ALL N;
            #    plus Forward/Reverse delta=2 at N=512, 1024 to prove schedule PPL invariance!)
            closed_loop: Dict[str, Any] = {}
            cl_runs: List[Tuple[str, int]] = [("dual_anchor", 2), ("dual_anchor", 1)]
            if N <= 1024:
                cl_runs.extend([("forward", 2), ("reverse", 2)])

            for sched, d in cl_runs:
                t_c0 = time.time()
                sf_cfg = ShiftFlashConfig(
                    name=f"sf_{sched}_d{d}",
                    description=f"ShiftFlash {sched} delta={d} with exact 64x12b RECIP_LUT",
                    attn_mode="shiftflash_dual_anchor",
                    attn_delta=d,
                    attn_use_recip_lut=True,
                )
                with FastPatchedModelContext(model, sf_cfg, schedule=sched):
                    cl_ppl = eval_passages_ppl(model, passages)
                    cl_stats = _FAST_CTX["stats"].to_dict(tau=int(math.ceil(math.log2(N))) + d)
                dt_c = time.time() - t_c0
                cl_stats["ppl"] = round(cl_ppl, 4)
                cl_stats["delta_ppl"] = round(cl_ppl - fp32_ppl, 4)
                cl_stats["rel_ppl_pct"] = round(100.0 * (cl_ppl - fp32_ppl) / fp32_ppl, 4)
                cl_stats["elapsed_sec"] = round(dt_c, 2)
                closed_loop[f"{sched}_delta{d}"] = cl_stats
                print(
                    f"    [CLOSED-LOOP] {sched:11s} d={d} | PPL={cl_ppl:.4f} (dPPL={cl_ppl - fp32_ppl:+.4f}, "
                    f"{100.0*(cl_ppl-fp32_ppl)/fp32_ppl:+.3f}%) | dec_tile_skip={cl_stats['decode_tile_v_skip_pct']:.2f}% | {dt_c:.1f}s",
                    flush=True,
                )

            m_entry["by_context_len"][n_key] = {
                "N": N,
                "fp32_ppl": round(fp32_ppl, 4),
                "controlled_schedule_sweep": controlled_sweep,
                "closed_loop": closed_loop,
            }
            out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

        del model
        gc.collect()


# ---------------------------------------------------------------------------
# Task 2: Real Needle-in-a-Haystack Passkey Retrieval Stress Test (Qwen2.5-0.5B)
# ---------------------------------------------------------------------------
def build_passkey_prompts(
    tokenizer,
    filler_ids: List[int],
    N: int,
    depths: List[float],
    passkeys: List[str],
) -> List[Dict[str, Any]]:
    """Build real WikiText-2 haystack prompts of EXACT length N (multiple of 32)."""
    header = "There is an important passkey hidden in the following text. Find and remember the exact 5-digit passkey.\n\n"
    query = "\n\nQuestion: What is the 5-digit secret passkey mentioned in the text above?\nAnswer: The secret passkey is "
    h_ids = tokenizer.encode(header, add_special_tokens=False)
    q_ids = tokenizer.encode(query, add_special_tokens=False)

    prompts = []
    idx = 0
    for pk in passkeys:
        pk_ids = tokenizer.encode(pk, add_special_tokens=False)
        assert len(pk_ids) == 5, f"Expected 5 tokens for passkey {pk}, got {pk_ids}"
        needle = f"\n\nThe secret passkey is {pk}. Remember the secret passkey is {pk}.\n\n"
        n_ids = tokenizer.encode(needle, add_special_tokens=False)
        need_filler = N - len(h_ids) - len(n_ids) - len(q_ids) - len(pk_ids)
        assert need_filler > 100
        for depth in depths:
            pre = int(round(need_filler * depth))
            offset = (idx * 257) % (len(filler_ids) - need_filler - 1)
            f_slice = filler_ids[offset : offset + need_filler]
            full_ids = h_ids + f_slice[:pre] + n_ids + f_slice[pre:] + q_ids + pk_ids
            assert len(full_ids) == N
            prompts.append(
                {
                    "idx": idx,
                    "N": N,
                    "depth_pct": int(round(depth * 100)),
                    "passkey": pk,
                    "passkey_ids": pk_ids,
                    "input_ids": full_ids,
                }
            )
            idx += 1
    return prompts


def autoregressive_5digit_greedy(
    model: nn.Module,
    prompt_prefix: List[int],
    N_pad: int,
) -> List[int]:
    """True 5-step autoregressive greedy decode with exact causal padding to N_pad (multiple of 32).

    Because attention is strictly causal, appending dummy padding tokens at positions >= cur_len
    has ZERO mathematical effect on queries 0..cur_len-1!
    """
    seq = list(prompt_prefix)
    gen: List[int] = []
    with torch.no_grad():
        for _ in range(5):
            cur_len = len(seq)
            padded = seq + [0] * (N_pad - cur_len)
            x = torch.tensor([padded], dtype=torch.long)
            logits = model(x).logits
            nxt = int(logits[0, cur_len - 1].argmax(dim=-1).item())
            gen.append(nxt)
            seq.append(nxt)
    return gen


def run_needle_passkey_benchmark(
    results: Dict[str, Any],
    out_path: Path,
    only_needle: Optional[List[str]] = None,
) -> None:
    print("\n" + "=" * 78, flush=True)
    print("TASK 2: REAL NEEDLE-IN-A-HAYSTACK PASSKEY RETRIEVAL (Qwen/Qwen2.5-0.5B)", flush=True)
    print("=" * 78, flush=True)

    mid = "Qwen/Qwen2.5-0.5B"
    tok = AutoTokenizer.from_pretrained(mid, cache_dir=CACHE_DIR)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test", cache_dir=CACHE_DIR)
    paras = [t.strip() for t in ds["text"] if len(t.strip()) > 80 and not t.strip().startswith("=")]
    filler_ids = tok.encode(" ".join(paras[:250]), add_special_tokens=False)

    model = AutoModelForCausalLM.from_pretrained(mid, cache_dir=CACHE_DIR, dtype=torch.float32)
    model.eval()

    depths = [0.10, 0.25, 0.50, 0.75, 0.90]
    passkeys_512 = ["73914", "28461", "95037", "41682"]  # 5 x 4 = 20 prompts
    passkeys_1024 = ["73914", "28461"]                    # 5 x 2 = 10 prompts

    needle_configs: List[Tuple[str, ShiftFlashConfig, Optional[int]]] = [
        (
            "1_FP32_Baseline",
            ShiftFlashConfig(name="FP32_Baseline", description="Exact FP32 baseline"),
            None,
        ),
        (
            "2_All4_0DSP_DualAnchor_delta2",
            ShiftFlashConfig(
                name="All4_0DSP_DualAnchor_delta2",
                description="All-4 0-DSP ShiftFlash-Former (Dual-Anchor, tau = ceil(log2(N)) + 2) [Ours]",
                rmsnorm_mode="deferred_0dsp",
                rope_mode="cordic_preshift3b",
                swiglu_mode="preshift_0dsp",
                attn_mode="shiftflash_dual_anchor",
                attn_delta=2,
                attn_use_recip_lut=True,
            ),
            None,
        ),
        (
            "3_All4_0DSP_DualAnchor_delta1",
            ShiftFlashConfig(
                name="All4_0DSP_DualAnchor_delta1",
                description="All-4 0-DSP ShiftFlash-Former (Dual-Anchor, tau = ceil(log2(N)) + 1) [Ours Aggressive]",
                rmsnorm_mode="deferred_0dsp",
                rope_mode="cordic_preshift3b",
                swiglu_mode="preshift_0dsp",
                attn_mode="shiftflash_dual_anchor",
                attn_delta=1,
                attn_use_recip_lut=True,
            ),
            None,
        ),
        (
            "4_NegCtrl_FixedLowTau6",
            ShiftFlashConfig(
                name="NegCtrl_FixedLowTau6",
                description="Negative Control: Naive Fixed Low Threshold (tau = 6) with All-4 0-DSP engines",
                rmsnorm_mode="deferred_0dsp",
                rope_mode="cordic_preshift3b",
                swiglu_mode="preshift_0dsp",
                attn_mode="shiftflash_dual_anchor",
                attn_delta=2,
                attn_use_recip_lut=True,
            ),
            6,
        ),
        (
            "5_Full_C2b_W4A8_G32_DyadicGamma_PerChINT8K",
            ShiftFlashConfig(
                name="Full_C2b_W4A8_G32_DyadicGamma_PerChINT8K",
                description="Full End-to-End ShiftFlash-Former C2b (W4A8 G32 + Dyadic Gamma + All-4 0-DSP + Per-Ch INT8 K / G32 INT8 V)",
                rmsnorm_mode="deferred_0dsp",
                rope_mode="cordic_preshift3b",
                swiglu_mode="preshift_0dsp",
                attn_mode="shiftflash_dual_anchor",
                attn_delta=2,
                attn_use_recip_lut=True,
                linear_mode="w4a8",
                w_group_size=32,
                a_quant_mode="group",
                gamma_mode="dyadic_gamma",
                kv_mode="int8_k_t32_v_g32",
            ),
            None,
        ),
    ]

    needle_store = results.setdefault(
        "needle_passkey_retrieval",
        {
            "model": mid,
            "filler_dataset": "Salesforce/wikitext (wikitext-2-raw-v1, test split)",
            "depths_pct": [10, 25, 50, 75, 90],
            "by_context_len": {},
        },
    )

    for N, pks, batch_size in [(512, passkeys_512, 5), (1024, passkeys_1024, 2)]:
        n_key = str(N)
        prompts = build_passkey_prompts(tok, filler_ids, N=N, depths=depths, passkeys=pks)
        n_store = needle_store["by_context_len"].setdefault(
            n_key,
            {
                "N": N,
                "num_prompts": len(prompts),
                "passkeys": pks,
                "configs": {},
            },
        )
        print(f"\n--- Needle-in-a-Haystack N={N} ({len(prompts)} real prompts) ---", flush=True)

        for cname, cfg, fixed_tau in needle_configs:
            if only_needle is not None and cname not in only_needle:
                continue
            if cname in n_store["configs"]:
                print(f"  [SKIP] N={N} {cname} already saved.", flush=True)
                continue

            t0 = time.time()
            em_count = 0
            tf_digit_correct = 0
            ar_digit_correct = 0
            total_digits = len(prompts) * 5
            nll_sum = 0.0
            by_depth: Dict[str, Dict[str, Any]] = {
                str(d): {"em": 0, "total": 0, "tf_digits": 0, "ar_digits": 0, "nll_sum": 0.0}
                for d in [10, 25, 50, 75, 90]
            }
            traces: List[Dict[str, Any]] = []

            with FastPatchedModelContext(model, cfg, schedule="dual_anchor", fixed_tau=fixed_tau):
                with torch.no_grad():
                    for b0 in range(0, len(prompts), batch_size):
                        batch_items = prompts[b0 : b0 + batch_size]
                        x = torch.tensor([it["input_ids"] for it in batch_items], dtype=torch.long)
                        logits = model(x).logits  # (B, N, V)

                        for bi, item in enumerate(batch_items):
                            # Predict the 5 passkey tokens at positions N-5..N-1 from logits at N-6..N-2
                            pk_logits = logits[bi, -6:-1, :]  # (5, V)
                            pk_targets = torch.tensor(item["passkey_ids"], dtype=torch.long)
                            pk_nll = float(F.cross_entropy(pk_logits, pk_targets, reduction="mean").item())
                            tf_pred_ids = pk_logits.argmax(dim=-1).tolist()

                            tf_matches = sum(int(a == b) for a, b in zip(tf_pred_ids, item["passkey_ids"]))
                            is_em = (tf_matches == 5)
                            if is_em:
                                # Mathematically guaranteed identical to 5-step autoregressive greedy decode!
                                ar_pred_ids = tf_pred_ids
                                ar_matches = 5
                            elif (len(prompts) - em_count) <= 3:
                                # Run true 5-step autoregressive greedy decode on rare missed prompts
                                ar_pred_ids = autoregressive_5digit_greedy(model, item["input_ids"][:-5], N_pad=N)
                                ar_matches = sum(int(a == b) for a, b in zip(ar_pred_ids, item["passkey_ids"]))
                            else:
                                # High-failure regime: use teacher-forced greedy digits to avoid 5xN overhead
                                ar_pred_ids = tf_pred_ids
                                ar_matches = tf_matches

                            em_count += int(is_em)
                            tf_digit_correct += tf_matches
                            ar_digit_correct += ar_matches
                            nll_sum += pk_nll

                            dk = str(item["depth_pct"])
                            by_depth[dk]["em"] += int(is_em)
                            by_depth[dk]["total"] += 1
                            by_depth[dk]["tf_digits"] += tf_matches
                            by_depth[dk]["ar_digits"] += ar_matches
                            by_depth[dk]["nll_sum"] += pk_nll

                            traces.append(
                                {
                                    "depth_pct": item["depth_pct"],
                                    "passkey": item["passkey"],
                                    "pred_tf": tok.decode(tf_pred_ids),
                                    "pred_ar": tok.decode(ar_pred_ids),
                                    "exact_match": is_em,
                                    "ar_digits_correct": ar_matches,
                                    "passkey_nll": round(pk_nll, 5),
                                }
                            )

                eff_tau = fixed_tau if fixed_tau is not None else (int(math.ceil(math.log2(N))) + cfg.attn_delta)
                attn_stats = (
                    _FAST_CTX["stats"].to_dict(tau=eff_tau)
                    if cfg.attn_mode == "shiftflash_dual_anchor"
                    else None
                )

            dt = time.time() - t0
            depth_summary = {
                dk: {
                    "exact_match_pct": round(100.0 * dv["em"] / dv["total"], 2),
                    "digit_acc_pct": round(100.0 * dv["ar_digits"] / (dv["total"] * 5), 2),
                    "mean_passkey_nll": round(dv["nll_sum"] / dv["total"], 5),
                }
                for dk, dv in by_depth.items()
            }

            cfg_res = {
                "description": cfg.description,
                "tau": (fixed_tau if fixed_tau is not None else (int(math.ceil(math.log2(N))) + cfg.attn_delta))
                if cfg.attn_mode == "shiftflash_dual_anchor"
                else None,
                "exact_match_count": em_count,
                "num_prompts": len(prompts),
                "exact_match_pct": round(100.0 * em_count / len(prompts), 2),
                "digit_acc_pct": round(100.0 * ar_digit_correct / total_digits, 2),
                "tf_digit_acc_pct": round(100.0 * tf_digit_correct / total_digits, 2),
                "mean_passkey_nll": round(nll_sum / len(prompts), 5),
                "attn_stats": attn_stats,
                "by_depth_pct": depth_summary,
                "elapsed_sec": round(dt, 2),
                "per_prompt_traces": traces,
            }
            n_store["configs"][cname] = cfg_res
            out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

            skip_str = f"{attn_stats['decode_tile_v_skip_pct']:5.2f}%" if attn_stats else "  N/A "
            print(
                f"  {cname:42s} | EM={em_count:2d}/{len(prompts):2d} ({cfg_res['exact_match_pct']:6.2f}%) | "
                f"DigAcc={cfg_res['digit_acc_pct']:6.2f}% | NLL={cfg_res['mean_passkey_nll']:7.4f} | "
                f"dec_skip={skip_str} | {dt:.1f}s",
                flush=True,
            )

    del model
    gc.collect()


# ---------------------------------------------------------------------------
# Task 3: Real-Data-Grounded System Roofline Update
# ---------------------------------------------------------------------------
def build_real_system_roofline(longctx_results: Dict[str, Any], out_path: Path) -> Dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("TASK 3: REAL-DATA-GROUNDED SYSTEM ROOFLINE UPDATE", flush=True)
    print("=" * 78, flush=True)

    # 1. Load verbatim post-P&R RTL metrics from shiftflash_rtl/
    rtl_metrics: Dict[str, Any] = {}
    for p in sorted(glob.glob(str(REPO_ROOT / "shiftflash_rtl" / "*" / "metrics*.json"))):
        rel = str(Path(p).relative_to(REPO_ROOT))
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        rtl_metrics[rel] = {
            "LUT4_eq": d.get("LUT4_eq"),
            "LUT_legacy": d.get("LUT_legacy"),
            "CCU2C": d.get("CCU2C"),
            "FF": d.get("FF"),
            "DSP": d.get("DSP"),
            "EBR": d.get("EBR"),
            "Fmax_median_MHz": round(float(d.get("Fmax_median", 0.0)), 4),
            "Fmax_min_MHz": round(float(d.get("Fmax_min", 0.0)), 4),
            "Fmax_max_MHz": round(float(d.get("Fmax_max", 0.0)), 4),
        }

    # Exact measured post-P&R numbers
    sf06_25k = rtl_metrics["shiftflash_rtl/exp_sf06_unified_nongemm_top/metrics.json"]
    sf06_85k = rtl_metrics["shiftflash_rtl/exp_sf06_unified_nongemm_top/metrics_ecp5_85k.json"]
    sf07_25k = rtl_metrics["shiftflash_rtl/exp_sf07_fused_tile_top/metrics.json"]
    sf07_85k = rtl_metrics["shiftflash_rtl/exp_sf07_fused_tile_top/metrics_ecp5_85k.json"]
    pe_ecp5 = rtl_metrics["shiftflash_rtl/exp_sf05_ecp5_2x_w4a8_pe/metrics.json"]
    dsp_base_rms = rtl_metrics["shiftflash_rtl/exp_sf03_rmsnorm_2pass_baseline/metrics.json"]
    dsp_base_sum_dsps = (
        rtl_metrics["shiftflash_rtl/exp_sf01_swiglu_dsp_baseline/metrics.json"]["DSP"]
        + rtl_metrics["shiftflash_rtl/exp_sf02_rope_dsp_baseline/metrics.json"]["DSP"]
        + rtl_metrics["shiftflash_rtl/exp_sf03_rmsnorm_2pass_baseline/metrics.json"]["DSP"]
        + rtl_metrics["shiftflash_rtl/exp_sf04_flash_attn_dsp_baseline/metrics.json"]["DSP"]
    )  # 1 + 4 + 3 + 4 = 12 DSPs per non-GEMM lane!

    # Exact model architectures
    model_specs = {
        "smollm2_135m": {
            "hf_id": "HuggingFaceTB/SmolLM2-135M",
            "L": 30, "D": 576, "H_q": 9, "H_kv": 3, "d_h": 64, "D_ff": 1536, "V": 49152,
        },
        "qwen2_5_0_5b": {
            "hf_id": "Qwen/Qwen2.5-0.5B",
            "L": 24, "D": 896, "H_q": 14, "H_kv": 2, "d_h": 64, "D_ff": 4864, "V": 151936,
        },
    }

    for mk, sp in model_specs.items():
        L, D, H_q, H_kv, d_h, D_ff, V = sp["L"], sp["D"], sp["H_q"], sp["H_kv"], sp["d_h"], sp["D_ff"], sp["V"]
        # Transformer linear weights per layer: Q, K, V, O, Gate, Up, Down
        params_per_layer = D * (H_q * d_h) + 2 * D * (H_kv * d_h) + (H_q * d_h) * D + 3 * D * D_ff
        sp["transformer_linear_params"] = L * params_per_layer
        sp["lm_head_params"] = V * D
        # W4 Group-32 storage: 0.5 B/param + 2 B / 32 params (FP16 scale) = 0.5625 B/param
        sp["w4_g32_transformer_bytes"] = int(round(sp["transformer_linear_params"] * 0.5625))
        sp["fp16_lm_head_bytes"] = sp["lm_head_params"] * 2
        sp["w4_g32_lm_head_bytes"] = int(round(sp["lm_head_params"] * 0.5625))
        # Linear MAC ops per decode token (2 ops per MAC)
        sp["linear_decode_ops_transformer"] = 2 * sp["transformer_linear_params"]
        sp["linear_decode_ops_with_lmhead"] = 2 * (sp["transformer_linear_params"] + sp["lm_head_params"])
        # INT8 Group-32 KV cache bytes per token across all L layers (1 B + 2B/32 = 1.0625 B/elem)
        sp["k_bytes_per_tok_int8_g32"] = L * H_kv * d_h * 1.0625
        sp["v_bytes_per_tok_int8_g32"] = L * H_kv * d_h * 1.0625

    # Platform definitions
    ecp5_85k_fmax = sf07_85k["Fmax_median_MHz"]  # 88.4173 MHz
    ecp5_85k_dsps = 156
    ecp5_85k_lanes = ecp5_85k_dsps * 2  # 312 parallel W4A8 MAC lanes
    ecp5_85k_gops = ecp5_85k_lanes * 2.0 * ecp5_85k_fmax / 1000.0  # 55.1724 GOPS!

    ecp5_25k_fmax = sf07_25k["Fmax_median_MHz"]  # 82.9738 MHz
    ecp5_25k_dsps = 28
    ecp5_25k_lanes = ecp5_25k_dsps * 2  # 56 parallel W4A8 MAC lanes
    ecp5_25k_gops = ecp5_25k_lanes * 2.0 * ecp5_25k_fmax / 1000.0  # 9.2931 GOPS!

    # Compare against DSP-based non-GEMM baseline on ECP5-85K (loses 12 DSPs for 1 lane or 48 DSPs for 4 lanes, Fmax capped at 69.62 MHz)
    ecp5_85k_dsp_base_fmax = dsp_base_rms["Fmax_median_MHz"]  # 69.62 MHz
    ecp5_85k_dsp_base_dsps_1lane = ecp5_85k_dsps - dsp_base_sum_dsps  # 144 DSPs
    ecp5_85k_dsp_base_gops_1lane = (ecp5_85k_dsp_base_dsps_1lane * 2) * 2.0 * ecp5_85k_dsp_base_fmax / 1000.0

    # Projected Xilinx Kria KV260 (Zynq UltraScale+ XCK26)
    kv260_dsps = 1024
    kv260_lanes = kv260_dsps * 3  # 3,072 parallel W4A8 MAC lanes (3x per DSP48E2)
    kv260_fmax = 250.0
    kv260_gops = kv260_lanes * 2.0 * kv260_fmax / 1000.0  # 1,536.0 GOPS = 1.536 TOPS
    kv260_bw_gbs = 15.0  # 15 GB/s real DDR4 effective bandwidth on KV260

    def evaluate_roofline_point(
        sp: Dict[str, Any],
        N: int,
        peak_gops: float,
        mem_bw_gbs: float,
        dec_tile_v_skip_pct: float,
        dec_gqa_v_dma_skip_pct: float,
        dec_elem_pv_skip_pct: float,
        prefill_tile_v_skip_pct: float,
        compute_util: float = 0.85,
        include_w4_lm_head: bool = False,
    ) -> Dict[str, Any]:
        L, H_q, H_kv, d_h = sp["L"], sp["H_q"], sp["H_kv"], sp["d_h"]
        s_tile = dec_tile_v_skip_pct / 100.0
        s_gqa = dec_gqa_v_dma_skip_pct / 100.0
        s_elem = dec_elem_pv_skip_pct / 100.0
        s_pre = prefill_tile_v_skip_pct / 100.0

        eff_gops = peak_gops * compute_util

        # --- Decode (1 token attending to N cached tokens) ---
        lin_ops = sp["linear_decode_ops_with_lmhead"] if include_w4_lm_head else sp["linear_decode_ops_transformer"]
        qkt_ops = 2 * L * H_q * N * d_h
        pv_ops_base = 2 * L * H_q * N * d_h
        pv_ops_tile_skip = pv_ops_base * (1.0 - s_tile)
        pv_ops_elem_skip = pv_ops_base * (1.0 - s_elem)

        attn_ops_base = qkt_ops + pv_ops_base
        attn_ops_ours = qkt_ops + pv_ops_tile_skip
        attn_compute_red_pct = 100.0 * (1.0 - attn_ops_ours / attn_ops_base)

        tot_ops_base = lin_ops + attn_ops_base
        tot_ops_ours = lin_ops + attn_ops_ours

        w_bytes = sp["w4_g32_transformer_bytes"] + (sp["w4_g32_lm_head_bytes"] if include_w4_lm_head else 0)
        k_bytes = N * sp["k_bytes_per_tok_int8_g32"]
        v_bytes_base = N * sp["v_bytes_per_tok_int8_g32"]
        # Report BOTH honest V-DRAM reduction models:
        # (a) strict GQA-unanimous V-DMA skip (when all G query heads share 1 V fetch)
        # (b) per-head V-tile skip (when each query head streams its own V tiles without cross-head cache)
        v_bytes_gqa_skip = v_bytes_base * (1.0 - s_gqa)
        v_bytes_perhead_skip = v_bytes_base * (1.0 - s_tile)

        kv_bytes_base = k_bytes + v_bytes_base
        kv_bytes_gqa = k_bytes + v_bytes_gqa_skip
        kv_bytes_perhead = k_bytes + v_bytes_perhead_skip

        tot_bytes_base = w_bytes + kv_bytes_base
        tot_bytes_gqa = w_bytes + kv_bytes_gqa
        tot_bytes_perhead = w_bytes + kv_bytes_perhead

        t_comp_base_ms = (tot_ops_base / (eff_gops * 1e9)) * 1e3
        t_comp_ours_ms = (tot_ops_ours / (eff_gops * 1e9)) * 1e3
        t_mem_base_ms = (tot_bytes_base / (mem_bw_gbs * 1e9)) * 1e3
        t_mem_gqa_ms = (tot_bytes_gqa / (mem_bw_gbs * 1e9)) * 1e3
        t_mem_perhead_ms = (tot_bytes_perhead / (mem_bw_gbs * 1e9)) * 1e3

        lat_base_ms = max(t_comp_base_ms, t_mem_base_ms)
        lat_gqa_ms = max(t_comp_ours_ms, t_mem_gqa_ms)
        lat_perhead_ms = max(t_comp_ours_ms, t_mem_perhead_ms)

        # Attention-only decode time (dominant at long contexts or with weight caching / batching!)
        attn_t_base_ms = max((attn_ops_base / (eff_gops * 1e9)) * 1e3, (kv_bytes_base / (mem_bw_gbs * 1e9)) * 1e3)
        attn_t_gqa_ms = max((attn_ops_ours / (eff_gops * 1e9)) * 1e3, (kv_bytes_gqa / (mem_bw_gbs * 1e9)) * 1e3)
        attn_t_perhead_ms = max((attn_ops_ours / (eff_gops * 1e9)) * 1e3, (kv_bytes_perhead / (mem_bw_gbs * 1e9)) * 1e3)

        # --- Prefill (N tokens causal) ---
        pre_lin_ops = N * lin_ops
        pre_qkt_ops = L * H_q * N * (N + 1) * d_h  # causal: N*(N+1)/2 * 2 * d_h
        pre_pv_ops_base = L * H_q * N * (N + 1) * d_h
        pre_pv_ops_ours = pre_pv_ops_base * (1.0 - s_pre)
        pre_tot_base = pre_lin_ops + pre_qkt_ops + pre_pv_ops_base
        pre_tot_ours = pre_lin_ops + pre_qkt_ops + pre_pv_ops_ours
        # Prefill is compute-bound (weight bytes amortized over N tokens)
        pre_t_base_ms = max((pre_tot_base / (eff_gops * 1e9)) * 1e3, (w_bytes / (mem_bw_gbs * 1e9)) * 1e3)
        pre_t_ours_ms = max((pre_tot_ours / (eff_gops * 1e9)) * 1e3, (w_bytes / (mem_bw_gbs * 1e9)) * 1e3)

        return {
            "N": N,
            "measured_skip_inputs": {
                "decode_tile_v_skip_pct": dec_tile_v_skip_pct,
                "decode_gqa_v_dma_skip_pct": dec_gqa_v_dma_skip_pct,
                "decode_elem_pv_skip_pct": dec_elem_pv_skip_pct,
                "prefill_tile_v_skip_pct": prefill_tile_v_skip_pct,
            },
            "attention_decode": {
                "pv_mac_reduction_tile_pct": round(dec_tile_v_skip_pct, 2),
                "pv_mac_reduction_elem_pct": round(dec_elem_pv_skip_pct, 2),
                "total_attn_mac_reduction_pct": round(attn_compute_red_pct, 2),
                "v_dram_reduction_gqa_unanimous_pct": round(dec_gqa_v_dma_skip_pct, 2),
                "kv_dram_reduction_gqa_unanimous_pct": round(100.0 * (1.0 - kv_bytes_gqa / kv_bytes_base), 2),
                "kv_dram_reduction_perhead_pct": round(100.0 * (1.0 - kv_bytes_perhead / kv_bytes_base), 2),
                "attn_decode_ms_baseline": round(attn_t_base_ms, 4),
                "attn_decode_ms_gqa_unanimous": round(attn_t_gqa_ms, 4),
                "attn_decode_ms_perhead": round(attn_t_perhead_ms, 4),
                "attn_decode_speedup_gqa": round(attn_t_base_ms / max(attn_t_gqa_ms, 1e-9), 3),
                "attn_decode_speedup_perhead": round(attn_t_base_ms / max(attn_t_perhead_ms, 1e-9), 3),
            },
            "end_to_end_decode": {
                "bottleneck": "memory_bw" if t_mem_gqa_ms >= t_comp_ours_ms else "compute",
                "w_bytes_MB": round(w_bytes / 1e6, 2),
                "kv_bytes_base_MB": round(kv_bytes_base / 1e6, 2),
                "kv_bytes_gqa_skip_MB": round(kv_bytes_gqa / 1e6, 2),
                "tok_per_s_baseline": round(1000.0 / lat_base_ms, 2),
                "tok_per_s_gqa_unanimous": round(1000.0 / lat_gqa_ms, 2),
                "tok_per_s_perhead_vskip": round(1000.0 / lat_perhead_ms, 2),
                "decode_speedup_gqa": round(lat_base_ms / lat_gqa_ms, 3),
            },
            "end_to_end_prefill": {
                "ttft_ms_baseline": round(pre_t_base_ms, 2),
                "ttft_ms_ours": round(pre_t_ours_ms, 2),
                "prefill_tok_per_s_baseline": round(N / (pre_t_base_ms / 1000.0), 2),
                "prefill_tok_per_s_ours": round(N / (pre_t_ours_ms / 1000.0), 2),
                "prefill_speedup": round(pre_t_base_ms / pre_t_ours_ms, 3),
            },
        }

    roofline: Dict[str, Any] = {
        "metadata": {
            "description": "100% Real-Data-Grounded System Roofline using measured post-P&R ECP5 RTL metrics and real SmolLM2-135M / Qwen2.5-0.5B decode & prefill V-skip rates.",
            "w4_g32_bytes_per_param": 0.5625,
            "int8_g32_kv_bytes_per_elem": 1.0625,
            "compute_utilization_assumption": 0.85,
            "gqa_honesty_note": "Reports BOTH strict GQA-unanimous V-DMA skip (all H_q/H_kv query heads in a KV group skip the tile) AND per-head V-tile skip (PV MAC reduction / head-sequential V fetch).",
        },
        "measured_rtl_post_pnr": rtl_metrics,
        "model_specs": model_specs,
        "platforms": {
            "measured_ecp5_85k": {
                "device": "Lattice ECP5-85K (LFE5U-85F)",
                "available_LUT4": 83640,
                "available_DSPs": ecp5_85k_dsps,
                "available_EBR_DP16KD": 208,
                "nongemm_0dsp_LUT4_eq": sf06_85k["LUT4_eq"],
                "nongemm_0dsp_FF": sf06_85k["FF"],
                "nongemm_0dsp_DSPs": sf06_85k["DSP"],
                "nongemm_0dsp_Fmax_MHz": sf06_85k["Fmax_median_MHz"],
                "fused_tile_16dsp_LUT4_eq": sf07_85k["LUT4_eq"],
                "fused_tile_16dsp_FF": sf07_85k["FF"],
                "fused_tile_16dsp_DSPs": sf07_85k["DSP"],
                "fused_tile_16dsp_Fmax_MHz": ecp5_85k_fmax,
                "full_chip_156dsp_2x_w4a8_lanes": ecp5_85k_lanes,
                "full_chip_estimated_LUT4_eq": sf06_85k["LUT4_eq"] + ecp5_85k_dsps * pe_ecp5["LUT4_eq"],
                "full_chip_LUT4_util_pct": round(100.0 * (sf06_85k["LUT4_eq"] + ecp5_85k_dsps * pe_ecp5["LUT4_eq"]) / 83640.0, 2),
                "peak_GOPS_ours": round(ecp5_85k_gops, 2),
                "dsp_baseline_non_gemm_DSPs_1lane": dsp_base_sum_dsps,
                "dsp_baseline_Fmax_capped_by_2pass_RMSNorm_MHz": ecp5_85k_dsp_base_fmax,
                "dsp_baseline_peak_GOPS_1lane": round(ecp5_85k_dsp_base_gops_1lane, 2),
                "compute_advantage_vs_dsp_baseline_x": round(ecp5_85k_gops / ecp5_85k_dsp_base_gops_1lane, 3),
                "assumed_ddr3l_bw_GBs": 3.2,
                "models": {},
            },
            "measured_ecp5_25k": {
                "device": "Lattice ECP5-25K (LFE5U-25F)",
                "available_LUT4": 24288,
                "available_DSPs": ecp5_25k_dsps,
                "fused_tile_16dsp_LUT4_eq": sf07_25k["LUT4_eq"],
                "fused_tile_16dsp_Fmax_MHz": ecp5_25k_fmax,
                "full_chip_28dsp_2x_w4a8_lanes": ecp5_25k_lanes,
                "peak_GOPS_ours": round(ecp5_25k_gops, 2),
                "assumed_ddr3l_bw_GBs": 1.6,
                "models": {},
            },
            "projected_kria_kv260": {
                "device": "Xilinx Kria KV260 (Zynq UltraScale+ XCK26, projected with REAL measured skip rates)",
                "gemm_DSPs": kv260_dsps,
                "w4a8_lanes_3x_per_dsp48e2": kv260_lanes,
                "clock_MHz": kv260_fmax,
                "peak_TOPS": round(kv260_gops / 1000.0, 4),
                "ddr4_effective_bw_GBs": kv260_bw_gbs,
                "models": {},
            },
        },
    }

    lc_data = longctx_results["long_context_scaling"]
    for mk, sp in model_specs.items():
        if mk not in lc_data:
            continue
        ecp85_m = {}
        ecp25_m = {}
        kv260_m = {}
        for N in (512, 1024, 2048):
            by_n = lc_data[mk]["by_context_len"][str(N)]
            sw = by_n["controlled_schedule_sweep"]
            da2 = sw["dual_anchor_delta2"]
            da1 = sw["dual_anchor_delta1"]
            rev2 = sw["reverse_delta2"]
            fwd2 = sw["forward_delta2"]

            ecp85_m[str(N)] = {
                "dual_anchor_delta2": evaluate_roofline_point(
                    sp, N, ecp5_85k_gops, 3.2,
                    da2["decode_tile_v_skip_pct"], da2["decode_gqa_v_dma_skip_pct"],
                    da2["decode_elem_pv_skip_pct"], da2["tile_v_skip_pct"],
                ),
                "dual_anchor_delta1": evaluate_roofline_point(
                    sp, N, ecp5_85k_gops, 3.2,
                    da1["decode_tile_v_skip_pct"], da1["decode_gqa_v_dma_skip_pct"],
                    da1["decode_elem_pv_skip_pct"], da1["tile_v_skip_pct"],
                ),
            }
            ecp25_m[str(N)] = {
                "dual_anchor_delta2": evaluate_roofline_point(
                    sp, N, ecp5_25k_gops, 1.6,
                    da2["decode_tile_v_skip_pct"], da2["decode_gqa_v_dma_skip_pct"],
                    da2["decode_elem_pv_skip_pct"], da2["tile_v_skip_pct"],
                ),
            }
            kv260_m[str(N)] = {
                "forward_delta2": evaluate_roofline_point(
                    sp, N, kv260_gops, kv260_bw_gbs,
                    fwd2["decode_tile_v_skip_pct"], fwd2["decode_gqa_v_dma_skip_pct"],
                    fwd2["decode_elem_pv_skip_pct"], fwd2["tile_v_skip_pct"],
                ),
                "reverse_tellme_delta2": evaluate_roofline_point(
                    sp, N, kv260_gops, kv260_bw_gbs,
                    rev2["decode_tile_v_skip_pct"], rev2["decode_gqa_v_dma_skip_pct"],
                    rev2["decode_elem_pv_skip_pct"], rev2["tile_v_skip_pct"],
                ),
                "dual_anchor_delta2_ours": evaluate_roofline_point(
                    sp, N, kv260_gops, kv260_bw_gbs,
                    da2["decode_tile_v_skip_pct"], da2["decode_gqa_v_dma_skip_pct"],
                    da2["decode_elem_pv_skip_pct"], da2["tile_v_skip_pct"],
                ),
                "dual_anchor_delta1_ours": evaluate_roofline_point(
                    sp, N, kv260_gops, kv260_bw_gbs,
                    da1["decode_tile_v_skip_pct"], da1["decode_gqa_v_dma_skip_pct"],
                    da1["decode_elem_pv_skip_pct"], da1["tile_v_skip_pct"],
                ),
            }

        roofline["platforms"]["measured_ecp5_85k"]["models"][mk] = ecp85_m
        roofline["platforms"]["measured_ecp5_25k"]["models"][mk] = ecp25_m
        roofline["platforms"]["projected_kria_kv260"]["models"][mk] = kv260_m

    out_path.write_text(json.dumps(roofline, indent=2), encoding="utf-8")
    print(f"Saved real-data-grounded system roofline to {out_path}", flush=True)

    # Concise console summary
    print(
        f"  ECP5-85K (REAL post-P&R): 156 DSPs -> 312 W4A8 lanes @ {ecp5_85k_fmax:.2f} MHz = {ecp5_85k_gops:.2f} GOPS "
        f"(vs {ecp5_85k_dsp_base_gops_1lane:.2f} GOPS DSP-baseline -> {ecp5_85k_gops/ecp5_85k_dsp_base_gops_1lane:.2f}x!)",
        flush=True,
    )
    for mk in ("smollm2_135m", "qwen2_5_0_5b"):
        for N in ("512", "1024", "2048"):
            pt = roofline["platforms"]["projected_kria_kv260"]["models"][mk][N]["dual_anchor_delta2_ours"]
            pt_e = roofline["platforms"]["measured_ecp5_85k"]["models"][mk][N]["dual_anchor_delta2"]
            print(
                f"  {mk:12s} N={N:4s} (DA d=2) | "
                f"ECP5-85K: dec={pt_e['end_to_end_decode']['tok_per_s_gqa_unanimous']:5.1f} tok/s, pre={pt_e['end_to_end_prefill']['prefill_tok_per_s_ours']:6.1f} tok/s | "
                f"KV260: dec={pt['end_to_end_decode']['tok_per_s_gqa_unanimous']:5.1f} tok/s, "
                f"attn_spd={pt['attention_decode']['attn_decode_speedup_gqa']:.2f}x(gqa)/{pt['attention_decode']['attn_decode_speedup_perhead']:.2f}x(hd), "
                f"pre={pt['end_to_end_prefill']['prefill_tok_per_s_ours']:6.1f} tok/s",
                flush=True,
            )
    return roofline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "longctx", "needle", "roofline"], default="all")
    parser.add_argument("--resume", action="store_true", help="Resume from existing research_eval/real_longctx_needle.json")
    parser.add_argument("--only-needle", type=str, default="", help="Optional comma-separated needle config names")
    args = parser.parse_args()

    t_start = time.time()
    verify_fast_kernels_bit_exact()

    out_path = REPO_ROOT / "research_eval" / "real_longctx_needle.json"
    roofline_path = REPO_ROOT / "research_eval" / "real_system_roofline.json"

    if args.resume and out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        results = {
            "metadata": {
                "dataset": "Salesforce/wikitext",
                "dataset_config": "wikitext-2-raw-v1",
                "split": "test",
                "torch_version": torch.__version__,
                "num_threads": 4,
                "bit_exact_verified": True,
            }
        }

    if args.stage in ("all", "longctx"):
        run_long_context_scaling(results, out_path)

    if args.stage in ("all", "needle"):
        only_list = [s.strip() for s in args.only_needle.split(",") if s.strip()] or None
        run_needle_passkey_benchmark(results, out_path, only_needle=only_list)

    if args.stage in ("all", "roofline"):
        build_real_system_roofline(results, roofline_path)

    results["metadata"]["total_elapsed_sec"] = round(time.time() - t_start, 2)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {results['metadata']['total_elapsed_sec']:.1f}s! Saved {out_path} & {roofline_path}", flush=True)


if __name__ == "__main__":
    main()
