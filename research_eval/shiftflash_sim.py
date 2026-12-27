"""Bit-exact integer-ceiling base-2 shift-rescaled FlashAttention simulator.

Implements the exact hardware arithmetic for ShiftFlash-Former:
  - Column tile size: tile_bc = 32
  - Base-2 score fractional bits: f = 5 (u_fx = round(s * log2(e) * 2^f))
  - Integer-ceiling running max: M_tile = ceil(u_tile_max / 2^f) = (u_tile_max + 2^f - 1) >> f
  - Exact power-of-2 rescaling: delta_M = M_new - M_old >= 0 -> arithmetic right shift by delta_M
  - Fractional exp2 LUT: 2^f = 32 entries with r = 6 fractional bits: LUT[g] = round(2^(-g/32) * 2^6)
  - Unnormalized weight precision: p = 12 fractional bits (feed to PV MAC)
  - Output/denominator accumulator guard bits: o_guard = 4 extra LSBs
  - V-skip threshold: tau(N) = ceil(log2(N)) + delta
  - Schedules:
      * 'forward':     [0, 1, ..., t_max]
      * 'reverse':     [t_max, t_max - 1, ..., 0]           (TeLLMe)
      * 'dual_anchor': [0, t_max, t_max - 1, ..., 1]        (Ours)

Includes both a vectorized PyTorch implementation and a pure-Python scalar
reference verified 100% bit-for-bit identical on random and real inputs.
"""

import math
from typing import Dict, List, Tuple

import torch

LOG2E = math.log2(math.e)


def make_exp2_lut(f: int = 5, r: int = 6) -> List[int]:
    """Build 2^f-entry integer LUT for 2^(-g / 2^f) scaled by 2^r."""
    size = 1 << f
    scale = 1 << r
    return [int(round((2.0 ** (-g / size)) * scale)) for g in range(size)]


def schedule_tile_order(t_max: int, schedule: str) -> List[int]:
    """Return causal tile visitation order for queries in tile t_max."""
    if schedule == "forward":
        return list(range(0, t_max + 1))
    elif schedule == "reverse":
        return list(range(t_max, -1, -1))
    elif schedule == "dual_anchor":
        if t_max == 0:
            return [0]
        elif t_max == 1:
            return [0, 1]
        else:
            return [0, t_max] + list(range(t_max - 1, 0, -1))
    else:
        raise ValueError(f"Unknown schedule: {schedule}")


def quantize_scores_and_v(
    scores: torch.Tensor,
    v: torch.Tensor,
    f: int = 5,
    v_frac: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize FP32 pre-softmax scores (H, N, N) to base-2 fixed-point int64 and V (H, N, d_h) to int64."""
    u_fx = torch.round(scores.to(torch.float64) * (LOG2E * (1 << f))).to(torch.int64)
    v_int = torch.round(v.to(torch.float64) * (1 << v_frac)).to(torch.int64)
    return u_fx, v_int


def _arith_rshift_int64_vec(x: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """Safe arithmetic right shift for int64 tensors, saturating shifts >= 63 to 0."""
    clamped = shift.clamp(0, 62)
    shifted = torch.bitwise_right_shift(x, clamped)
    return torch.where(shift >= 63, torch.zeros_like(shifted), shifted)


def shiftflash_attention_vectorized(
    scores: torch.Tensor,
    v: torch.Tensor,
    schedule: str,
    delta: int,
    tile_bc: int = 32,
    f: int = 5,
    r: int = 6,
    p: int = 12,
    o_guard: int = 4,
    v_frac: int = 10,
    return_int_accum: bool = False,
    prequantized: Tuple[torch.Tensor, torch.Tensor] | None = None,
) -> Dict[str, object]:
    """Vectorized bit-exact integer-ceiling base-2 shift-rescaled causal FlashAttention.

    Args:
        scores: (H, N, N) FP32 pre-softmax scaled scores Q*K^T / sqrt(d_h) (unmasked or causal).
        v: (H, N, d_h) FP32 value tensor (expanded to H heads).
        schedule: 'forward' | 'reverse' | 'dual_anchor'
        delta: integer margin in tau(N) = ceil(log2(N)) + delta.
        prequantized: optional (u_fx, v_f64) tuple from quantize_scores_and_v to reuse across sweeps.
    Returns:
        Dictionary with output tensor (H, N, d_h) and exact skip/rescale counters.
    """
    H, N, N2 = scores.shape
    assert N == N2 and N % tile_bc == 0, f"Expected square N divisible by {tile_bc}, got {scores.shape}"
    d_h = v.shape[-1]
    T = N // tile_bc
    tau = int(math.ceil(math.log2(N))) + int(delta)

    if prequantized is not None:
        u_fx, v_f64 = prequantized
    else:
        u_fx, v_int = quantize_scores_and_v(scores, v, f=f, v_frac=v_frac)
        assert int(v_int.abs().max().item()) < (1 << 34), "v_int exceeds 53-bit exact float64 matmul bound"
        v_f64 = v_int.to(torch.float64)
    lut = torch.tensor(make_exp2_lut(f=f, r=r), dtype=torch.int64, device=scores.device)

    f_mask = (1 << f) - 1
    f_ceil_add = (1 << f) - 1
    p_minus_r = p - r
    NEG_INF_INT = -(1 << 50)

    O_all = torch.zeros((H, N, d_h), dtype=torch.int64, device=scores.device)
    l_all = torch.zeros((H, N), dtype=torch.int64, device=scores.device)

    # Per-query statistics (H, N)
    tiles_skipped_q = torch.zeros((H, N), dtype=torch.int64, device=scores.device)
    tiles_total_q = torch.zeros((H, N), dtype=torch.int64, device=scores.device)
    elems_skipped_q = torch.zeros((H, N), dtype=torch.int64, device=scores.device)
    elems_total_q = torch.zeros((H, N), dtype=torch.int64, device=scores.device)
    rescales_q = torch.zeros((H, N), dtype=torch.int64, device=scores.device)

    local_idx = torch.arange(tile_bc, device=scores.device)

    for q_t in range(T):
        q_start = q_t * tile_bc
        q_end = q_start + tile_bc
        q_pos = q_start + local_idx  # (Bc,)

        order = schedule_tile_order(q_t, schedule)
        tiles_total_q[:, q_start:q_end] = len(order)
        # Valid elements for query i is i + 1
        elems_total_q[:, q_start:q_end] = (q_pos + 1).unsqueeze(0)

        M = torch.zeros((H, tile_bc), dtype=torch.int64, device=scores.device)
        l_acc = torch.zeros((H, tile_bc), dtype=torch.int64, device=scores.device)
        O_acc = torch.zeros((H, tile_bc, d_h), dtype=torch.int64, device=scores.device)

        for step_idx, k_t in enumerate(order):
            k_start = k_t * tile_bc
            k_end = k_start + tile_bc
            k_pos = k_start + local_idx  # (Bc,)

            u_tile = u_fx[:, q_start:q_end, k_start:k_end]  # (H, Bc, Bc)
            v_tile_f64 = v_f64[:, k_start:k_end, :]         # (H, Bc, d_h)

            if k_t == q_t:
                valid = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)  # (Bc, Bc)
                valid_count = valid.sum(dim=-1, dtype=torch.int64).unsqueeze(0)  # (1, Bc)
                u_masked = torch.where(valid.unsqueeze(0), u_tile, torch.full_like(u_tile, NEG_INF_INT))
            else:
                valid = None
                valid_count = tile_bc
                u_masked = u_tile

            u_tile_max = u_masked.max(dim=-1).values  # (H, Bc)
            M_tile = torch.bitwise_right_shift(u_tile_max + f_ceil_add, f)

            if step_idx == 0:
                M = M_tile
                tile_skip = torch.zeros((H, tile_bc), dtype=torch.bool, device=scores.device)
            else:
                tile_skip = M_tile <= (M - tau)
                tiles_skipped_q[:, q_start:q_end] += tile_skip.to(torch.int64)
                if valid is None:
                    elems_skipped_q[:, q_start:q_end] += tile_skip.to(torch.int64) * tile_bc
                else:
                    elems_skipped_q[:, q_start:q_end] += tile_skip.to(torch.int64) * valid_count

                if tile_skip.all():
                    continue

                active_tile = ~tile_skip
                need_rescale = active_tile & (M_tile > M)
                delta_M = torch.where(need_rescale, M_tile - M, torch.zeros_like(M))
                rescales_q[:, q_start:q_end] += need_rescale.to(torch.int64)
                M = torch.where(need_rescale, M_tile, M)

                if need_rescale.any():
                    l_acc = torch.where(need_rescale, _arith_rshift_int64_vec(l_acc, delta_M), l_acc)
                    O_acc = torch.where(
                        need_rescale.unsqueeze(-1),
                        _arith_rshift_int64_vec(O_acc, delta_M.unsqueeze(-1)),
                        O_acc,
                    )

            # Compute distances for active (non-skipped) rows
            d_fx = (M.unsqueeze(-1) << f) - u_tile  # (H, Bc, Bc)
            k_part = torch.bitwise_right_shift(d_fx, f)
            g_part = torch.bitwise_and(d_fx, f_mask)

            elem_active = (k_part < tau) & (~tile_skip.unsqueeze(-1))
            if valid is not None:
                elem_active = elem_active & valid.unsqueeze(0)
                # Count element skips only for non-skipped tiles (skipped tiles already counted)
                elem_skip_in_active_tile = valid.unsqueeze(0) & (~tile_skip.unsqueeze(-1)) & (k_part >= tau)
            else:
                elem_skip_in_active_tile = (~tile_skip.unsqueeze(-1)) & (k_part >= tau)

            elems_skipped_q[:, q_start:q_end] += elem_skip_in_active_tile.sum(dim=-1, dtype=torch.int64)

            # Clamp k_part safely for shift calculation on active elements
            k_safe = k_part.clamp(0, 62)
            lut_val = lut[g_part]  # (H, Bc, Bc)

            # Weight in Q1.p (p fractional bits):
            # if k <= p - r: lut_val << (p - r - k)
            # else:          lut_val >> (k - (p - r))
            lshift_amt = (p_minus_r - k_safe).clamp(0, 62)
            rshift_amt = (k_safe - p_minus_r).clamp(0, 62)
            w_p = torch.where(
                k_safe <= p_minus_r,
                torch.bitwise_left_shift(lut_val, lshift_amt),
                torch.bitwise_right_shift(lut_val, rshift_amt),
            )
            w_p = torch.where(elem_active, w_p, torch.zeros_like(w_p))

            # Accumulate with o_guard extra LSBs
            l_tile = w_p.sum(dim=-1)  # (H, Bc)
            # Exact integer matmul via 53-bit IEEE-754 float64 BLAS dgemm:
            # max |sum(w_p * v_int)| <= tile_bc * 2^12 * 2^34 = 2^51 < 2^53 (0 rounding!)
            O_tile = torch.matmul(w_p.to(torch.float64), v_tile_f64).to(torch.int64)

            l_acc = l_acc + torch.bitwise_left_shift(l_tile, o_guard)
            O_acc = O_acc + torch.bitwise_left_shift(O_tile, o_guard)

        O_all[:, q_start:q_end, :] = O_acc
        l_all[:, q_start:q_end] = l_acc

    # Final exact ratio of integer accumulators
    out = (O_all.to(torch.float64) / l_all.to(torch.float64).clamp(min=1.0).unsqueeze(-1)) / float(1 << v_frac)
    res = {
        "out": out.to(torch.float32),
        "tiles_skipped_q": tiles_skipped_q,
        "tiles_total_q": tiles_total_q,
        "elems_skipped_q": elems_skipped_q,
        "elems_total_q": elems_total_q,
        "rescales_q": rescales_q,
        "tau": tau,
    }
    if return_int_accum:
        res["O_all"] = O_all
        res["l_all"] = l_all
    return res


def shiftflash_attention_scalar_ref(
    scores: torch.Tensor,
    v: torch.Tensor,
    schedule: str,
    delta: int,
    tile_bc: int = 32,
    f: int = 5,
    r: int = 6,
    p: int = 12,
    o_guard: int = 4,
    v_frac: int = 10,
) -> Dict[str, object]:
    """Pure-Python scalar integer reference for bit-exact verification."""
    H, N, _ = scores.shape
    d_h = v.shape[-1]
    tau = int(math.ceil(math.log2(N))) + int(delta)
    u_fx_t, v_int_t = quantize_scores_and_v(scores, v, f=f, v_frac=v_frac)
    u_fx = u_fx_t.tolist()
    v_int = v_int_t.tolist()
    lut = make_exp2_lut(f=f, r=r)
    f_mask = (1 << f) - 1
    f_ceil_add = (1 << f) - 1
    p_minus_r = p - r

    O_all = [[[0] * d_h for _ in range(N)] for _ in range(H)]
    l_all = [[0] * N for _ in range(H)]
    tiles_skipped_q = [[0] * N for _ in range(H)]
    elems_skipped_q = [[0] * N for _ in range(H)]
    rescales_q = [[0] * N for _ in range(H)]

    for h in range(H):
        for i in range(N):
            t_max = i // tile_bc
            order = schedule_tile_order(t_max, schedule)
            M = 0
            l_acc = 0
            O_acc = [0] * d_h

            for step_idx, k_t in enumerate(order):
                k_start = k_t * tile_bc
                k_end = min(k_start + tile_bc, i + 1)
                valid_cnt = k_end - k_start

                u_tile_max = max(u_fx[h][i][k_start:k_end])
                M_tile = (u_tile_max + f_ceil_add) >> f

                if step_idx == 0:
                    M = M_tile
                else:
                    if M_tile <= M - tau:
                        tiles_skipped_q[h][i] += 1
                        elems_skipped_q[h][i] += valid_cnt
                        continue
                    if M_tile > M:
                        delta_M = M_tile - M
                        rescales_q[h][i] += 1
                        M = M_tile
                        if delta_M >= 63:
                            l_acc = 0
                            O_acc = [0] * d_h
                        else:
                            l_acc = l_acc >> delta_M
                            O_acc = [val >> delta_M for val in O_acc]

                l_tile = 0
                O_tile = [0] * d_h
                for j in range(k_start, k_end):
                    d_fx = (M << f) - u_fx[h][i][j]
                    k_part = d_fx >> f
                    if k_part >= tau:
                        elems_skipped_q[h][i] += 1
                        continue
                    g_part = d_fx & f_mask
                    lv = lut[g_part]
                    if k_part <= p_minus_r:
                        w_p = lv << (p_minus_r - k_part)
                    else:
                        w_p = lv >> (k_part - p_minus_r)
                    l_tile += w_p
                    vj = v_int[h][j]
                    for c in range(d_h):
                        O_tile[c] += w_p * vj[c]

                l_acc += l_tile << o_guard
                for c in range(d_h):
                    O_acc[c] += O_tile[c] << o_guard

            l_all[h][i] = l_acc
            O_all[h][i] = O_acc

    return {
        "O_all": torch.tensor(O_all, dtype=torch.int64),
        "l_all": torch.tensor(l_all, dtype=torch.int64),
        "tiles_skipped_q": torch.tensor(tiles_skipped_q, dtype=torch.int64),
        "elems_skipped_q": torch.tensor(elems_skipped_q, dtype=torch.int64),
        "rescales_q": torch.tensor(rescales_q, dtype=torch.int64),
    }


def verify_bit_exactness() -> None:
    """Assert 100% bit-for-bit integer equivalence between vectorized and scalar reference."""
    torch.manual_seed(42)
    # Create realistic scores with strong attention sink at pos 0 + local window + negative outliers
    H, N, d_h = 3, 128, 16
    scores = torch.randn(H, N, N) * 3.0
    scores[:, :, 0] += 12.0  # strong sink at token 0
    for i in range(N):
        scores[:, i, max(0, i - 4):i + 1] += 8.0  # local window
    # Inject extreme negative/positive tile to also test delta_M >= 63 saturation edge
    scores[0, 100, 32:64] = -80.0
    v = torch.randn(H, N, d_h) * 2.5

    for sched in ("forward", "reverse", "dual_anchor"):
        for delta in (1, 2, 3, 4):
            vec = shiftflash_attention_vectorized(
                scores, v, schedule=sched, delta=delta, return_int_accum=True
            )
            ref = shiftflash_attention_scalar_ref(scores, v, schedule=sched, delta=delta)
            assert torch.equal(vec["O_all"], ref["O_all"]), f"O_all mismatch for {sched} delta={delta}"
            assert torch.equal(vec["l_all"], ref["l_all"]), f"l_all mismatch for {sched} delta={delta}"
            assert torch.equal(vec["tiles_skipped_q"], ref["tiles_skipped_q"]), f"tiles_skipped mismatch"
            assert torch.equal(vec["elems_skipped_q"], ref["elems_skipped_q"]), f"elems_skipped mismatch"
            assert torch.equal(vec["rescales_q"], ref["rescales_q"]), f"rescales mismatch"


if __name__ == "__main__":
    verify_bit_exactness()
    print("PASS: 100% bit-for-bit integer equivalence across forward/reverse/dual_anchor & delta={1,2,3,4}!")
