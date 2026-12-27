#!/usr/bin/env python3
"""Phase 2: Comprehensive Real Pretrained LLM Profiling for ShiftFlash-Former.

Profiles TWO real pretrained HuggingFace LLMs:
  - HuggingFaceTB/SmolLM2-135M (30L, d=576, H=9, HKV=3, d_h=64, d_ff=1536)
  - Qwen/Qwen2.5-0.5B          (24L, d=896, H=14, HKV=2, d_h=64, d_ff=4864)
on real WikiText-2 (Salesforce/wikitext, wikitext-2-raw-v1, test split):
  (a) Baseline FP32 WikiText-2 Perplexity (with 4-chunk warmup timing)
  (b) Real Per-Layer RMSNorm Gamma Statistics across ALL layers
  (c) Real Massive Activation & Hidden-State Outlier Profiling (8 seqs x 512)
  (d) Real Attention Sink & Empirical Bit-Exact ShiftFlash V-Skip Sweep
      (Forward vs Reverse vs Dual-Anchor across delta={1,2,3,4})
  (e) Compact (<500 KB) Real Hardware Verification Vectors for Verilator RTL
"""

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# Ensure repo root is importable
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

torch.set_num_threads(4)
CACHE_DIR = str((REPO_ROOT / ".cache" / "hf").resolve())
os.environ["HF_HOME"] = CACHE_DIR
os.environ["HF_DATASETS_CACHE"] = CACHE_DIR

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from research_eval.shiftflash_sim import (
    quantize_scores_and_v,
    shiftflash_attention_scalar_ref,
    shiftflash_attention_vectorized,
    verify_bit_exactness,
)

# ---------------------------------------------------------------------------
# Global attention-capture registry for transformers 5.x ALL_ATTENTION_FUNCTIONS
# ---------------------------------------------------------------------------
_CAPTURE_CALLBACK = None


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def _capture_eager_attention(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    """Exact FP32 eager causal attention that invokes _CAPTURE_CALLBACK on post-RoPE (Q, K, V)."""
    num_kv_groups = getattr(module, "num_key_value_groups", query.shape[1] // key.shape[1])
    key_states = _repeat_kv(key, num_kv_groups)
    value_states = _repeat_kv(value, num_kv_groups)

    # Pre-softmax unmasked scaled dot-product scores: (B, H, N, N)
    raw_scores = torch.matmul(query, key_states.transpose(2, 3)) * scaling

    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        masked_scores = raw_scores + causal_mask
    else:
        N = raw_scores.shape[-1]
        cm = torch.triu(torch.full((N, N), float("-inf"), dtype=raw_scores.dtype, device=raw_scores.device), diagonal=1)
        masked_scores = raw_scores + cm.unsqueeze(0).unsqueeze(0)

    attn_weights = F.softmax(masked_scores, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_output = torch.matmul(attn_weights, value_states)

    if _CAPTURE_CALLBACK is not None:
        _CAPTURE_CALLBACK(
            layer_idx=module.layer_idx,
            query=query.detach(),
            key_kv=key.detach(),
            value_kv=value.detach(),
            raw_scores=raw_scores.detach(),
            attn_weights=attn_weights.detach(),
            value_rep=value_states.detach(),
            attn_out_fp32=attn_output.detach(),
        )

    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


ALL_ATTENTION_FUNCTIONS.register("shiftflash_capture", _capture_eager_attention)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_wikitext2_tokens(tokenizer) -> torch.Tensor:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test", cache_dir=CACHE_DIR)
    text = "\n\n".join(ds["text"])
    ids = tokenizer(text, return_tensors="pt")["input_ids"][0]
    return ids


def eval_fp32_ppl(
    model,
    token_ids: torch.Tensor,
    seq_len: int,
    num_chunks: int,
    sub_report_chunks: int,
    warmup_chunks: int = 4,
    label: str = "",
) -> Dict[str, Any]:
    """Benchmark 4-chunk warmup then compute exact FP32 WikiText-2 PPL on non-overlapping chunks."""
    max_avail = token_ids.numel() // seq_len
    num_chunks = min(num_chunks, max_avail)

    # 4-chunk warmup
    t_w0 = time.time()
    with torch.no_grad():
        for c in range(warmup_chunks):
            chunk = token_ids[c * seq_len : (c + 1) * seq_len].unsqueeze(0)
            _ = model(chunk)
    warmup_sec = time.time() - t_w0
    print(f"  [{label}] Warmup {warmup_chunks} chunks (L={seq_len}): {warmup_sec:.2f}s ({warmup_sec/warmup_chunks:.2f}s/chunk)", flush=True)

    # Full standardized evaluation
    total_nll = 0.0
    total_pred = 0
    sub_nll = None
    sub_pred = None

    t0 = time.time()
    with torch.no_grad():
        for c in range(num_chunks):
            chunk = token_ids[c * seq_len : (c + 1) * seq_len].unsqueeze(0)
            logits = model(chunk).logits  # (1, L, V)
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = chunk[:, 1:].contiguous()
            loss_sum = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="sum",
            ).item()
            n_pred = shift_labels.numel()
            total_nll += loss_sum
            total_pred += n_pred

            if (c + 1) == sub_report_chunks:
                sub_nll = total_nll
                sub_pred = total_pred
            if (c + 1) % 16 == 0 or (c + 1) == num_chunks:
                cur_ppl = math.exp(total_nll / total_pred)
                elapsed = time.time() - t0
                print(
                    f"  [{label}] Chunk {c+1}/{num_chunks}: running PPL={cur_ppl:.4f} "
                    f"({elapsed:.1f}s, {elapsed/(c+1):.2f}s/chunk)",
                    flush=True,
                )

    eval_sec = time.time() - t0
    avg_nll = total_nll / total_pred
    ppl = math.exp(avg_nll)
    result = {
        "seq_len": seq_len,
        "num_chunks": num_chunks,
        "total_tokens": num_chunks * seq_len,
        "predicted_tokens": total_pred,
        "avg_nll": round(avg_nll, 6),
        "ppl": round(ppl, 4),
        "warmup_chunks": warmup_chunks,
        "warmup_sec": round(warmup_sec, 3),
        "eval_sec": round(eval_sec, 3),
        "sec_per_chunk": round(eval_sec / num_chunks, 4),
        "tokens_per_sec": round((num_chunks * seq_len) / eval_sec, 2),
    }
    if sub_nll is not None and sub_pred is not None:
        result[f"ppl_first_{sub_report_chunks}_chunks"] = round(math.exp(sub_nll / sub_pred), 4)
        result[f"tokens_first_{sub_report_chunks}_chunks"] = sub_report_chunks * seq_len
    return result


def profile_rmsnorm_gammas(model) -> Dict[str, Any]:
    """Compute exact per-layer RMSNorm gamma statistics for input_layernorm, post_attention_layernorm, and final norm."""
    def stats_for_vec(w: torch.Tensor) -> Dict[str, Any]:
        w_f = w.detach().to(torch.float64)
        w_abs = w_f.abs()
        min_v = float(w_f.min().item())
        max_v = float(w_f.max().item())
        med_v = float(w_f.median().item())
        min_abs = float(w_abs.min().item())
        max_abs = float(w_abs.max().item())
        med_abs = float(w_abs.median().item())
        top5_idx = torch.topk(w_abs, k=5).indices.tolist()
        bot5_idx = torch.topk(w_abs, k=5, largest=False).indices.tolist()
        return {
            "min": round(min_v, 6),
            "max": round(max_v, 6),
            "median": round(med_v, 6),
            "min_abs": round(min_abs, 6),
            "max_abs": round(max_abs, 6),
            "median_abs": round(med_abs, 6),
            "max_over_min": round(max_v / min_v, 4) if min_v > 0 else None,
            "max_over_min_abs": round(max_abs / max(min_abs, 1e-12), 4),
            "num_negative": int((w_f < 0).sum().item()),
            "num_abs_lt_1e_2": int((w_abs < 1e-2).sum().item()),
            "top5_outlier_channels": [{"ch": int(i), "val": round(float(w_f[i].item()), 6)} for i in top5_idx],
            "bottom5_abs_channels": [{"ch": int(i), "val": round(float(w_f[i].item()), 6)} for i in bot5_idx],
        }

    per_layer = []
    worst_ratio = -1.0
    worst_desc = ""
    global_min = float("inf")
    global_max = float("-inf")
    global_min_abs = float("inf")
    global_max_abs = 0.0
    total_neg = 0

    for idx, layer in enumerate(model.model.layers):
        in_st = stats_for_vec(layer.input_layernorm.weight)
        pa_st = stats_for_vec(layer.post_attention_layernorm.weight)
        per_layer.append({
            "layer": idx,
            "input_layernorm": in_st,
            "post_attention_layernorm": pa_st,
        })
        for tag, st in [("input_layernorm", in_st), ("post_attention_layernorm", pa_st)]:
            global_min = min(global_min, st["min"])
            global_max = max(global_max, st["max"])
            global_min_abs = min(global_min_abs, st["min_abs"])
            global_max_abs = max(global_max_abs, st["max_abs"])
            total_neg += st["num_negative"]
            if st["max_over_min_abs"] > worst_ratio:
                worst_ratio = st["max_over_min_abs"]
                worst_desc = f"L{idx}.{tag}"

    final_st = stats_for_vec(model.model.norm.weight)
    return {
        "summary": {
            "global_min": round(global_min, 6),
            "global_max": round(global_max, 6),
            "global_min_abs": round(global_min_abs, 6),
            "global_max_abs": round(global_max_abs, 6),
            "global_max_over_min_abs": round(global_max_abs / max(global_min_abs, 1e-12), 4),
            "worst_single_layer_ratio": round(worst_ratio, 4),
            "worst_single_layer_norm": worst_desc,
            "total_negative_gammas_in_layers": total_neg,
            "final_norm_min": final_st["min"],
            "final_norm_max": final_st["max"],
            "final_norm_max_over_min_abs": final_st["max_over_min_abs"],
        },
        "final_norm": final_st,
        "per_layer": per_layer,
    }


def profile_massive_activations(
    model,
    token_ids: torch.Tensor,
    num_seqs: int = 8,
    seq_len: int = 512,
    q610_limit: float = 31.99,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Profile per-layer hidden-state massive activations on real WikiText-2 sequences.

    Returns:
      (stats_dict, peak_metadata) where peak_metadata identifies exact (seq, layer, norm_type, pos, ch, val)
      of the highest-magnitude activation across the model.
    """
    L = len(model.model.layers)
    d = model.config.hidden_size

    # Store per-layer tensors across num_seqs: we accumulate exact stats without huge RAM overhead
    # Shape per layer per norm_type: (num_seqs, seq_len, d) for float32 is 8*512*896*4 = 14.7 MB/layer -> keep only summary arrays!
    # Wait: computing exact p99.9 across 8 seqs needs either sorting per layer after stacking or streaming exact quantiles.
    # For 8 seqs x 512 x 896 = 3.67M floats (~14.7 MB), keeping ONE layer at a time isn't possible if we run forward once,
    # UNLESS we collect stats per-layer in float16/float32? Wait: 30 layers x 2 norms x 8x512x576x4 = 566 MB (fits easily in RAM,
    # or for Qwen 24x2x14.7MB = 705 MB — let's check RAM or better yet: store max_per_ch_tok0, max_per_ch_tok1, exceed_counts,
    # and compute exact p99.9 by keeping abs values in float32 per seq and averaging? No, let's compute exact global p99.9 by
    # running 8 seqs in a loop and storing flattened abs samples or histogram? Actually, storing a 1-million-element or exact per-layer
    # tensor for 24*2 norms is 700 MB — let's check if we have >=8GB RAM, OR even smarter: keep exact topk/per-seq quantiles,
    # OR run a single pass per 4-layer group? No, 700 MB is tiny if VM has 16GB RAM, and we can keep exact per-layer abs in float32
    # for just 1 norm pass OR store exact per-layer stats on CPU with float32 for all 8 seqs: let's keep exact per-seq tensors for
    # all 8 seqs as a list, compute exact quantiles layer-by-layer right after the 8 forward passes, and immediately free!).
    buf_pre: List[List[torch.Tensor]] = [[] for _ in range(L)]
    buf_post: List[List[torch.Tensor]] = [[] for _ in range(L)]
    buf_final: List[torch.Tensor] = []
    v_max_per_layer = [0.0 for _ in range(L)]
    gate_max_per_layer = [0.0 for _ in range(L)]
    up_max_per_layer = [0.0 for _ in range(L)]

    hooks = []
    for li, layer in enumerate(model.model.layers):
        def make_pre_hook(idx, store):
            def fn(mod, inp):
                store[idx].append(inp[0][0].detach().to(torch.float32).clone())
            return fn

        def make_max_hook(idx, arr):
            def fn(mod, inp, out):
                arr[idx] = max(arr[idx], float(out.detach().abs().max().item()))
            return fn

        hooks.append(layer.input_layernorm.register_forward_pre_hook(make_pre_hook(li, buf_pre)))
        hooks.append(layer.post_attention_layernorm.register_forward_pre_hook(make_pre_hook(li, buf_post)))
        hooks.append(layer.self_attn.v_proj.register_forward_hook(make_max_hook(li, v_max_per_layer)))
        hooks.append(layer.mlp.gate_proj.register_forward_hook(make_max_hook(li, gate_max_per_layer)))
        hooks.append(layer.mlp.up_proj.register_forward_hook(make_max_hook(li, up_max_per_layer)))

    def final_hook(mod, inp):
        buf_final.append(inp[0][0].detach().to(torch.float32).clone())
    hooks.append(model.model.norm.register_forward_pre_hook(final_hook))

    with torch.no_grad():
        for s in range(num_seqs):
            chunk = token_ids[s * seq_len : (s + 1) * seq_len].unsqueeze(0)
            _ = model(chunk)

    for hk in hooks:
        hk.remove()

    def summarize_tensor(x_list: List[torch.Tensor]) -> Tuple[Dict[str, Any], Tuple[int, int, int, float]]:
        # Stack: (S, N, d)
        X = torch.stack(x_list, dim=0)
        A = X.abs()
        A_tok0 = A[:, 0, :]       # (S, d)
        A_tok1 = A[:, 1:, :]      # (S, N-1, d)

        max_tok0 = float(A_tok0.max().item())
        max_tok1 = float(A_tok1.max().item())
        max_all = max(max_tok0, max_tok1)

        # Exact peak location (seq, pos, ch)
        flat_idx = int(A.argmax().item())
        S_n, N_n, d_n = A.shape
        pk_s = flat_idx // (N_n * d_n)
        rem = flat_idx % (N_n * d_n)
        pk_pos = rem // d_n
        pk_ch = rem % d_n

        # Exact quantiles via numpy (fast and avoids torch.quantile 2^24 size limit)
        a_np = A.numpy()
        a1_np = A_tok1.numpy()
        p99_all = float(np.quantile(a_np, 0.99))
        p99_9_all = float(np.quantile(a_np, 0.999))
        p99_9_tok1 = float(np.quantile(a1_np, 0.999))

        frac_all = float((A > q610_limit).to(torch.float64).mean().item())
        frac_tok0 = float((A_tok0 > q610_limit).to(torch.float64).mean().item())
        frac_tok1 = float((A_tok1 > q610_limit).to(torch.float64).mean().item())

        ch_max_tok0 = A_tok0.max(dim=0).values  # (d,)
        ch_max_tok1 = A_tok1.amax(dim=(0, 1))   # (d,)
        top5_0 = torch.topk(ch_max_tok0, k=5)
        top5_1 = torch.topk(ch_max_tok1, k=5)

        st = {
            "max_abs_tok0": round(max_tok0, 4),
            "max_abs_tok1_plus": round(max_tok1, 4),
            "max_abs_all": round(max_all, 4),
            "p99_all": round(p99_all, 4),
            "p99_9_all": round(p99_9_all, 4),
            "p99_9_tok1_plus": round(p99_9_tok1, 4),
            "frac_exceed_q610_all": round(frac_all, 8),
            "frac_exceed_q610_tok0": round(frac_tok0, 6),
            "frac_exceed_q610_tok1_plus": round(frac_tok1, 8),
            "top5_outlier_channels_tok0": [
                {"ch": int(c), "max_abs": round(float(v), 4)}
                for c, v in zip(top5_0.indices.tolist(), top5_0.values.tolist())
            ],
            "top5_outlier_channels_tok1_plus": [
                {"ch": int(c), "max_abs": round(float(v), 4)}
                for c, v in zip(top5_1.indices.tolist(), top5_1.values.tolist())
            ],
        }
        return st, (pk_s, pk_pos, pk_ch, max_all)

    per_layer = []
    peak_meta = {"val": -1.0}
    peak_tok0 = {"val": -1.0}
    peak_tok1 = {"val": -1.0}
    total_exceed_pre = 0.0
    total_exceed_post = 0.0
    tok0_channel_freq: Dict[int, int] = {}

    for li in range(L):
        pre_st, pre_pk = summarize_tensor(buf_pre[li])
        post_st, post_pk = summarize_tensor(buf_post[li])
        # Free immediately
        buf_pre[li].clear()
        buf_post[li].clear()

        per_layer.append({
            "layer": li,
            "pre_attn_norm_in": pre_st,
            "post_attn_norm_in": post_st,
            "max_abs_v_proj": round(v_max_per_layer[li], 4),
            "max_abs_mlp_gate": round(gate_max_per_layer[li], 4),
            "max_abs_mlp_up": round(up_max_per_layer[li], 4),
        })

        total_exceed_pre += pre_st["frac_exceed_q610_all"]
        total_exceed_post += post_st["frac_exceed_q610_all"]

        for entry in pre_st["top5_outlier_channels_tok0"][:3]:
            if entry["max_abs"] > q610_limit:
                tok0_channel_freq[entry["ch"]] = tok0_channel_freq.get(entry["ch"], 0) + 1

        for ntype, st, pk in [("input_layernorm", pre_st, pre_pk), ("post_attention_layernorm", post_st, post_pk)]:
            if pk[3] > peak_meta["val"]:
                peak_meta = {
                    "layer": li,
                    "norm_type": ntype,
                    "seq_idx": pk[0],
                    "pos": pk[1],
                    "channel": pk[2],
                    "val": round(pk[3], 4),
                }
            if st["max_abs_tok0"] > peak_tok0["val"]:
                peak_tok0 = {
                    "layer": li,
                    "norm_type": ntype,
                    "channel": st["top5_outlier_channels_tok0"][0]["ch"],
                    "val": st["max_abs_tok0"],
                }
            if st["max_abs_tok1_plus"] > peak_tok1["val"]:
                peak_tok1 = {
                    "layer": li,
                    "norm_type": ntype,
                    "channel": st["top5_outlier_channels_tok1_plus"][0]["ch"],
                    "val": st["max_abs_tok1_plus"],
                }

    final_st, _ = summarize_tensor(buf_final)
    buf_final.clear()

    persistent_tok0_channels = sorted(tok0_channel_freq.items(), key=lambda kv: -kv[1])[:8]
    result = {
        "num_seqs": num_seqs,
        "seq_len": seq_len,
        "q610_limit": q610_limit,
        "summary": {
            "peak_overall": peak_meta,
            "peak_tok0": peak_tok0,
            "peak_tok1_plus": peak_tok1,
            "mean_frac_exceed_q610_pre_attn": round(total_exceed_pre / L, 8),
            "mean_frac_exceed_q610_post_attn": round(total_exceed_post / L, 8),
            "max_abs_v_proj_global": round(max(v_max_per_layer), 4),
            "max_abs_mlp_gate_global": round(max(gate_max_per_layer), 4),
            "max_abs_mlp_up_global": round(max(up_max_per_layer), 4),
            "persistent_tok0_outlier_channels_gt_q610": [
                {"ch": int(ch), "num_layers_in_top3": int(cnt)} for ch, cnt in persistent_tok0_channels
            ],
        },
        "final_norm_in": final_st,
        "per_layer": per_layer,
    }
    return result, peak_meta


def profile_attention_sinks_and_shiftflash(
    model,
    token_ids: torch.Tensor,
    seq_len: int,
    num_seqs: int,
    label: str,
    verify_real_slice_scalar: bool = False,
) -> Dict[str, Any]:
    """Capture exact post-RoPE pre-softmax scores & V across ALL layers/heads and sweep ShiftFlash."""
    global _CAPTURE_CALLBACK
    L = len(model.model.layers)
    H = model.config.num_attention_heads
    tile_bc = 32
    schedules = ["forward", "reverse", "dual_anchor"]
    deltas = [1, 2, 3, 4]
    tau_base = int(math.ceil(math.log2(seq_len)))

    # Accumulators per layer
    sink_acc = [
        {
            "tok0_sum": 0.0,
            "tile0_sum": 0.0,
            "local_sum": 0.0,
            "mid_sum": 0.0,
            "head_tok0_list": [],  # list of (H,) tensors per seq
            "count": 0,
        }
        for _ in range(L)
    ]

    # ShiftFlash metric accumulators: [sched][delta][layer]
    def empty_acc():
        return {
            "tiles_skipped": 0,
            "tiles_total": 0,
            "elems_skipped": 0,
            "elems_total": 0,
            "rescales_sum": 0,
            "num_rows": 0,
            "cos_sum": 0.0,
            "sq_err_sum": 0.0,
            "elem_out_count": 0,
            # Decode regime (last tile: queries [N-32, N-1])
            "dec_tiles_skipped": 0,
            "dec_tiles_total": 0,
            "dec_elems_skipped": 0,
            "dec_elems_total": 0,
            "dec_rescales_sum": 0,
            "dec_num_rows": 0,
            "dec_cos_sum": 0.0,
            "dec_sq_err_sum": 0.0,
            "dec_elem_out_count": 0,
        }

    sf_acc = {
        sc: {d: [empty_acc() for _ in range(L)] for d in deltas}
        for sc in schedules
    }
    scalar_verified = False

    # Precompute index masks for sink anatomy (queries i >= 32, so tile 0 and local tile are disjoint!)
    q_idx = torch.arange(seq_len).unsqueeze(1)  # (N, 1)
    k_idx = torch.arange(seq_len).unsqueeze(0)  # (1, N)
    q_tile_id = q_idx // tile_bc
    k_tile_id = k_idx // tile_bc
    is_local_tile = (k_tile_id == q_tile_id) & (k_idx <= q_idx)
    is_tile0 = (k_tile_id == 0)
    is_mid_tile = (k_tile_id > 0) & (k_tile_id < q_tile_id)
    # Restrict sink anatomy to queries i >= 32 (where tile0 and local_tile are distinct)
    valid_q_slice = slice(tile_bc, seq_len)

    def callback(layer_idx, query, key_kv, value_kv, raw_scores, attn_weights, value_rep, attn_out_fp32):
        nonlocal scalar_verified
        # Flatten batch into head dimension: (B, H, ...) -> (B*H, ...)
        B_cur, H_cur, N_cur, _ = raw_scores.shape
        BH = B_cur * H_cur
        sc = raw_scores.reshape(BH, N_cur, N_cur)
        aw = attn_weights.reshape(BH, N_cur, N_cur)
        v_h = value_rep.reshape(BH, N_cur, -1)
        ref_out = attn_out_fp32.reshape(BH, N_cur, -1)

        # 1. Real Attention Sink Anatomy (queries i >= 32)
        aw_q = aw[:, valid_q_slice, :]  # (B*H, N-32, N)
        tok0_mass = aw_q[:, :, 0]  # (B*H, N-32)
        tile0_mass = aw_q[:, :, :tile_bc].sum(dim=-1)
        local_mass = (aw_q * is_local_tile[valid_q_slice].unsqueeze(0)).sum(dim=-1)
        mid_mass = (aw_q * is_mid_tile[valid_q_slice].unsqueeze(0)).sum(dim=-1)

        sa = sink_acc[layer_idx]
        sa["tok0_sum"] += float(tok0_mass.mean().item()) * B_cur
        sa["tile0_sum"] += float(tile0_mass.mean().item()) * B_cur
        sa["local_sum"] += float(local_mass.mean().item()) * B_cur
        sa["mid_sum"] += float(mid_mass.mean().item()) * B_cur
        # Mean per head across the B_cur sequences
        sa["head_tok0_list"].append(tok0_mass.view(B_cur, H_cur, -1).mean(dim=(0, 2)).cpu())
        sa["count"] += B_cur

        # Optional 100% bit-exact scalar cross-check on real LLM slice (L0, 3 heads, N=128)
        if verify_real_slice_scalar and (not scalar_verified) and layer_idx == 0:
            sub_s = sc[:3, :128, :128]
            sub_v = v_h[:3, :128, :]
            for chk_sched in ("forward", "reverse", "dual_anchor"):
                vec_c = shiftflash_attention_vectorized(sub_s, sub_v, chk_sched, delta=2, return_int_accum=True)
                ref_c = shiftflash_attention_scalar_ref(sub_s, sub_v, chk_sched, delta=2)
                assert torch.equal(vec_c["O_all"], ref_c["O_all"]), f"Real slice O_all mismatch {chk_sched}"
                assert torch.equal(vec_c["l_all"], ref_c["l_all"]), f"Real slice l_all mismatch {chk_sched}"
                assert torch.equal(vec_c["tiles_skipped_q"], ref_c["tiles_skipped_q"])
                assert torch.equal(vec_c["elems_skipped_q"], ref_c["elems_skipped_q"])
                assert torch.equal(vec_c["rescales_q"], ref_c["rescales_q"])
            scalar_verified = True
            print(f"  [{label}] Bit-exact scalar vs vectorized check PASSED on REAL Layer 0 slice (3x128x128)!", flush=True)

        # 2. Pre-quantize once for all 12 (schedule, delta) configs
        u_fx, v_int = quantize_scores_and_v(sc, v_h, f=5, v_frac=10)
        assert int(v_int.abs().max().item()) < (1 << 34)
        preq = (u_fx, v_int.to(torch.float64))

        ref_dec = ref_out[:, -tile_bc:, :]

        for sched in schedules:
            for dlt in deltas:
                out_d = shiftflash_attention_vectorized(
                    sc, v_h, schedule=sched, delta=dlt,
                    tile_bc=tile_bc, f=5, r=6, p=12, o_guard=4, v_frac=10,
                    prequantized=preq,
                )
                sf_out = out_d["out"]  # (B*H, N, d_h)
                acc = sf_acc[sched][dlt][layer_idx]

                acc["tiles_skipped"] += int(out_d["tiles_skipped_q"].sum().item())
                acc["tiles_total"] += int(out_d["tiles_total_q"].sum().item())
                acc["elems_skipped"] += int(out_d["elems_skipped_q"].sum().item())
                acc["elems_total"] += int(out_d["elems_total_q"].sum().item())
                acc["rescales_sum"] += int(out_d["rescales_q"].sum().item())
                acc["num_rows"] += int(BH * seq_len)

                cos = F.cosine_similarity(sf_out.to(torch.float64), ref_out.to(torch.float64), dim=-1, eps=1e-12)
                acc["cos_sum"] += float(cos.sum().item())
                diff = (sf_out - ref_out).to(torch.float64)
                acc["sq_err_sum"] += float((diff * diff).sum().item())
                acc["elem_out_count"] += int(diff.numel())

                # Decode regime: last tile [N-32 : N]
                acc["dec_tiles_skipped"] += int(out_d["tiles_skipped_q"][:, -tile_bc:].sum().item())
                acc["dec_tiles_total"] += int(out_d["tiles_total_q"][:, -tile_bc:].sum().item())
                acc["dec_elems_skipped"] += int(out_d["elems_skipped_q"][:, -tile_bc:].sum().item())
                acc["dec_elems_total"] += int(out_d["elems_total_q"][:, -tile_bc:].sum().item())
                acc["dec_rescales_sum"] += int(out_d["rescales_q"][:, -tile_bc:].sum().item())
                acc["dec_num_rows"] += int(BH * tile_bc)

                sf_dec = sf_out[:, -tile_bc:, :]
                cos_dec = F.cosine_similarity(sf_dec.to(torch.float64), ref_dec.to(torch.float64), dim=-1, eps=1e-12)
                acc["dec_cos_sum"] += float(cos_dec.sum().item())
                diff_dec = (sf_dec - ref_dec).to(torch.float64)
                acc["dec_sq_err_sum"] += float((diff_dec * diff_dec).sum().item())
                acc["dec_elem_out_count"] += int(diff_dec.numel())

        if (layer_idx + 1) % 6 == 0 or (layer_idx + 1) == L:
            print(f"  [{label}] Layer {layer_idx+1}/{L} done ({time.time()-t0:.1f}s elapsed)", flush=True)

    orig_impl = model.config._attn_implementation
    model.config._attn_implementation = "shiftflash_capture"
    _CAPTURE_CALLBACK = callback

    t0 = time.time()
    try:
        with torch.no_grad():
            batch = token_ids[: num_seqs * seq_len].view(num_seqs, seq_len)
            _ = model(batch)
    finally:
        _CAPTURE_CALLBACK = None
        model.config._attn_implementation = orig_impl

    elapsed = time.time() - t0
    print(f"  [{label}] Completed all {L} layers x {num_seqs} seqs (N={seq_len}) in {elapsed:.1f}s", flush=True)

    # Format sink anatomy
    sink_per_layer = []
    all_head_tok0 = []
    for li in range(L):
        sa = sink_acc[li]
        c = sa["count"]
        head_avg = torch.stack(sa["head_tok0_list"], dim=0).mean(dim=0)  # (H,)
        all_head_tok0.append(head_avg)
        sink_per_layer.append({
            "layer": li,
            "mean_attn_tok0": round(sa["tok0_sum"] / c, 5),
            "mean_attn_tile0": round(sa["tile0_sum"] / c, 5),
            "mean_attn_local_tile": round(sa["local_sum"] / c, 5),
            "mean_attn_middle_tiles": round(sa["mid_sum"] / c, 5),
            "max_head_attn_tok0": round(float(head_avg.max().item()), 5),
            "frac_heads_sink_gt_25pct": round(float((head_avg > 0.25).float().mean().item()), 4),
            "frac_heads_sink_gt_50pct": round(float((head_avg > 0.50).float().mean().item()), 4),
        })
    all_head_t = torch.cat(all_head_tok0, dim=0)
    sink_global = {
        "mean_attn_tok0": round(float(np.mean([x["mean_attn_tok0"] for x in sink_per_layer])), 5),
        "mean_attn_tile0": round(float(np.mean([x["mean_attn_tile0"] for x in sink_per_layer])), 5),
        "mean_attn_local_tile": round(float(np.mean([x["mean_attn_local_tile"] for x in sink_per_layer])), 5),
        "mean_attn_middle_tiles": round(float(np.mean([x["mean_attn_middle_tiles"] for x in sink_per_layer])), 5),
        "frac_heads_sink_gt_25pct": round(float((all_head_t > 0.25).float().mean().item()), 4),
        "frac_heads_sink_gt_50pct": round(float((all_head_t > 0.50).float().mean().item()), 4),
    }

    def finalize_acc(a: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "tile_v_skip_pct": round(100.0 * a["tiles_skipped"] / max(a["tiles_total"], 1), 4),
            "elem_pv_skip_pct": round(100.0 * a["elems_skipped"] / max(a["elems_total"], 1), 4),
            "avg_rescales": round(a["rescales_sum"] / max(a["num_rows"], 1), 4),
            "output_cosine_sim": round(a["cos_sum"] / max(a["num_rows"], 1), 6),
            "output_rmse": round(math.sqrt(a["sq_err_sum"] / max(a["elem_out_count"], 1)), 6),
            "decode_tile_v_skip_pct": round(100.0 * a["dec_tiles_skipped"] / max(a["dec_tiles_total"], 1), 4),
            "decode_elem_pv_skip_pct": round(100.0 * a["dec_elems_skipped"] / max(a["dec_elems_total"], 1), 4),
            "decode_avg_rescales": round(a["dec_rescales_sum"] / max(a["dec_num_rows"], 1), 4),
            "decode_output_cosine_sim": round(a["dec_cos_sum"] / max(a["dec_num_rows"], 1), 6),
            "decode_output_rmse": round(math.sqrt(a["dec_sq_err_sum"] / max(a["dec_elem_out_count"], 1)), 6),
        }

    sweep_global: Dict[str, Any] = {}
    sweep_per_layer: Dict[str, Any] = {}

    for sched in schedules:
        sweep_global[sched] = {}
        sweep_per_layer[sched] = {}
        for dlt in deltas:
            d_key = f"delta_{dlt}"
            per_l_res = []
            tot = empty_acc()
            for li in range(L):
                a = sf_acc[sched][dlt][li]
                row_m = finalize_acc(a)
                row_m["layer"] = li
                per_l_res.append(row_m)
                for k in tot:
                    tot[k] += a[k]
            g_m = finalize_acc(tot)
            g_m["tau"] = tau_base + dlt
            sweep_global[sched][d_key] = g_m
            sweep_per_layer[sched][d_key] = per_l_res

    return {
        "seq_len": seq_len,
        "num_seqs": num_seqs,
        "tile_bc": tile_bc,
        "hw_params": {"tile_bc": 32, "f": 5, "r": 6, "p": 12, "o_guard": 4, "v_frac": 10},
        "elapsed_sec": round(elapsed, 2),
        "bit_exact_real_slice_verified": scalar_verified,
        "attention_sink_anatomy": {
            "note": "Measured on queries i >= 32 so Tile 0 (0..31) and Local Tile are strictly disjoint.",
            "global": sink_global,
            "per_layer": sink_per_layer,
        },
        "shiftflash_global": sweep_global,
        "shiftflash_per_layer": sweep_per_layer,
    }


def export_smollm2_real_vectors(
    model,
    token_ids: torch.Tensor,
    peak_meta: Dict[str, Any],
    gamma_stats: Dict[str, Any],
    attn_stats_512: Dict[str, Any],
    out_path: Path,
) -> Dict[str, Any]:
    """Export compact (<500 KB) real SmolLM2-135M hardware verification vectors for Verilator RTL."""
    global _CAPTURE_CALLBACK

    # 1. Pick 4 diverse RMSNorm vectors (including THE peak massive-activation token!)
    pk_layer = peak_meta["layer"]
    pk_norm = peak_meta["norm_type"]
    pk_seq = peak_meta["seq_idx"]
    pk_pos = peak_meta["pos"]

    # Widest gamma ratio layer
    worst_norm_str = gamma_stats["summary"]["worst_single_layer_norm"]  # e.g. "L28.post_attention_layernorm"
    w_l_str, w_ntype = worst_norm_str.split(".")
    w_layer = int(w_l_str[1:])

    # Capture needed RMSNorm inputs from pk_seq and seq 0
    rmsnorm_specs = [
        {"name": "massive_activation_peak", "seq_idx": pk_seq, "layer": pk_layer, "norm_type": pk_norm, "pos": pk_pos},
        {"name": "same_layer_mid_token", "seq_idx": pk_seq, "layer": pk_layer, "norm_type": pk_norm, "pos": 128},
        {"name": "early_layer_normal", "seq_idx": 0, "layer": 1, "norm_type": "input_layernorm", "pos": 64},
        {"name": "widest_gamma_layer", "seq_idx": 0, "layer": w_layer, "norm_type": w_ntype, "pos": 200},
    ]

    captured_rms: Dict[int, Dict[str, Any]] = {}
    needed_seqs = sorted(set(sp["seq_idx"] for sp in rmsnorm_specs))

    # Also capture 4 SwiGLU (gate, up) vectors from seq 0 at 4 diverse layers
    swiglu_specs = [
        {"name": "swiglu_L0_pos64", "layer": 0, "pos": 64},
        {"name": "swiglu_peakL_tok0", "layer": pk_layer, "pos": 0},
        {"name": "swiglu_L18_pos128", "layer": 18, "pos": 128},
        {"name": "swiglu_L29_pos255", "layer": 29, "pos": 255},
    ]
    captured_swiglu: Dict[str, Dict[str, Any]] = {}

    for seq_i in needed_seqs:
        hooks = []
        for idx, sp in enumerate(rmsnorm_specs):
            if sp["seq_idx"] != seq_i:
                continue
            layer_mod = model.model.layers[sp["layer"]]
            norm_mod = getattr(layer_mod, sp["norm_type"])
            def make_rms_hook(spec_idx, pos, nmod):
                def fn(mod, inp):
                    x_vec = inp[0][0, pos].detach().to(torch.float32).clone()
                    g_vec = nmod.weight.detach().to(torch.float32).clone()
                    eps = float(getattr(nmod, "variance_epsilon", 1e-5))
                    rms = torch.sqrt(x_vec.to(torch.float64).pow(2).mean() + eps)
                    y_ref = (x_vec.to(torch.float64) / rms) * g_vec.to(torch.float64)
                    captured_rms[spec_idx] = {
                        "x": [round(float(v), 4) for v in x_vec.tolist()],
                        "gamma": [round(float(v), 4) for v in g_vec.tolist()],
                        "y_ref": [round(float(v), 4) for v in y_ref.tolist()],
                        "eps": eps,
                        "max_abs_x": round(float(x_vec.abs().max().item()), 5),
                        "rms_fp64": round(float(rms.item()), 6),
                    }
                return fn
            hooks.append(norm_mod.register_forward_pre_hook(make_rms_hook(idx, sp["pos"], norm_mod)))

        if seq_i == 0:
            temp_gu: Dict[int, Dict[str, torch.Tensor]] = {}
            for sp in swiglu_specs:
                li = sp["layer"]
                pos = sp["pos"]
                temp_gu[li] = {}
                def make_g_hook(l_idx, p_idx):
                    def fn(mod, inp, out):
                        temp_gu[l_idx]["gate"] = out[0, p_idx].detach().to(torch.float32).clone()
                    return fn
                def make_u_hook(l_idx, p_idx):
                    def fn(mod, inp, out):
                        temp_gu[l_idx]["up"] = out[0, p_idx].detach().to(torch.float32).clone()
                    return fn
                hooks.append(model.model.layers[li].mlp.gate_proj.register_forward_hook(make_g_hook(li, pos)))
                hooks.append(model.model.layers[li].mlp.up_proj.register_forward_hook(make_u_hook(li, pos)))

        with torch.no_grad():
            chunk = token_ids[seq_i * 512 : (seq_i + 1) * 512].unsqueeze(0)
            _ = model(chunk)

        for hk in hooks:
            hk.remove()

        if seq_i == 0:
            for sp in swiglu_specs:
                li = sp["layer"]
                g = temp_gu[li]["gate"]
                u = temp_gu[li]["up"]
                y_ref = F.silu(g.to(torch.float64)) * u.to(torch.float64)
                captured_swiglu[sp["name"]] = {
                    "name": sp["name"],
                    "layer": li,
                    "pos": sp["pos"],
                    "d_ff": int(g.numel()),
                    "max_abs_gate": round(float(g.abs().max().item()), 4),
                    "max_abs_up": round(float(u.abs().max().item()), 4),
                    "gate_q610": [int(round(float(v) * 1024.0)) for v in g.tolist()],
                    "up_q610": [int(round(float(v) * 1024.0)) for v in u.tolist()],
                    "ref_out_q610": [int(round(float(v) * 1024.0)) for v in y_ref.tolist()],
                }

    rmsnorm_vectors = []
    for idx, sp in enumerate(rmsnorm_specs):
        rec = dict(sp)
        rec.update(captured_rms[idx])
        rmsnorm_vectors.append(rec)

    # 2. Capture 4 real (Q, K, V) attention rows (N=256, d_h=64) using 2 layers x 1 KV-head x 2 query heads (GQA 3:1!)
    # Pick 1 high-sink layer and 1 lower-sink/local layer from attn_stats_512
    per_l_sink = attn_stats_512["attention_sink_anatomy"]["per_layer"]
    high_sink_layer = max(per_l_sink, key=lambda r: r["mean_attn_tok0"])["layer"]
    # Pick a distinct layer with lower tok0 mass (e.g. local/mixed)
    low_sink_layer = min([r for r in per_l_sink if r["layer"] != high_sink_layer], key=lambda r: r["mean_attn_tok0"])["layer"]
    target_layers = {high_sink_layer, low_sink_layer}

    captured_attn: Dict[int, Dict[str, torch.Tensor]] = {}

    def attn_cap_cb(layer_idx, query, key_kv, value_kv, raw_scores, attn_weights, value_rep, attn_out_fp32):
        if layer_idx in target_layers:
            captured_attn[layer_idx] = {
                "query": query[0].cpu(),           # (H=9, 256, 64)
                "key_kv": key_kv[0].cpu(),         # (HKV=3, 256, 64)
                "value_kv": value_kv[0].cpu(),     # (HKV=3, 256, 64)
                "raw_scores": raw_scores[0].cpu(), # (H=9, 256, 256)
                "out_fp32": attn_out_fp32[0].cpu(),# (H=9, 256, 64)
                "value_rep": value_rep[0].cpu(),   # (H=9, 256, 64)
            }

    orig_impl = model.config._attn_implementation
    model.config._attn_implementation = "shiftflash_capture"
    _CAPTURE_CALLBACK = attn_cap_cb
    try:
        with torch.no_grad():
            chunk_256 = token_ids[:256].unsqueeze(0)
            _ = model(chunk_256)
    finally:
        _CAPTURE_CALLBACK = None
        model.config._attn_implementation = orig_impl

    kv_banks = []
    attention_rows = []
    # For each of the 2 layers, pick KV head 0 -> shares with query heads 0 and 1 (2 layers x 2 query heads = 4 real rows!)
    for bank_idx, (tag, li) in enumerate([("high_sink_layer", high_sink_layer), ("low_sink_layer", low_sink_layer)]):
        cap = captured_attn[li]
        K_mat = cap["key_kv"][0]    # (256, 64)
        V_mat = cap["value_kv"][0]  # (256, 64)
        k_max = float(K_mat.abs().max().item())
        v_max = float(V_mat.abs().max().item())
        # Use Q8.8 (scale=256) so 65,536 real KV entries fit compactly (<250 KB) with 0.002 quantization error
        kv_scale = 256.0
        kv_banks.append({
            "bank_idx": bank_idx,
            "tag": tag,
            "layer": li,
            "kv_head": 0,
            "N": 256,
            "d_h": 64,
            "fixed_scale": kv_scale,
            "max_abs_K": round(k_max, 4),
            "max_abs_V": round(v_max, 4),
            "K_int": [[int(round(float(val) * kv_scale)) for val in row] for row in K_mat.tolist()],
            "V_int": [[int(round(float(val) * kv_scale)) for val in row] for row in V_mat.tolist()],
        })

        # Run ShiftFlash Dual-Anchor delta=2 on this layer's 256x256 scores to provide golden RTL output
        sf_d2 = shiftflash_attention_vectorized(
            cap["raw_scores"][:2], cap["value_rep"][:2], schedule="dual_anchor", delta=2
        )
        for qh in (0, 1):
            q_row = cap["query"][qh, 255]        # (64,)
            scores_row = cap["raw_scores"][qh, 255]  # (256,)
            out_fp = cap["out_fp32"][qh, 255]    # (64,)
            out_sf = sf_d2["out"][qh, 255]       # (64,)
            cos = float(F.cosine_similarity(out_sf.unsqueeze(0), out_fp.unsqueeze(0), dim=-1).item())
            attention_rows.append({
                "name": f"{tag}_L{li}_H{qh}_pos255",
                "layer": li,
                "query_head": qh,
                "kv_bank_idx": bank_idx,
                "query_pos": 255,
                "N": 256,
                "d_h": 64,
                "q_fp32_r4": [round(float(v), 4) for v in q_row.tolist()],
                "scores_fp32_r4": [round(float(v), 4) for v in scores_row.tolist()],
                "ref_out_fp32_r4": [round(float(v), 4) for v in out_fp.tolist()],
                "shiftflash_dual_anchor_d2_out_r4": [round(float(v), 4) for v in out_sf.tolist()],
                "shiftflash_dual_anchor_d2_tiles_skipped": int(sf_d2["tiles_skipped_q"][qh, 255].item()),
                "shiftflash_dual_anchor_d2_tiles_total": int(sf_d2["tiles_total_q"][qh, 255].item()),
                "shiftflash_dual_anchor_d2_rescales": int(sf_d2["rescales_q"][qh, 255].item()),
                "shiftflash_dual_anchor_d2_cos_sim": round(cos, 6),
            })

    payload = {
        "model": "HuggingFaceTB/SmolLM2-135M",
        "dataset": "Salesforce/wikitext (wikitext-2-raw-v1, test)",
        "format_notes": {
            "rmsnorm_vectors": "4 real (x, gamma, y_ref) vectors (d=576) in FP32 rounded to 4 decimals; vector 0 is the exact global peak massive-activation token.",
            "attention_rows": "4 real decode attention rows (query_pos=255, N=256, d_h=64) sharing 2 real GQA KV banks (K_int/V_int in Q8.8, divide by 256.0).",
            "swiglu_vectors": "4 real SwiGLU (gate_q610, up_q610, ref_out_q610) vectors (d_ff=1536, divide by 1024.0).",
        },
        "rmsnorm_vectors": rmsnorm_vectors,
        "attention_kv_banks": kv_banks,
        "attention_rows": attention_rows,
        "swiglu_vectors": list(captured_swiglu.values()),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    json_str = json.dumps(payload, separators=(",", ":"))
    out_path.write_text(json_str, encoding="utf-8")
    size_bytes = out_path.stat().st_size
    print(f"  [Vectors] Wrote {out_path} ({size_bytes / 1024:.1f} KB)", flush=True)
    assert size_bytes < 500_000, f"Real vector file exceeded 500 KB: {size_bytes} bytes!"
    return {
        "path": str(out_path.relative_to(REPO_ROOT)),
        "size_bytes": size_bytes,
        "size_kb": round(size_bytes / 1024.0, 2),
        "num_rmsnorm_vectors": len(rmsnorm_vectors),
        "num_attention_rows": len(attention_rows),
        "num_kv_banks": len(kv_banks),
        "num_swiglu_vectors": len(captured_swiglu),
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["all", "smollm2_135m", "qwen2_5_0_5b"], default="all")
    parser.add_argument("--stage", choices=["all", "ppl", "stats_512_vec", "attn_1024"], default="all")
    args = parser.parse_args()

    t_start = time.time()
    print(f"=== Phase 2: ShiftFlash-Former Real Pretrained LLM Profiling (model={args.model}, stage={args.stage}) ===", flush=True)
    verify_bit_exactness()
    print("Self-test: shiftflash_sim synthetic bit-exactness PASS.", flush=True)

    out_json = REPO_ROOT / "research_eval" / "real_llm_profile.json"
    if out_json.exists() and (args.model != "all" or args.stage != "all"):
        results = json.loads(out_json.read_text(encoding="utf-8"))
    else:
        results = {
            "metadata": {
                "dataset": "Salesforce/wikitext",
                "dataset_config": "wikitext-2-raw-v1",
                "split": "test",
                "torch_version": torch.__version__,
                "num_threads": torch.get_num_threads(),
                "shiftflash_hw_params": {"tile_bc": 32, "f": 5, "r": 6, "p": 12, "o_guard": 4, "v_frac": 10},
            },
            "models": {},
        }

    def save_checkpoint() -> None:
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"  [Checkpoint] Saved {out_json}", flush=True)

    model_specs = [
        {
            "key": "smollm2_135m",
            "hf_id": "HuggingFaceTB/SmolLM2-135M",
            "ppl_chunks": 128,
            "ppl_sub_chunks": 64,
            "attn_seqs_512": 4,
            "attn_seqs_1024": 2,
            "export_vectors": True,
        },
        {
            "key": "qwen2_5_0_5b",
            "hf_id": "Qwen/Qwen2.5-0.5B",
            "ppl_chunks": 64,
            "ppl_sub_chunks": 32,
            "attn_seqs_512": 4,
            "attn_seqs_1024": 0,
            "export_vectors": False,
        },
    ]

    for spec in model_specs:
        key = spec["key"]
        if args.model != "all" and key != args.model:
            continue
        hf_id = spec["hf_id"]
        print(f"\n==================== {hf_id} ====================", flush=True)
        tok = AutoTokenizer.from_pretrained(hf_id, cache_dir=CACHE_DIR)
        model = AutoModelForCausalLM.from_pretrained(hf_id, cache_dir=CACHE_DIR, dtype=torch.float32)
        model.eval()
        ids = load_wikitext2_tokens(tok)
        cfg = model.config

        arch = {
            "hf_id": hf_id,
            "num_layers": int(cfg.num_hidden_layers),
            "hidden_size": int(cfg.hidden_size),
            "num_attention_heads": int(cfg.num_attention_heads),
            "num_key_value_heads": int(cfg.num_key_value_heads),
            "head_dim": int(cfg.hidden_size // cfg.num_attention_heads),
            "intermediate_size": int(cfg.intermediate_size),
            "vocab_size": int(cfg.vocab_size),
            "rms_norm_eps": float(getattr(cfg, "rms_norm_eps", 1e-5)),
            "bos_token_id": tok.bos_token_id,
            "eos_token_id": tok.eos_token_id,
            "wikitext2_test_total_tokens": int(ids.numel()),
        }
        print(f"Loaded {hf_id}: {arch}", flush=True)

        model_entry = results["models"].setdefault(key, {})
        model_entry["architecture"] = arch

        # Stage: ppl
        if args.stage in ("all", "ppl"):
            print(f"\n[a] Evaluating Baseline FP32 WikiText-2 PPL ({spec['ppl_chunks']} chunks x 512)...", flush=True)
            model_entry["baseline_fp32_ppl"] = eval_fp32_ppl(
                model, ids, seq_len=512,
                num_chunks=spec["ppl_chunks"],
                sub_report_chunks=spec["ppl_sub_chunks"],
                warmup_chunks=4,
                label=key,
            )
            save_checkpoint()

        # Stage: stats_512_vec
        if args.stage in ("all", "stats_512_vec"):
            print(f"\n[b] Profiling Real RMSNorm Gamma Statistics across all {arch['num_layers']} layers...", flush=True)
            gamma_res = profile_rmsnorm_gammas(model)
            print(f"  Gamma summary: {gamma_res['summary']}", flush=True)
            model_entry["rmsnorm_gamma_stats"] = gamma_res

            print(f"\n[c] Profiling Real Massive Activations (8 seqs x 512)...", flush=True)
            act_res, peak_meta = profile_massive_activations(model, ids, num_seqs=8, seq_len=512, q610_limit=31.99)
            print(f"  Activation summary: {act_res['summary']}", flush=True)
            model_entry["massive_activation_profile"] = act_res
            save_checkpoint()

            print(f"\n[d] Profiling Real Attention Sinks & Bit-Exact ShiftFlash V-Skip (N=512, {spec['attn_seqs_512']} seqs)...", flush=True)
            attn_512 = profile_attention_sinks_and_shiftflash(
                model, ids, seq_len=512, num_seqs=spec["attn_seqs_512"],
                label=f"{key}_512",
                verify_real_slice_scalar=(key == "smollm2_135m"),
            )
            print(f"  Sink anatomy N=512 global: {attn_512['attention_sink_anatomy']['global']}", flush=True)
            for sched in ("forward", "reverse", "dual_anchor"):
                m = attn_512["shiftflash_global"][sched]["delta_2"]
                print(
                    f"  N=512 {sched:11s} d=2: tile_skip={m['tile_v_skip_pct']:5.2f}% "
                    f"(dec={m['decode_tile_v_skip_pct']:5.2f}%), elem_skip={m['elem_pv_skip_pct']:5.2f}%, "
                    f"rescales={m['avg_rescales']:.3f} (dec={m['decode_avg_rescales']:.3f}), "
                    f"cos={m['output_cosine_sim']:.6f}, rmse={m['output_rmse']:.5f}",
                    flush=True,
                )
            model_entry["attention_shiftflash_512"] = attn_512

            if spec["export_vectors"]:
                print(f"\n[e] Exporting Real SmolLM2-135M Hardware Verification Vectors...", flush=True)
                vec_path = REPO_ROOT / "research_eval" / "real_vectors" / "smollm2_real_vectors.json"
                model_entry["exported_real_vectors"] = export_smollm2_real_vectors(
                    model, ids, peak_meta, gamma_res, attn_512, vec_path
                )
            save_checkpoint()

        # Stage: attn_1024
        if args.stage in ("all", "attn_1024") and spec["attn_seqs_1024"] > 0:
            print(f"\n[d2] Profiling Real Attention Sinks & Bit-Exact ShiftFlash V-Skip (N=1024, {spec['attn_seqs_1024']} seqs)...", flush=True)
            attn_1024 = profile_attention_sinks_and_shiftflash(
                model, ids, seq_len=1024, num_seqs=spec["attn_seqs_1024"],
                label=f"{key}_1024",
                verify_real_slice_scalar=False,
            )
            print(f"  Sink anatomy N=1024 global: {attn_1024['attention_sink_anatomy']['global']}", flush=True)
            for sched in ("forward", "reverse", "dual_anchor"):
                m = attn_1024["shiftflash_global"][sched]["delta_2"]
                print(
                    f"  N=1024 {sched:11s} d=2: tile_skip={m['tile_v_skip_pct']:5.2f}% "
                    f"(dec={m['decode_tile_v_skip_pct']:5.2f}%), elem_skip={m['elem_pv_skip_pct']:5.2f}%, "
                    f"rescales={m['avg_rescales']:.3f} (dec={m['decode_avg_rescales']:.3f}), "
                    f"cos={m['output_cosine_sim']:.6f}, rmse={m['output_rmse']:.5f}",
                    flush=True,
                )
            model_entry["attention_shiftflash_1024"] = attn_1024
            save_checkpoint()

        del model

    results["metadata"]["last_run_wall_clock_sec"] = round(time.time() - t_start, 2)
    save_checkpoint()
    print(f"\n=== STAGE DONE in {results['metadata']['last_run_wall_clock_sec']:.1f}s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
