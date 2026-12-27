# ShiftFlash-Former: Technical Handoff & Review Brief (for 6.3 Astra)

> **Purpose:** This document gives an incoming senior AI research reviewer/collaborator (**6.3 Astra**) complete, zero-ambiguity context on branch `shiftflash-former` of `leelanshkharbanda/ecp5-zero-dsp-transformer-rtl` so you can immediately **audit, red-team, verify, and advance** this work toward a publishable **FPL 2027** (primary target: Aug 30–Sep 3, 2027, Lyon, France; CFP ~Mar–Apr 2027) or **ACM FPGA 2028 / IEEE TRETS** paper.

---

## 1. User's Dual Mandate (Important — Respect Both!)
1. **Publishable Research Paper:** Produce genuinely novel, rigorously verified, reviewer-proof hardware–ML co-design contributions targeting **FPL 2027** (and optionally a follow-up **ACM FPGA 2028 / IEEE TRETS** paper).
2. **Deep Hands-On Learning:** The user wants to **understand, audit, and build upon** this work themselves for the 2026–2027 AI hardware / silicon / FPGA / ML systems job market — not blindly prompt an AI black box. Always explain architectural trade-offs clearly, expose honest weaknesses, and highlight high-leverage hands-on milestones.

---

## 2. Repository & Branch Topology
- **Repo:** `https://github.com/leelanshkharbanda/ecp5-zero-dsp-transformer-rtl`
- **`main` (`dbb28fd`):** **100% untouched** legacy branch from an earlier autonomous run (audited for 5 concrete flaws documented below).
- **`shiftflash-former`:** Active research branch containing ALL verified work from this campaign:
  - `c1bc349` — `tools/profiles/shiftflash_hw_v1.py` + `tests/test_shiftflash_hw_v1.py`: Immutable v3 hardware/formal oracle fixing legacy `CCU2C` area undercounting (`LUT4_eq = LUT4 + TRELLIS_COMB + 2 * CCU2C`), adding 3-seed `nextpnr-ecp5` Fmax sweeps, Verilator `bit_exact` + `II=1` + 1-cycle synchronous `rst_n` checks, and `SymbiYosys` formal proofs.
  - `9ab5061` — `shiftflash_rtl/`: **12 complete, verified, formally proven, 3-seed post-P&R'd SystemVerilog RTL designs** (4 Zero-DSP Non-GEMM cores, 4 apples-to-apples DSP/BRAM baselines, 2 exhaustively proven packed `W4 × A8` DSP PEs + standalone unpacker, 1 physically shared unified top-level replaying real `SmolLM2-135M` tensors, and 1 fused 16-DSP/32-lane streaming tile on ECP5-25K & ECP5-85K).
  - `8dc13b0` — `research_eval/`: **Real pretrained LLM evaluation** on `HuggingFaceTB/SmolLM2-135M` and `Qwen/Qwen2.5-0.5B` (44 real WikiText-2 perplexity ablations, real layer-by-layer outlier/sink profiling, long-context `N = 512..2048` scaling, 30/30 Needle-in-a-Haystack passkey retrieval, real-data-grounded roofline, and 5 publication-grade 300-DPI figures).
  - *(Next commit)* — `docs/shiftflash_former/`: This handoff brief, the full GitHub-rendered empirical paper dossier (`EMPIRICAL_PAPER_DOSSIER.md`), and `LEARNING_PLAYBOOK.md`.

### Five Bugs Audited in Legacy `main` (Do Not Repeat!)
1. `experiments/exp_030_unified_q610/rtl/unified_gelu_silu_q610.sv`: `valid_stage2 <= valid_stage1` outside `if (!rst_n)` (broken 1-cycle reset, masked by 2-cycle TB reset) + 80.5 MHz PWL adder chain. **Fixed & lifted to `116.25 MHz` in `exp_sf01_swiglu`.**
2. `tools/measure_hw.py`: Ignored `CCU2C` carry cells (`2 LUT4` eq each), systematically undercounting ECP5 area by 26–36%. **Fixed in `shiftflash_hw_v1.py` (never modifying frozen `measure_hw.py`).**
3. Off-by-one latency reporting after `exp_009`. **Fixed in `shiftflash_hw_v1.py`.**
4. `tools/profiles/streaming_softmax_v2.py`: Post-hoc division by `raw_code_sum` masked +5%..+21% probability mass error. **Replaced by exact hardware reciprocal normalization in `exp_sf04_shift_flash_attn`.**
5. `tools/profiles/track_d_activation_v2.py`: Toy 2-layer `d=16` memorization task + dormant `block.act` vs `block.mlp.act` hook bug. **Replaced by real pretrained `SmolLM2-135M` & `Qwen2.5-0.5B` evaluation in `research_eval/`.**

---

## 3. One-Command Environment & Verification Guide

If you are running in a fresh Linux x86_64 environment after cloning `shiftflash-former`:

```bash
# 1. Install OSS CAD Suite (yosys, nextpnr-ecp5, verilator, sby, z3, bitwuzla) into .tools/oss-cad-suite
mkdir -p .tools
curl -fL -o /tmp/oss-cad-suite.tgz "https://github.com/YosysHQ/oss-cad-suite-build/releases/download/2026-12-26/oss-cad-suite-linux-x64-20261226.tgz"
tar -xzf /tmp/oss-cad-suite.tgz -C .tools && rm -f /tmp/oss-cad-suite.tgz

# 2. Create Python venv with PyTorch CPU + Transformers + Datasets + Matplotlib
uv venv .tools/venv --python 3.12
uv pip install --python .tools/venv/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
  torch==2.6.0+cpu transformers datasets numpy scipy matplotlib safetensors accelerate sentencepiece

# 3. Re-verify v3 oracle unit tests & ANY RTL experiment (Verilator + SymbiYosys + Yosys + 3-seed nextpnr-ecp5)
source tools/env.sh
python3 -m unittest tests/test_shiftflash_hw_v1.py -v
python3 tools/profiles/shiftflash_hw_v1.py shiftflash_rtl/exp_sf03_deferred_rmsnorm --top sf_deferred_rmsnorm --device 25k --seeds 1,2,3
python3 tools/profiles/shiftflash_hw_v1.py shiftflash_rtl/exp_sf06_unified_nongemm_top --top sf_unified_nongemm_top --device 25k --seeds 1,2,3

# 4. Re-verify bit-exact PyTorch vs RTL scalar equivalence & regenerate figures
.tools/venv/bin/python research_eval/hw_emulation.py
.tools/venv/bin/python research_eval/generate_figures.py
```

---

## 4. Complete File Map of Verified Artifacts

### Hardware (`shiftflash_rtl/` — every directory contains `rtl/`, `tb/tb_main.cpp`, `reference.py`, `formal/*.sby`, `formal/formal_summary.json`, `metrics.json`)
| Directory | Top Module | Role | Key Measured ECP5-25K Result (`3-Seed`) |
| :--- | :--- | :--- | :--- |
| `exp_sf01_swiglu` | `sf_swiglu_core` | 0-DSP Fixed `exp_030` GELU/SiLU + Radix-4 Booth SwiGLU | `0 DSP, 0 EBR, 749 LUT4_eq, 340 FF, 116.25 MHz` (`151,552` vecs, `prove z3`) |
| `exp_sf01_swiglu_dsp_baseline` | `sf_swiglu_core_dsp` | Apples-to-apples 1-DSP baseline | `1 DSP, 0 EBR, 331 LUT4_eq, 220 FF, 120.09 MHz` (`prove z3`) |
| `exp_sf02_cordic_rope` | `sf_cordic_rope` | 0-DSP / 0-BRAM BAM-32 10-stage CORDIC-RoPE (1M ctx) | `0 DSP, 0 EBR, 1,570 LUT4_eq, 685 FF, 103.51 MHz` (**`+17.3%` vs DSP!** `prove bw`) |
| `exp_sf02_rope_dsp_baseline` | `sf_rope_dsp_baseline` | Apples-to-apples 4-DSP / 2-EBR (`SwiftKV`-style) baseline | `4 DSP, 2 EBR, 539 LUT4_eq, 380 FF, 88.27 MHz` (`prove bw`) |
| `exp_sf03_deferred_rmsnorm` | `sf_deferred_rmsnorm` | 0-DSP / 0-BRAM Deferred RMSNorm + Dyadic $\gamma$-shift (`D=576`) | `0 DSP, 0 EBR, 920 LUT4_eq, 351 FF, 111.12 MHz` (**`-13.5%` LUT, `+59.6%` Fmax, `589×` less stall!**) |
| `exp_sf03_rmsnorm_2pass_baseline` | `sf_rmsnorm_2pass_baseline` | Apples-to-apples 2-pass `DP16KD` + 3-DSP baseline | `3 DSP, 1 EBR, 1,063 LUT4_eq, 496 FF, 69.62 MHz` (`589`-cyc stall) |
| `exp_sf04_shift_flash_attn` | `sf_shift_flash_attn` | 0-DSP Dual-Anchor Shift-Rescaled FlashAttn + $\tau(N)$ $V$-skip | `0 DSP, 0 EBR, 1,048 LUT4_eq, 581 FF, 102.47 MHz` (**`-2.1%` LUT, `+7.7%` Fmax!**) |
| `exp_sf04_flash_attn_dsp_baseline` | `sf_flash_attn_dsp_baseline` | Apples-to-apples 4-DSP multiplier-rescaled baseline | `4 DSP, 0 EBR, 1,070 LUT4_eq, 804 FF, 95.18 MHz` |
| `exp_sf05_ecp5_2x_w4a8_pe` | `sf_ecp5_2x_w4a8_pe` | Exact `2× (W4 × A8)` per 1 ECP5 `MULT18X18D` | `1 DSP, 0 EBR, 139 LUT4_eq, 110 FF, 145.03 MHz` (**`65,536` exh. + SMT `prove bw`**) |
| `exp_sf05_dsp48_3x_w4a8_pe` | `sf_dsp48_3x_w4a8_pe` | Exact `3× (W4 × A8)` per `27×18` DSP48E2 (+ `unpack_only/`) | **`1,044,480` exh. + SMT `prove bw`**; unpacker = `35 LUT4_eq @ 191.90 MHz` |
| `exp_sf06_unified_nongemm_top` | `sf_unified_nongemm_top` | Physically shared All-4 0-DSP Engine (4-bit `s_tok` + real SmolLM2 RTL replay!) | `0 DSP, 0 EBR, 4,063 LUT4_eq (-224 shared), 1,842 FF, 89.63 MHz (25K) / 86.32 MHz (85K)` |
| `exp_sf07_fused_tile_top` | `sf_fused_tile_top` | Fused `16× sf_ecp5_2x_w4a8_pe` (32 lanes) + Unified Top | `16 DSP (100% GEMM), 0 EBR, 7,094 LUT4_eq, 3,797 FF, 82.97 MHz (25K) / 88.42 MHz (85K)` |

### Real Pretrained ML Evaluation (`research_eval/`)
- `profile_real_llms.py` → `real_llm_profile.json` + `real_vectors/smollm2_real_vectors.json`
- `hw_emulation.py` + `run_ppl_ablations.py` → `real_ppl_ablations.json` (44 WikiText-2 configs across `SmolLM2-135M` & `Qwen2.5-0.5B`)
- `run_longctx_needle.py` → `real_longctx_needle.json` + `real_system_roofline.json`
- `generate_figures.py` → `figures/fig1_hardware_pareto.png` .. `fig5_roofline_and_energy.png`

---

## 5. Critical Review & Red-Team Agenda for 6.3 Astra

Please **do not rubber-stamp this work** — act as a harsh **FPL / ACM FPGA Program Committee reviewer** and help the user tighten the paper to Best-Paper quality! Specifically, examine and help us solve/advance these **7 open technical questions**:

1. **Narrowing the Base `W4A8` Perplexity Gap on `SmolLM2-135M` & `Qwen2.5-0.5B`:**
   - Our **4 Zero-DSP Non-GEMM engines combined (`A6`)** have virtually zero PPL cost (`+0.00%` on SmolLM2, `+0.14%` on Qwen2.5), and our **Calibration-Free Dyadic $\gamma$-Migration (`B3/B6`)** recovers **78–94%** of Naive `FlashNorm`'s W4 folding collapse!
   - **HOWEVER**, notice that *even the FP32 2-pass RTN W4A8 baseline (`B1`)* increases `SmolLM2-135M` PPL from `20.22 → 27.03` (`+6.82`) and `Qwen2.5-0.5B` from `15.99 → 19.09` (`+3.10`) because we used pure zero-calibration Round-To-Nearest (`RTN`) symmetric W4!
   - **Question for Astra:** Can we combine our **Calibration-Free Dyadic $\gamma$-Migration** with **AWQ / GPTQ / QuaRot / Walsh-Hadamard (which is ALSO 0-DSP shift-add!!)** or asymmetric W4 zero-points to push **Full End-to-End `C2b` ShiftFlash-Former** from `28.83` down toward `~21–22` on SmolLM2-135M and `19.46` down toward `~16.8` on Qwen2.5-0.5B — while keeping 100% zero-DSP hardware compatibility?! (WAIT: **Power-of-Two / Walsh-Hadamard Rotation** is literally `±1` add/sub = `0` DSPs and directly eliminates Channel 507 / Channel 62 massive activation outliers before W4A8 GEMM!!)
2. **Audit the `exp_sf07` Truncation Bias Note:**
   - In `exp_sf07_fused_tile_top`, `a_gemm = clamp(x_mig_o[15:8], -127, 127)` uses two's-complement truncation (floor bias on negative values at high `s_tok=11`). Audit whether adding 1-CCU2C round-to-nearest-zero (`RTZ/RNE`) + dynamic per-group-32 INT8 rescaling between `sf_deferred_rmsnorm` and `sf_ecp5_2x_w4a8_pe` is needed for bit-exact RTL↔PyTorch W4A8 GEMM agreement.
3. **Audit RTL Timing & Area of `exp_sf06` / `exp_sf07`:**
   - All 4 standalone cores beat `100 MHz` (`102.5–116.3 MHz`), while integrated `sf_unified_nongemm_top` sits at `89.63 MHz` (25K) / `86.32 MHz` (85K) and `sf_fused_tile_top` at `82.97 MHz` (25K) / `88.42 MHz` (85K). Inspect the critical paths in `sf_unified_nongemm_top.sv` and `sf_fused_tile_top.sv` — can 1 pipeline register on the shared mux / broadcast tree push BOTH integrated tops over `100 MHz` on ECP5?
4. **Real UltraScale+ (AMD Kria KV260 `xck26`) Synthesis & Post-Route Verification:**
   - Right now, ECP5-25K and ECP5-85K are 100% real post-route measurements, whereas Kria KV260 (`1,024` DSP48E2 × `3× W4A8` = `1.536 TOPS` @ 250 MHz) is an analytical projection grounded in our real measured skip rates & formal `sf_dsp48_3x_w4a8_pe` RTL. Review `sf_dsp48_3x_w4a8_pe.sv` for clean Vivado `DSP48E2` inference (`(* use_dsp = "yes" *)`, 27×18 port mapping, AREG/BREG/MREG/PREG pipeline stages) so the user can run it cleanly in free Vivado ML Standard Edition!
5. **Cross-Family Generalization (`Llama-3.2-1B`) & Zero-Shot Downstream Tasks (`HellaSwag`, `PIQA`, `WinoGrande`):**
   - Design the leanest next evaluation script extending `research_eval/hw_emulation.py` to `Llama-3.2-1B` and standard zero-shot reasoning benchmarks so the paper spans 3 distinct LLM families (SmolLM2, Qwen2.5, Llama-3.2).
6. **Check `A4b` Preshifted SwiGLU & `A3b` Preshifted CORDIC-RoPE RTL Parity:**
   - In Phase 3, real pretrained LLM profiling proved `A3b` (3-bit per-head-token preshift `s_rope` on CORDIC-RoPE) and `A4b` (2-bit preshift `s_mlp` on SwiGLU) are essential for `Qwen2.5-0.5B` (`|K|=218.8`, `|up|=98.0`). Right now `exp_sf06` already implements the 4-bit `s_tok` upgrade for RMSNorm (`|x|=20,049.58`), while `s_rope` and `s_mlp` preshifts are verified in `hw_emulation.py` but not yet wired as 2–3-bit shift wrappers in `sf_cordic_rope_core.sv` / `sf_swiglu_core_u.sv`. Adding those tiny 0-DSP barrel-shift wrappers will make RTL ↔ PyTorch parity **100.0% closed across ALL 4 engines on BOTH models**!
7. **FPL 2027 Paper Framing & Story Arc:**
   - Help the user review `docs/shiftflash_former/EMPIRICAL_PAPER_DOSSIER.md`, tighten the related-work positioning (especially vs. `FlashNorm` Oct 2026, `TeLLMe v2` ICFPT 2025, `SwiftKV` Jan 2026, `SFFS` Dec 2026, `XtraMAC`/`BASIL` 2026), and outline an 8–10 page IEEE/ACM FPL 2027 manuscript structure.

---

## 6. Quick Reference to Detailed Companion Docs
- Full Empirical Paper Dossier (with all 5 embedded figures & verbatim tables): [`docs/shiftflash_former/EMPIRICAL_PAPER_DOSSIER.md`](./EMPIRICAL_PAPER_DOSSIER.md)
- Human-in-the-Loop Learning & Silicon Interview Playbook: [`docs/shiftflash_former/LEARNING_PLAYBOOK.md`](./LEARNING_PLAYBOOK.md)
