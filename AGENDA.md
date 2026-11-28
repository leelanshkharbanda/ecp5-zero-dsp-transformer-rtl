# Converged Hardware Research Agenda (AGENDA.md)

Read `RESEARCH_BRIEF.md` and `AGENTS.md` first. Existing verified Q8.8 baselines (`exp_000`–`exp_009`, oracle SHA `28d81d5b3c3fc6d38bcd7b995fadb3659b4643544d7df9b80c4308a10409e812`) remain preserved in `LEDGER.csv`:
- GELU Q8.8 LUT frontier: `exp_008` — 79 LUTs, 34 FFs, 0 DSPs, 2 cycles, `4.69e-5` active MSE, **`0.0247` MaxAE** (above the `0.018` I-ViT/Hu cliff).
- SiLU Q8.8 LUT frontier: `exp_009` — 113 LUTs, 34 FFs, 0 DSPs, 2 cycles, `8.59e-5` active MSE, **`0.0275` MaxAE** (above the `0.018` cliff).

## Immediate Pre-Research Harness Upgrades (`tools:` commits, TDD-verified)
1. **Clean up unfinished `exp_010`:** Revert uncommitted `exp_010_reciprocal_saturating_q8_8` and log the 522-LUT exact-reciprocal premise rejection in `DEAD_ENDS.md` (pivoting Softmax/Norm to log-domain `E2Softmax` and dynamic-compressed `RMSNorm` per `RESEARCH_BRIEF.md`).
2. **Add versioned oracle profiles (`tools/profiles/`):**
   - `q610_single.py`: signed Q6.10 (`scale = 1024.0`, exhaustive 65,536 inputs, `II = 1` streaming check, `active_DWMSE` with `sigma = 1.5`, `active_max_abs_error`, `--freq 100.0`).
   - `multi_mode_16b.py`: tests mode-selected `GELU`/`SiLU` (all 65,536 inputs per mode + interleaved back-to-back mixed-mode `II = 1` stream).
   - `streaming_softmax.py`: evaluates 64-element and 256-element attention rows (seeded normal + outlier logits) on KL-divergence, max probability error, and `II = 1` throughput.
   - `streaming_rmsnorm.py`: evaluates 64-element vectors (normal + 10x outlier channels) on vector MSE, max abs error, and `II = 1` throughput.
3. **Fix `LEDGER.csv` commit tracking:** Add a tiny `tools/stamp_ledger.py` helper so every committed experiment records its real Git short SHA instead of `none`.

## Converged Falsifiable Research Queue (Apply Max-3 Rule Across Tracks)

### Track A: ML-Safe Unified Activation Core (`GELU` + `SiLU`)
- **Q-A1 (complete, 3-seed timing and `II = 1` audits of `exp_008` and `exp_009`):** `exp_010_gelu_q88_timing_audit` passes 80 LUTs, 34 FFs, 0 DSPs, and 1-cycle profile latency with median Fmax 50.976192474365234 MHz and 1.2273292541503906 MHz spread. `exp_011_silu_q88_timing_audit` adds synchronous reset to the exp_009 datapath and passes 112 LUTs, 34 FFs, 0 DSPs, and 1-cycle profile latency with median Fmax 49.62779235839844 MHz and 1.38580322265625 MHz spread. SiLU MaxAE remains 0.02754041421009347 and active DWMSE is 9.616062486562985e-05, so the ML-safe accuracy gap remains open. Q-A2 was rejected in exp_012 after three bounded attempts, and exp_022 closes the gate with a different uniform-grid premise. Q-A3 is complete.
- **Q-A2 (complete via exp_022 uniform-grid Q6.10 GELU):** The earlier nonuniform correction-domain premise stayed above its LUT limit and remains rejected. `exp_022_gelu_q610_rom_interp` replaces it with 32 uniform value and delta ROM entries over `[0, 4)`, a four-bit shift-add fraction datapath, correction-domain symmetry, and exact ReLU tails. It passes 123 LUTs, 34 FFs, 0 DSPs, 1-cycle latency, and 60.7459602355957 MHz on one seed-1 route. Exhaustive accuracy, synchronous reset, and II=1 pass with active MSE 5.643250445141283e-07, full MSE 1.41089872045349e-07, MaxAE 0.004028964062792, and DWMSE 1.4614000705802626e-06. Passthrough, valid-gap, and reset-evidence controls fail as intended. This closes the standalone Q6.10 GELU area and MaxAE gates. Track D sensitivity remains open.
- **Q-A3 (complete, unified mode-selected `GELU`/`SiLU` core):** `exp_013_unified_gelu_silu_q88` passes 162 LUTs, 35 FFs, 0 DSPs, 1-cycle profile latency, and 49.72650146484375 MHz on one seed-1 route. It exhaustively verifies 65,536 inputs per mode plus a 131,072-record interleaved II=1 stream with synchronous reset. Per-mode active MSE is 4.126178364111407e-05 for GELU and 8.554954763784106e-05 for SiLU. Worst MaxAE is 0.02754041421009347 and aggregate active DWMSE is 0.00010153815827352733. A hierarchy-preserved mux of separate cores uses 212 LUTs and 70 FFs, so the shared core wins the resource comparison. The ML-safe MaxAE gap remains open.
- **Q-A4 (complete, uniform-grid Q6.10 SiLU):** `exp_021_silu_q610_rom_interp` replaces exp_020's nonuniform decode with a 64-entry value ROM, a 64-entry delta ROM, and one four-bit shift-add interpolation datapath. It passes 151 LUTs, 34 FFs, 0 DSPs, 1-cycle latency, and 57.09392166137695 MHz on one seed-1 route. Exhaustive accuracy, synchronous reset, and II=1 pass with active MSE 1.173643018944515e-06, full MSE 4.207454387702731e-07, MaxAE 0.0044251087806624345, and DWMSE 2.031681253174662e-06. Passthrough, valid-gap, and reset-evidence controls fail as intended. This closes the declared standalone Q6.10 SiLU area and MaxAE gates; Track D sensitivity remains open.

### Track B: Log-Domain `E2Softmax` (SOLE Architecture on ECP5)
- **Q-B1 (Baseline `E2Softmax` with 1-bit `ALDivision`):** Implement `Log2Exp(x) = -round(x + (x>>1) - (x>>4))` (4-bit quantized log2 output) + online max tracker + LOD + 2-way mux `ALDivision` (`{0.818, 0.568}`) with 0 DSPs and 0 multipliers. Measure exact ECP5 LUTs, FFs, Fmax, and probability MSE / KL-divergence vs. FP64 Softmax on 64-element attention vectors.
- **Q-B2 (2-bit vs. 1-bit `q(s)` `ALDivision` ablation):** Does widening `q(s)` from 1 bit (2-way mux) to 2 bits (4-way mux, fits in one ECP5 `LUT4`!) cut Softmax MSE/KL-divergence by >2x for `<25 extra LUTs`?

### Track C: Zero-DSP Streaming `RMSNorm` (`AILayerNorm` Dynamic Compression)
- **Q-C1 (4-bit Dynamic-Compressed `x^2` + LOD `1/sqrt(v)`):** Implement streaming `RMSNorm` using 4-bit dynamic compression + 16-entry `y^2` LUT (0 multipliers, 0 DSPs) and LOD + 16-entry `m^-0.5` LUT. Target `<260 LUTs`, `0 DSPs`, and verify vector accuracy on both standard Gaussian vectors and 10x outlier-channel vectors.

### Track D: Downstream PyTorch Bit-Exact Validation (Post-Frontier Gate)
- **Q-D1 (Real Transformer Sensitivity Check):** Export exact bit-accurate Verilator output tables for the Track A/B/C finalists and run a lightweight PyTorch evaluation on a small pre-trained or synthetic Transformer block to verify actual cosine similarity / perplexity delta vs. FP32—confirming whether `MaxAE <= 5e-3` is sufficient or can be relaxed further to save LUTs.
