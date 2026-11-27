# Hardware research agenda

## Target

Run empirical experiments on ultra-efficient, minimal-DSP Transformer non-GEMM datapaths for the Lattice ECP5 25k. The default target is ECP5-25K in CABGA381 with a 25.0 MHz constraint and nextpnr seed 1. Candidates include GELU, SiLU, SwiGLU, Softmax exp and reciprocal, RMSNorm, and units that share logic across these operations.

## Measurement contract

`tools/measure_hw.py` is the immutable measurement oracle. Its baseline-verified SHA-256 is `28d81d5b3c3fc6d38bcd7b995fadb3659b4643544d7df9b80c4308a10409e812`.

The oracle runs Verilator, Yosys `synth_ecp5`, and nextpnr-ecp5. Each EDA process has a hard 60-second timeout. It deletes any prior `metrics.json` before a run and writes a fresh file only after simulation, synthesis, and place-and-route succeed.

Inputs and outputs use signed Q8.8. Every 16-bit single-input operation simulates all 65,536 signed input codes. The testbench checks the expected result and emits input, output, and observed latency as TSV. The oracle rejects duplicate, missing, or out-of-range records.

Accuracy uses an independent FP64 reference. Report MSE over the active range `[-8, +8]` and over the full signed Q8.8 range. Neither metric substitutes for the other. A run must declare both error limits before execution.

Copy LUT, FF, DSP, Fmax, latency, and error values verbatim from the same fresh `metrics.json`. Keep the tool versions, source hashes, target settings, and commands with the measurement. Treat Fmax as one routed result unless repeated runs support a spread.

A proven oracle bug requires a dedicated `tools:` commit and a baseline rerun. Never change the oracle or its tests to make a candidate pass.

## Verified evidence

Only the ten passing experiments below belong in the verified evidence set. `LEDGER.csv` matches their `metrics.json` values, source hashes, exhaustive coverage, and oracle hash.

| Experiment | Construction | LUT | FF | DSP | Fmax MHz | Latency cycles | Active MSE | Full MSE | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `exp_000_baseline` | ReLU | 0 | 31 | 0 | 401.92926025390625 | 2 | 0.0 | 0.0 | `experiments/exp_000_baseline/metrics.json` |
| `exp_001_gelu_piecewise_quadratic` | GELU piecewise quadratic | 156 | 71 | 0 | 42.46104049682617 | 3 | 3.18598019683282e-05 | 1.9917237650183197e-06 | `experiments/exp_001_gelu_piecewise_quadratic/metrics.json` |
| `exp_002_gelu_shift_add_polynomial` | GELU shift-add polynomial | 936 | 111 | 0 | 99.00989532470703 | 3 | 8.091800242909487e-06 | 5.058609862548855e-07 | `experiments/exp_002_gelu_shift_add_polynomial/metrics.json` |
| `exp_003_silu_piecewise_quadratic` | SiLU piecewise quadratic | 228 | 82 | 0 | 36.65151596069336 | 3 | 5.7560152152067276e-05 | 3.630134750947924e-06 | `experiments/exp_003_silu_piecewise_quadratic/metrics.json` |
| `exp_004_gelu_piecewise_linear` | GELU piecewise linear | 134 | 61 | 0 | 92.91090393066406 | 3 | 1.4368495114337762e-05 | 8.982501904822055e-07 | `experiments/exp_004_gelu_piecewise_linear/metrics.json` |
| `exp_005_silu_piecewise_linear` | SiLU piecewise linear | 211 | 61 | 0 | 85.80008697509766 | 3 | 4.137895807156859e-05 | 2.618563215489502e-06 | `experiments/exp_005_silu_piecewise_linear/metrics.json` |
| `exp_006_gelu_piecewise_linear_narrow` | GELU narrow piecewise linear | 112 | 51 | 0 | 59.171600341796875 | 3 | 6.978275782625264e-05 | 4.362487164522661e-06 | `experiments/exp_006_gelu_piecewise_linear_narrow/metrics.json` |
| `exp_007_silu_piecewise_linear_narrow` | SiLU narrow piecewise linear | 151 | 51 | 0 | 50.06759262084961 | 3 | 7.478062003115406e-05 | 4.706676756877772e-06 | `experiments/exp_007_silu_piecewise_linear_narrow/metrics.json` |
| `exp_008_gelu_piecewise_linear_ultra_narrow` | GELU ultra-narrow piecewise linear | 79 | 34 | 0 | 49.81816482543945 | 2 | 4.6883068405997194e-05 | 2.9309071542262345e-06 | `experiments/exp_008_gelu_piecewise_linear_ultra_narrow/metrics.json` |
| `exp_009_silu_piecewise_linear_ultra_narrow` | SiLU ultra-narrow piecewise linear | 113 | 34 | 0 | 48.797149658203125 | 2 | 8.594727284559059e-05 | 5.404762947379886e-06 | `experiments/exp_009_silu_piecewise_linear_ultra_narrow/metrics.json` |

The lowest measured GELU LUT and FF counts are in `exp_008`. The lowest measured SiLU LUT and FF counts are in `exp_009`. Both use 0 DSPs and 2-cycle latency. `INSIGHTS.md` records the matched polynomial comparison, precision tradeoff, and timing limits.

No verified result covers a unified GELU/SiLU core, a mode-selected or multi-input unit, Softmax exp, reciprocal, or RMSNorm. Separate single-input activation results do not establish those capabilities.

## Next falsifiable questions

1. Can one mode-selected, multi-input GELU/SiLU unit share range reduction, interpolation, sign correction, and registers while using fewer total LUTs and no more latency than the separate `exp_008` and `exp_009` cores at equal active and full MSE limits? Compare against both verified cores, check each mode over all 65,536 inputs, and add mixed-mode sequences. Reject the sharing claim if mux or control cost erases the resource win or either mode misses an error limit.

2. Can narrower correction or local-coordinate formats beat 113 LUTs and 34 FFs for SiLU or 79 LUTs and 34 FFs for GELU while retaining the copied dual-range MSE limits and 2-cycle latency? Declare widths and strict resource predicates before RTL. A verified resource miss is a negative result, not a reason to change the limits.

3. What input and output representation makes Softmax exp cover its required full range without overflow or silent saturation? Declare the domain, fixed-point format, range reduction, tail behavior, and FP64 error metric before implementation. Reject a representation that cannot exercise the declared tails.

4. How should reciprocal handle zero and the near-zero region? Declare saturation or exception outputs, test a dense neighborhood around zero plus the full declared range, and predeclare error and latency limits. Reject any singular, unbounded, or unverified case.

5. Can RMSNorm meet vector-level FP64 error and latency limits with fewer LUTs and FFs than a fixed-point accumulation baseline? First declare vector width, accumulation format, coverage, and normalization reference, then compare block floating point. Single-input activation metrics do not answer this question.

6. Do the finalist Fmax results repeat across nextpnr seeds? Rerun unchanged `exp_008` and `exp_009` RTL over a predeclared seed set and report the spread. Until then, keep each Fmax as a single route result and make no speed ranking.

7. Can a polynomial or hybrid GELU design keep `exp_002` accuracy while beating the piecewise-linear resource frontier? Match the reference, ranges, target, latency, and error limits. Reject the resource claim if the equal-error candidate uses more LUTs than `exp_008`.

## Decision rule

Compare candidates only under the same oracle, operation, reference, target, package, frequency constraint, seed, and predeclared error limits. A lower resource count does not win when an error limit fails or latency regresses without a stated tradeoff. Record inconclusive results when the measurement cannot answer the question.
