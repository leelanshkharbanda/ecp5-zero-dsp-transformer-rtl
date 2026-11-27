# Hardware research agenda

## Target

Run empirical experiments on ultra-efficient, minimal-DSP Transformer non-GEMM datapaths for the Lattice ECP5 25k. The default target is ECP5-25K in CABGA381 with a 25.0 MHz constraint and nextpnr seed 1. Candidates include GELU, SiLU, SwiGLU, Softmax exp and reciprocal, RMSNorm, and units that share logic across these operations.

## Measurement contract

`tools/measure_hw.py` is the immutable measurement oracle. Its baseline-verified SHA-256 is `28d81d5b3c3fc6d38bcd7b995fadb3659b4643544d7df9b80c4308a10409e812`.

The oracle runs Verilator, Yosys `synth_ecp5`, and `nextpnr-ecp5`. Each EDA process has a hard 60-second timeout. It deletes any prior `metrics.json` before a run and writes a fresh file only after simulation, synthesis, and place-and-route succeed.

Inputs and outputs use signed Q8.8. Every 16-bit single-input operation simulates all 65,536 signed input codes. The testbench must check the expected result and emit input, output, and observed latency as TSV. The oracle rejects duplicate, missing, or out-of-range records.

Accuracy uses an independent FP64 reference. Report MSE over the active range `[-8, +8]` and over the full signed Q8.8 range. Neither metric substitutes for the other. A run must declare both error limits before execution.

Copy LUT, FF, DSP, Fmax, latency, and error values verbatim from the same fresh `metrics.json`. Keep the tool versions, source hashes, target settings, and commands with the measurement. Do not turn a single routed Fmax into a comparative performance claim.

A proven oracle bug requires a dedicated `tools:` commit and a baseline rerun. Never change the oracle or its tests to make a candidate pass.

## Phase 1 status

Phase 1 passes. The baseline exhaustively simulates ReLU, synthesizes it, routes it, and removes build artifacts. The values below come from `experiments/exp_000_baseline/metrics.json`.

| Metric | Measured value |
| --- | --- |
| LUT | 0 |
| FF | 31 |
| DSP | 0 |
| Fmax | 401.92926025390625 MHz |
| Latency | 2 cycles |
| Active MSE | 0.0 |
| Full MSE | 0.0 |

The baseline validates the flow. It does not establish an optimum for a Transformer operation.

## Experiment 001 status

`exp_001_gelu_piecewise_quadratic` passes its predeclared absolute predicate under the repaired oracle. The fresh measurement is 156 LUT, 71 FF, 0 DSP, and 42.46104049682617 MHz. Latency is 3 cycles. Active MSE is 3.18598019683282e-05. Full MSE is 1.9917237650183197e-06. Exhaustive simulation covers all 65,536 signed inputs. Evidence is in `experiments/exp_001_gelu_piecewise_quadratic/metrics.json`.

This establishes feasibility for the declared limits. The matched shift-add polynomial comparison appears in Experiment 002 status below.

## Experiment 002 status

`exp_002_gelu_shift_add_polynomial` passes the copied active and full MSE limits with 0 DSPs and latency 3. The fresh measurement is 936 LUTs, 111 FF, 0 DSPs, and 99.00989532470703 MHz. Active MSE is 8.091800242909487e-06. Full MSE is 5.058609862548855e-07. Exhaustive simulation covers all 65,536 signed inputs. Evidence is in `experiments/exp_002_gelu_shift_add_polynomial/metrics.json`.

The matched comparison uses the same FP64 reference, Q8.8 format, target, package, frequency constraint, seed, and error limits. The polynomial uses 936 LUTs versus exp_001's 156 LUTs. Both use 0 DSPs and 3 cycles. The piecewise-quadratic unit is more LUT-efficient under this contract. The polynomial's lower error is a separate accuracy result, not a resource win.

## Experiment 003 status

`exp_003_silu_piecewise_quadratic` passes exp_001's copied active and full MSE limits with 0 DSPs and latency 3. The fresh measurement is 228 LUTs, 82 FFs, 0 DSPs, and 36.65151596069336 MHz. Active MSE is 5.7560152152067276e-05. Full MSE is 3.630134750947924e-06. Exhaustive simulation covers all 65,536 signed inputs. Evidence is in `experiments/exp_003_silu_piecewise_quadratic/metrics.json`.

The exp_001 construction transfers to SiLU with linear tails and constants shared between signs. It meets every fixed gate but uses more LUTs and FFs than exp_001's GELU unit. This establishes feasibility, not equal cost or a shared SiLU/GELU datapath.

## Experiment 004 status

`exp_004_gelu_piecewise_linear` passes the strict hypothesis of fewer than 156 LUTs under exp_001's copied contract. The fresh measurement is 134 LUTs, 61 FFs, 0 DSPs, and 92.91090393066406 MHz. Latency is 3 cycles. Active MSE is 1.4368495114337762e-05. Full MSE is 8.982501904822055e-07. Exhaustive simulation covers all 65,536 signed inputs. Evidence is in `experiments/exp_004_gelu_piecewise_linear/metrics.json`.

The candidate approximates the small correction `|x| - GELU(|x|)` with four lines and shares the result between signs. It uses 134 LUTs versus exp_001's 156 LUTs at 0 DSPs and 3 cycles under the same error limits. This is the new GELU LUT frontier. The routed Fmax is a single result, not a comparative speed claim.

## Experiment 005 status

`exp_005_silu_piecewise_linear` passes the strict hypothesis of fewer than 228 LUTs under exp_003's copied contract. The fresh measurement is 211 LUTs, 61 FFs, 0 DSPs, and 85.80008697509766 MHz. Latency is 3 cycles. Active MSE is 4.137895807156859e-05. Full MSE is 2.618563215489502e-06. Exhaustive simulation covers all 65,536 signed inputs. Evidence is in `experiments/exp_005_silu_piecewise_linear/metrics.json`.

The candidate approximates `|x| - SiLU(|x|)` with five lines and shares the correction between signs through `SiLU(-z) = -d(z)`. It uses 211 LUTs versus exp_003's 228 LUTs at 0 DSPs and 3 cycles under the same reference, format, target, seed, and error limits. This is the new SiLU LUT frontier. The routed Fmax is a single result, not a comparative speed claim.

## Experiment 006 status

`exp_006_gelu_piecewise_linear_narrow` passes both strict resource targets under exp_004's copied contract. The fresh measurement is 112 LUTs, 51 FFs, 0 DSPs, and 59.171600341796875 MHz. Latency is 3 cycles. Active MSE is 6.978275782625264e-05. Full MSE is 4.362487164522661e-06. Exhaustive simulation covers all 65,536 signed inputs. Evidence is in `experiments/exp_006_gelu_piecewise_linear_narrow/metrics.json`.

The candidate uses a signed Q2.5 7-bit correction, 6-bit local coordinates, and 11-bit active arithmetic. It registers the input before the arithmetic and uses one result register and one output register, avoiding a duplicate full-width magnitude pipeline. It uses 112 LUTs and 51 FFs versus exp_004's 134 LUTs and 61 FFs at 0 DSPs and 3 cycles. This is the new GELU LUT and FF frontier. The routed Fmax is a single result, not a comparative speed claim.

## Experiment 007 status

`exp_007_silu_piecewise_linear_narrow` passes both strict resource targets under exp_005's copied contract. The fresh measurement is 151 LUTs, 51 FFs, 0 DSPs, and 50.06759262084961 MHz. Latency is 3 cycles. Active MSE is 7.478062003115406e-05. Full MSE is 4.706676756877772e-06. Exhaustive simulation covers all 65,536 signed inputs. Evidence is in `experiments/exp_007_silu_piecewise_linear_narrow/metrics.json`.

The candidate uses a signed Q2.6 8-bit correction, 6-bit local coordinates, and 12-bit active arithmetic. It registers the input before the arithmetic and uses one result register and one output register, avoiding a duplicate full-width magnitude pipeline. It uses 151 LUTs and 51 FFs versus exp_005's 211 LUTs and 61 FFs at 0 DSPs and 3 cycles. This is the new SiLU LUT and FF frontier. The routed Fmax is a single result, not a comparative speed claim.

## Experiment sequence

1. Pick one open question and write a falsifiable resource, error, and latency predicate.
2. Add reference and testbench checks before implementing the candidate RTL.
3. Run the candidate through the frozen oracle with explicit active and full MSE limits.
4. Check source hashes, exhaustive coverage, tool versions, cleanup, and the actual `metrics.json`.
5. Record the decision, evidence, and result. Keep failed approaches in `DEAD_ENDS.md`.
6. Update `LEDGER.csv`, `INSIGHTS.md`, and `decisions.tsv` only from verified runs.

## Open questions

1. Can SiLU and GELU share range reduction and interpolation hardware without costing more total LUTs or latency than separate units at equal error limits?
2. Can Softmax exp and reciprocal share a normalization datapath and reduce DSP use below a general multiplier implementation at equal full-range error?
3. Can block floating point reduce RMSNorm LUT and FF use relative to fixed-point accumulation while meeting both error limits?
4. Does a unified activation unit with shared constants and a mode input beat separate ReLU, SiLU, and GELU units on LUT use at equal latency and error?
5. Do candidates tuned only on `[-8, +8]` hide full-range error growth large enough to reject them under the dual-range rule?

## Decision rule

Compare candidates only under the same oracle, operation, reference, target, package, frequency constraint, seed, and predeclared error limits. A lower resource count does not win when an error limit fails or latency regresses without a stated tradeoff. Record inconclusive results when the measurement cannot answer the question.
