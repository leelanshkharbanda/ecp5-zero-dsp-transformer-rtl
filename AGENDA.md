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

This establishes feasibility for the declared limits. The comparison with a shift-add polynomial unit remains open because no equal-error, equal-latency comparator has run.

## Experiment sequence

1. Pick one open question and write a falsifiable resource, error, and latency predicate.
2. Add reference and testbench checks before implementing the candidate RTL.
3. Run the candidate through the frozen oracle with explicit active and full MSE limits.
4. Check source hashes, exhaustive coverage, tool versions, cleanup, and the actual `metrics.json`.
5. Record the decision, evidence, and result. Keep failed approaches in `DEAD_ENDS.md`.
6. Update `LEDGER.csv`, `INSIGHTS.md`, and `decisions.tsv` only from verified runs.

## Open questions

1. For GELU, exp_001 meets its absolute predicate. Can a piecewise quadratic unit use fewer LUTs than a shift-add polynomial unit while meeting the same active and full MSE limits with no greater latency?
2. Can SiLU and GELU share range reduction and interpolation hardware without costing more total LUTs or latency than separate units at equal error limits?
3. Can Softmax exp and reciprocal share a normalization datapath and reduce DSP use below a general multiplier implementation at equal full-range error?
4. Can block floating point reduce RMSNorm LUT and FF use relative to fixed-point accumulation while meeting both error limits?
5. Does a unified activation unit with shared constants and a mode input beat separate ReLU, SiLU, and GELU units on LUT use at equal latency and error?
6. Do candidates tuned only on `[-8, +8]` hide full-range error growth large enough to reject them under the dual-range rule?

## Decision rule

Compare candidates only under the same oracle, operation, reference, target, package, frequency constraint, seed, and predeclared error limits. A lower resource count does not win when an error limit fails or latency regresses without a stated tradeoff. Record inconclusive results when the measurement cannot answer the question.
