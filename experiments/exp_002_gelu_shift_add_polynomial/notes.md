# GELU shift-add polynomial experiment

## Hypothesis and fixed predicate

A signed Q8.8 GELU unit can evaluate one polynomial with explicit shift-add constant multiplication, infer no DSPs, and meet the exp_001 accuracy contract in no more than 3 cycles. The polynomial shares its positive-magnitude result between signs and uses `GELU(-x) = GELU(x) - x`. Inputs outside the fitted interval use linear tails.

The predicate below was written before candidate RTL implementation. LUT count is a measured comparison against exp_001, not a pass gate. A candidate with more than 156 LUTs passes if every fixed limit passes. A passthrough stub failed the exhaustive accuracy check before the polynomial RTL was installed.

| Quantity | Predeclared limit | Fresh measurement |
| --- | --- | --- |
| Exhaustive coverage | all 65,536 signed Q8.8 inputs | 65,536 |
| Active MSE, `[-8, +8]` | at most 0.0001 | 8.091800242909487e-06 |
| Full MSE, signed Q8.8 range | at most 0.00001 | 5.058609862548855e-07 |
| Maximum absolute error, either range | at most 8 Q8.8 codes | 0.015084266089998799 in both ranges |
| DSP | exactly 0 | 0 |
| Latency | at most 3 cycles | 3 cycles |
| Fmax | at least 25.0 MHz | 99.00989532470703 MHz |
| LUT comparison | report against exp_001's 156 LUTs | 936 |
| FF | report only | 111 |
| Live datapath | more than one output code | 32,659 |

The run must exit 0, match every source hash, use ECP5-25K in CABGA381 at a 25.0 MHz constraint with nextpnr seed 1, and leave no `obj_dir`, VCD, or Python cache. The frozen oracle enforces a 60-second timeout for each EDA call.

## Construction

Let `z = min(|x|, 2.5)`, `v = z/2`, and `u = v^2`. The positive-magnitude result is `z/2 + (393/256)u - (199/256)u^2 + (50/256)u^3`. The negative result subtracts `z`. At `|x| >= 2.5`, positive inputs return `x` and negative inputs return zero.

The RTL stores `u` in Q2.14. A 10-bit shift-add squarer forms `u`, and two explicit 16-bit shift-add multipliers form `u^2` and `u^3`. The three constant products use signed-digit shift-add forms. There are no `*` operators in the RTL. Three register stages produce the polynomial, sign correction, and output.

## Fresh oracle result

`run.sh` exited 0 and generated `metrics.json` at `2026-11-27T03:03:18Z`. The frozen oracle SHA-256 is `28d81d5b3c3fc6d38bcd7b995fadb3659b4643544d7df9b80c4308a10409e812`. All RTL, testbench, and reference hashes match the files used by the run. Tool versions and commands are recorded in `metrics.json`.

Simulation covered 65,536 unique inputs and produced 32,659 unique outputs. Outputs range from -45 to 32767 raw codes. Every vector reports latency 3. The target is ECP5-25K, CABGA381, a 25.0 MHz constraint, and nextpnr seed 1. Each EDA call has a 60-second timeout.

The testbench checks every output against its C++ FP64 tanh-GELU reference and the 8-code bound. The oracle independently recomputes active and full FP64 error with `reference.py`. Both MSE limits pass.

## Explain the number

Measured. The 32,659 unique outputs and the negative-to-positive output range show that the output depends on the input. Total datapath removal and constant folding cannot explain this result. The nonzero mapped LUT and FF counts also show retained combinational and sequential logic.

Inference. The two 16-bit shift-add multipliers, the 10-bit squarer, and the signed-digit coefficient adders account for the larger LUT count. This is a shift-add datapath, not a full-width multiplier datapath. The measured `DSP=0` agrees with the source construction.

The three register stages account for latency 3. The testbench samples the first valid output, and the oracle reports the same minimum and maximum latency for every vector. Extra idle edges do not inflate this value.

Fmax is one routed result for the recorded package, constraint, and seed. No run-to-run spread was collected, so this is not a comparative speed claim.

## Matched comparison

The polynomial passes the copied accuracy limits with 0 DSPs and latency 3. It uses 936 LUTs, compared with exp_001's 156 LUTs at the same DSP count and latency. Under this matched contract, the piecewise-quadratic unit is more LUT-efficient. The polynomial's lower error does not change that resource comparison.

## Reproduction and verification

Run `bash experiments/exp_002_gelu_shift_add_polynomial/run.sh` from any directory. The script pins the frozen oracle hash, runs exhaustive simulation and place-and-route, checks every predicate and source hash, and removes build artifacts and Python caches after success.

The final directory contains no `obj_dir`, VCD, or Python cache.
