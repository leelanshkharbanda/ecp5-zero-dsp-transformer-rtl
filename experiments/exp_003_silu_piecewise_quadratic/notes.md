# SiLU piecewise-quadratic experiment

## Hypothesis and fixed predicate

A signed Q8.8 SiLU unit can share one piecewise-quadratic approximation between signs, use linear tails outside the fitted interval, and meet exp_001's active and full MSE limits with no DSPs, no more than 3 cycles, at most 256 LUTs, and at most 128 FFs. This tests whether exp_001's low-LUT construction transfers from GELU to SiLU.

The predicate and copied limits below were written before candidate RTL implementation. The MSE limits are copied verbatim from `experiments/exp_001_gelu_piecewise_quadratic/run.sh`. They are absolute gates, not values selected after a candidate run.

| Quantity | Predeclared limit | Fresh measurement |
| --- | --- | --- |
| Exhaustive coverage | all 65,536 signed Q8.8 inputs, including all 4,097 inputs in `[-8, +8]` | 65,536 |
| Active MSE, `[-8, +8]` | at most 0.0001 | 5.7560152152067276e-05 |
| Full MSE, signed Q8.8 range | at most 0.00001 | 3.630134750947924e-06 |
| Maximum absolute error, either range | at most 8 Q8.8 codes | 0.020277798141701275 in both ranges |
| LUT | at most 256 | 228 |
| FF | at most 128 | 82 |
| DSP | exactly 0 | 0 |
| Latency | at most 3 cycles, with identical minimum and maximum | 3 cycles |
| Fmax | at least 25.0 MHz | 36.65151596069336 MHz |
| Live datapath | more than one output code | 31,306 |

A passing run must exit 0 through the frozen oracle, match every recorded source hash, use ECP5-25K in CABGA381 at a 25.0 MHz constraint with nextpnr seed 1, apply a 60-second timeout to each EDA call, and leave no `obj_dir`, VCD, or Python cache. The reference is independent FP64 `x*sigmoid(x)` in both C++ and NumPy. Simulation checks every output and emits one input, output, latency record per signed input code.

## Construction

Let `z = |x|`. The candidate fits `z*sigmoid(z)` with one quadratic on each unit interval from 0 through 8. A 6-bit local coordinate and explicit shift-add products implement the fit. Each segment's constants are shared between signs through `SiLU(-z) = SiLU(z) - z`. At `z >= 8`, positive inputs return `x` and negative inputs return zero. Three register stages produce the result.

## Fresh oracle result

`run.sh` exited 0 and generated `metrics.json` at `2026-11-27T03:25:32Z`. The frozen oracle SHA-256 is `28d81d5b3c3fc6d38bcd7b995fadb3659b4643544d7df9b80c4308a10409e812`. All RTL, testbench, and reference hashes match the files used by the run. Tool versions and commands are recorded in `metrics.json`.

Simulation covered 65,536 unique inputs and produced 31,306 unique outputs. Outputs range from -74 to 32767 raw codes. Every vector reports latency 3. The target is ECP5-25K, CABGA381, a 25.0 MHz constraint, and nextpnr seed 1. Each EDA call has a 60-second timeout.

The independent testbench rejected a passthrough stub before the datapath was installed. The final testbench checks every output against its C++ FP64 SiLU reference and the 8-code bound. The oracle independently recomputes active and full FP64 error with `reference.py`. Both copied MSE limits pass. The oracle's 20 regression tests also pass under `unittest`.

## Explain the number

Measured. The 31,306 unique outputs and the negative-to-positive output range show that the output depends on the input. Total datapath removal and folding the output to a constant cannot explain this result. The nonzero mapped LUT and FF counts also show retained combinational and sequential logic. Constant subexpressions can fold without removing the varying SiLU datapath.

Inference. The eight-way segment selection, 6-bit squarer, two shift-add products, sign correction, and tail selection account for the mapped work. This is not a full-width multiplier datapath. The measured `DSP=0` agrees with the explicit shift-add construction.

The three explicit register stages account for latency 3. The testbench samples the first valid output, and the oracle reports the same minimum and maximum latency for every vector. Extra idle edges do not inflate this value.

Fmax is one routed result for the recorded package, constraint, and seed. No run-to-run spread was collected, so this is not a comparative speed claim.

## Finding

The exp_001 construction transfers to SiLU under the copied error limits and the fixed resource, DSP, and latency gates. The SiLU unit uses more LUTs and FFs than exp_001's GELU unit, so transfer establishes feasibility rather than equal cost. A shared SiLU/GELU unit remains unmeasured.

## Reproduction and verification

Run `bash experiments/exp_003_silu_piecewise_quadratic/run.sh` from any directory. The script pins the frozen oracle hash, runs exhaustive simulation and place-and-route, checks every predicate and source hash, and removes build artifacts and Python caches after success.

The final directory contains no `obj_dir`, VCD, or Python cache.
