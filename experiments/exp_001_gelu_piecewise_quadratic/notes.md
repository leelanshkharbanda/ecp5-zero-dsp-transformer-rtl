# GELU piecewise-quadratic experiment

## Hypothesis and fixed predicate

A signed Q8.8 GELU unit can share one piecewise-quadratic approximation between signs, use linear tails outside the fitted interval, and meet the fixed limits without DSPs. The limits below were declared before RTL implementation. A passing run must exit 0, cover all 65,536 signed inputs, produce more than one output code, match its source hashes, and leave no build artifacts.

| Quantity | Predeclared limit | Fresh measurement |
| --- | --- | --- |
| LUT | at most 256 | 156 |
| FF | at most 128 | 71 |
| DSP | exactly 0 | 0 |
| Fmax | at least 25.0 MHz | 42.46104049682617 MHz |
| Latency | at most 4 cycles | 3 cycles |
| Active MSE, `[-8, +8]` | at most 0.0001 | 3.18598019683282e-05 |
| Full MSE, signed Q8.8 range | at most 0.00001 | 1.9917237650183197e-06 |
| Maximum absolute error, either range | at most 8 Q8.8 codes | 0.021710015273955607 in both ranges |

The construction uses `GELU(-x) = GELU(x) - x`. It fits one quadratic on `|x|` in `[0, 1]` and lines on the next three unit intervals. Positive tail inputs return `x`. Negative tail inputs return zero. A 6-bit local coordinate and explicit shift-add products implement the arithmetic.

## Fresh oracle result

`run.sh` exited 0 and generated `metrics.json` at `2026-11-27T02:29:04Z`. The frozen oracle SHA-256 is `28d81d5b3c3fc6d38bcd7b995fadb3659b4643544d7df9b80c4308a10409e812`. All RTL, testbench, and reference hashes match the files used by the run. Tool versions and commands are recorded in `metrics.json`.

Simulation covered 65,536 unique inputs and produced 32,050 unique outputs. Outputs range from -49 to 32767 raw codes. Every vector reports latency 3. The target is ECP5-25K, CABGA381, a 25.0 MHz constraint, and nextpnr seed 1. Each EDA call has a 60-second timeout.

The testbench checks every output against its C++ FP64 tanh-GELU reference and the 8-code bound. The oracle independently recomputes active and full FP64 error with `reference.py`. Both MSE limits pass. The repaired oracle also counts generic `LUT4` cells, which resolves the previous measurement blocker without changing the RTL, reference, or testbench.

## Explain the number

Measured. The 32,050 unique outputs and the negative-to-positive output range show that the output depends on the input. Total datapath removal and folding the output to a constant cannot explain this result. The nonzero mapped LUT and FF counts also show retained combinational and sequential logic. Constant subexpressions can fold without removing the varying GELU datapath.

Inference. The 6-bit local coordinate, four-way segment selection, shift-add products, sign correction, and tail selection bound the mapped LUT work. This is not a full-width multiplier datapath. The measured `DSP=0` agrees with the explicit shift-add construction.

The three explicit register stages account for latency 3. The testbench samples the first valid output, and the oracle reports the same minimum and maximum latency for every vector. Extra idle edges do not inflate this value.

Fmax is one routed result for the recorded package, constraint, and seed. No run-to-run spread was collected, so this is not a comparative speed claim.

The candidate establishes that this construction meets its absolute resource, error, and latency predicates. It does not establish fewer LUTs than a shift-add polynomial unit because no equal-error, equal-latency comparator has run.

## Reproduction and verification

Run `bash experiments/exp_001_gelu_piecewise_quadratic/run.sh` from any directory. The script pins the repaired oracle hash, runs exhaustive simulation and place-and-route, checks every predicate and source hash, and removes build artifacts after success.

The oracle regression suite passes. No `obj_dir`, VCD, or Python cache remains in the experiment directory.
