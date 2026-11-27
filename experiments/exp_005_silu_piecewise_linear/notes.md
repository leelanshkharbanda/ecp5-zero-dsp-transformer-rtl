# SiLU piecewise-linear experiment

## Hypothesis and fixed predicate

A signed Q8.8 SiLU unit can approximate the small correction `z - SiLU(z)`, where `z = |x|`, with piecewise-linear arithmetic and use strictly fewer than 228 LUTs while meeting every copied exp_003 gate. The LUT threshold tests the resource hypothesis. A verified result at or above 228 LUTs remains a valid negative finding if every fixed gate passes.

This predicate was declared before candidate RTL implementation.

| Quantity | Predeclared limit | Fresh measurement |
| --- | --- | --- |
| Exhaustive coverage | all 65,536 signed Q8.8 inputs, including all 4,097 inputs in `[-8, +8]` | 65,536 |
| Active MSE, `[-8, +8]` | at most 0.0001 | 4.137895807156859e-05 |
| Full MSE, signed Q8.8 range | at most 0.00001 | 2.618563215489502e-06 |
| Maximum absolute error, either range | at most 8 Q8.8 codes | 0.021163589848366235 in both ranges |
| LUT | strictly fewer than 228 | 211 |
| FF | at most 128 | 61 |
| DSP | exactly 0 | 0 |
| Latency | at most 3 cycles, with identical minimum and maximum | 3 cycles |
| Fmax | at least 25.0 MHz | 85.80008697509766 MHz |
| Live datapath | more than one output code | 32,765 |

The independent FP64 reference is `x*sigmoid(x)` in both C++ and NumPy. The target is ECP5-25K in CABGA381 with a 25.0 MHz constraint and nextpnr seed 1. Each EDA call has a 60-second timeout. The verified run exited 0 through the frozen oracle, matched every source hash, and left no `obj_dir`, VCD, or Python cache.

## Construction

Let `z = |x|` and `d(z) = z - SiLU(z)`. Five lines approximate `d` on `[0, 0.5]`, `[0.5, 1]`, `[1, 2]`, `[2, 4]`, and `[4, 8]`. The intercept and slope pairs are `(3, 48)`, `(51, 20)`, `(72, -8)`, `(57, -40)`, and `(13, -16)`.

Each segment uses a 6-bit normalized local coordinate `t`. The correction is `intercept + floor((slope*t + 32)/64)`. Explicit shift-add expressions implement the constant slopes. The identities `SiLU(z) = z - d(z)` and `SiLU(-z) = -d(z)` share one positive-magnitude correction between signs. Positive inputs return `x` and negative inputs return zero for `z >= 8`.

Three register stages produce the result. The public seam is the 16-bit signed input, 16-bit signed output, valid handshake, and first-valid latency of `silu_piecewise_linear`.

## Test-first control and debugging

The exhaustive testbench checks every output against its C++ FP64 SiLU reference and the copied absolute error bound. The frozen oracle independently recomputes both MSE values with `reference.py` and checks complete input coverage.

A corrected three-cycle passthrough stub failed on SiLU accuracy before the correction datapath was installed. The first candidate met the fixed gates but missed the LUT hypothesis. A trace diff found that one slope expression implemented a different constant from its intended shift-add form. The final slopes use simpler constants that retain the copied limits.

## Fresh oracle result

`run.sh` exited 0 and generated `metrics.json` at `2026-11-27T04:20:43Z`. The frozen oracle SHA-256 is `28d81d5b3c3fc6d38bcd7b995fadb3659b4643544d7df9b80c4308a10409e812`. All RTL, testbench, and reference hashes match the files used by the run. Tool versions and commands are recorded in `metrics.json`.

Simulation covered 65,536 unique inputs and produced 32,765 unique outputs. Outputs range from -72 to 32767 raw codes. Every vector reports latency 3. Both copied MSE limits and the copied absolute error bound pass. The oracle's 20 regression tests also pass under `unittest`.

## Explain the number

Measured. The 32,765 unique outputs and the negative-to-positive output range show that the output depends on the input. Total datapath removal and folding the output to a constant cannot explain this result. The nonzero mapped LUT and FF counts also show retained combinational and sequential logic.

Inference. The remaining LUT work includes five-way segment selection, local-coordinate muxing, constant shift-add slopes, sign correction, the 16-bit output subtraction, and tail selection. The oracle reports total mapped LUTs, so this run does not identify a single dominant block or isolate each block's contribution.

The measured `DSP=0` agrees with the explicit shift-add construction. The three explicit register stages account for latency 3. The testbench samples the first valid output, and the oracle reports the same minimum and maximum latency for every vector.

Fmax is one routed result for the recorded package, constraint, and seed. No run-to-run spread was collected, so this is not a comparative speed claim.

## Finding

The correction-domain construction passes the strict sub-228-LUT hypothesis under exp_003's copied contract. It uses 211 LUTs versus exp_003's 228 LUTs, with 0 DSPs and 3-cycle latency under the same oracle, reference, format, target, seed, and error limits. This is the new SiLU LUT frontier for the measured candidates, not a general optimum for piecewise-linear SiLU.

## Reproduction and verification

Run `bash experiments/exp_005_silu_piecewise_linear/run.sh` from any directory. The script pins the frozen oracle hash, runs exhaustive simulation and place-and-route, checks every fixed predicate and source hash, reports the LUT hypothesis separately, and removes build artifacts after success.

The final directory contains no `obj_dir`, VCD, or Python cache.
