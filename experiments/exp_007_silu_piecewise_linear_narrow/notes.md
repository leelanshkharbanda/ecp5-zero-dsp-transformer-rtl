# SiLU piecewise-linear narrow experiment

## Hypothesis and fixed predicate

A narrower internal datapath can preserve exp_005's external signed Q8.8 SiLU interface and copied accuracy contract with strictly fewer than 211 LUTs and strictly fewer than 61 FFs. This predicate and the internal format were declared before candidate RTL implementation.

| Quantity | Predeclared limit |
| --- | --- |
| Exhaustive coverage | all 65,536 signed Q8.8 inputs, including all 4,097 inputs in `[-8, +8]` |
| Active MSE, `[-8, +8]` | at most 0.0001 |
| Full MSE, signed Q8.8 range | at most 0.00001 |
| Maximum absolute error, either range | at most 8 Q8.8 codes |
| LUT | strictly fewer than 211 |
| FF | strictly fewer than 61 |
| DSP | exactly 0 |
| Latency | at most 3 cycles, with identical minimum and maximum |
| Fmax | at least 25.0 MHz |
| Live datapath | more than one output code |

The independent FP64 reference, ECP5-25K target, CABGA381 package, 25.0 MHz constraint, nextpnr seed 1, and 60-second EDA timeout match exp_005. A verified run that meets every fixed gate but misses either resource target is a valid negative finding.

## Narrow fixed-point declaration

The external input and output remain signed Q8.8. The combinational magnitude remains 16 bits so every signed input code and both linear tails retain full coverage. For `|x| < 8`, the local coordinate is unsigned Q0.6 with 6 bits. Segment intercepts and slope coefficients are signed Q2.6 with 8 bits. Their product is signed Q2.12 with 14 bits. Adding 32 and keeping the upper 8 bits rounds the slope term to the nearest Q2.6 code, with ties upward. The correction is signed Q2.6 with 8 bits, so its output-scale step is 4 Q8.8 codes. Positive active outputs use an 11-bit magnitude and a 12-bit signed subtraction. Negative active outputs negate the shifted 8-bit correction in 12 bits. For `|x| >= 8`, the output is the original 16-bit input on the positive tail and zero on the negative tail.

The schedule uses one 16-bit input register, one 16-bit result register, and one 16-bit output register. It places the complete arithmetic between the input and result registers. Constant shift-add expressions implement the slope products without a DSP.

## Planned construction

Let `z = |x|` and `d(z) = z - SiLU(z)`. Five lines approximate `d` on `[0, 0.5)`, `[0.5, 1)`, `[1, 2)`, `[2, 4)`, and `[4, 8)`. The signed Q2.6 intercept and slope pairs are `(1, 12)`, `(13, 4)`, `(18, -2)`, `(14, -10)`, and `(3, -3)`. Each slope uses at most two shifted copies of the local coordinate.

The identities `SiLU(z) = z - d(z)` and `SiLU(-z) = -d(z)` share one positive-magnitude correction between signs. For `z >= 8`, the positive tail returns `x` and the negative tail returns zero. The pipeline carries one full-width input and two full-width results, not a duplicate magnitude path. Arithmetic lies between the input and result registers, so nextpnr times the datapath rather than routing-only stage paths. No multiplier is instantiated.

## Test seam

The public seam is the 16-bit signed input, 16-bit signed output, valid handshake, and first-valid latency of `silu_piecewise_linear_narrow`. The exhaustive testbench checks every output against an independent C++ FP64 SiLU reference and the copied absolute error bound. The frozen oracle independently recomputes both MSE values with `reference.py` and checks complete input coverage.

Before the datapath was installed, an aligned three-cycle input-dependent passthrough stub failed the exact SiLU accuracy symptom. The first reported mismatch was input raw code 18, expected code 9, actual code 18. The harness then reported `exhaustive accuracy limit failed`. The stub's data and valid pipelines both had three cycles, so stale data did not cause the rejection.

The first candidate passed the oracle but the wrapper exited nonzero because the negative control had left a Python cache. The cache assertion failed before the success trap could remove it. The runner now removes Python caches before its post-run checks. The fixed gates, RTL, reference, testbench, and oracle did not change.

## Fresh oracle result

`run.sh` exited 0 and generated `metrics.json` at `2026-11-27T05:12:39Z`. The frozen oracle SHA-256 is `28d81d5b3c3fc6d38bcd7b995fadb3659b4643544d7df9b80c4308a10409e812`. All RTL, testbench, and reference hashes match the files used by the run. Tool versions and commands are recorded in `metrics.json`.

| Quantity | Predeclared limit | Fresh measurement |
| --- | --- | --- |
| Exhaustive coverage | all 65,536 signed Q8.8 inputs | 65,536 |
| Active MSE, `[-8, +8]` | at most 0.0001 | 7.478062003115406e-05 |
| Full MSE, signed Q8.8 range | at most 0.00001 | 4.706676756877772e-06 |
| Maximum absolute error, either range | at most 8 Q8.8 codes | 0.025069839848366235 in both ranges |
| LUT | strictly fewer than 211 | 151 |
| FF | strictly fewer than 61 | 51 |
| DSP | exactly 0 | 0 |
| Latency | at most 3 cycles, with identical minimum and maximum | 3 cycles |
| Fmax | at least 25.0 MHz | 50.06759262084961 MHz |
| Live datapath | more than one output code | 32,717 |

Simulation produced 32,717 unique outputs from -72 to 32767 raw codes. Every vector reports latency 3. Both copied MSE limits and the copied absolute error bound pass. The oracle's 20 regression tests also pass under `unittest`.

## Explain the number

Measured. The 32,717 unique outputs and the negative-to-positive output range show that the output depends on the input. Total datapath removal and constant folding cannot explain this result. The nonzero mapped LUT and FF counts also show retained combinational and sequential logic.

Measured. The 51 FFs match one 16-bit input register, two 16-bit result registers, and three valid registers. This schedule removes the duplicate full-width magnitude path while keeping three cycles. Arithmetic lies between the input and result registers, so the reported Fmax times the datapath rather than a routing-only stage path.

Inference. Remaining LUT work includes five-way segment selection, local-coordinate muxing, constant shift-add slopes, rounding, sign correction, the 12-bit active subtraction, and tail selection. The oracle reports total mapped LUTs, so this run does not identify a single dominant block or isolate each block's contribution.

The measured `DSP=0` agrees with the explicit shift-add construction. Fmax is one routed result for the recorded package, constraint, and seed. No run-to-run spread was collected, so this is not a comparative speed claim.

## Finding

The narrow candidate passes both strict resource targets under exp_005's copied contract. It uses 151 LUTs and 51 FFs, compared with exp_005's 211 LUTs and 61 FFs, while retaining 0 DSPs and 3-cycle latency. Active MSE is 7.478062003115406e-05 and full MSE is 4.706676756877772e-06. This is the new SiLU LUT and FF frontier for the measured candidates, not a general optimum for piecewise-linear SiLU.

## Reproduction and verification

Run `bash experiments/exp_007_silu_piecewise_linear_narrow/run.sh` from any directory. The script pins the frozen oracle hash, runs exhaustive simulation and place-and-route, checks every fixed predicate and source hash, reports both resource hypotheses separately, and removes build artifacts after success.

The final directory contains no `obj_dir`, VCD, or Python cache.
