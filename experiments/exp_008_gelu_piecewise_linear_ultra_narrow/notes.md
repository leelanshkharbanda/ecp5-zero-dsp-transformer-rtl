# GELU piecewise-linear ultra-narrow experiment

## Hypothesis and fixed predicate

A narrower correction and local-coordinate datapath can preserve exp_006's external signed Q8.8 GELU interface and copied accuracy contract with strictly fewer than 112 LUTs and strictly fewer than 51 FFs. This predicate and the internal format are declared before candidate RTL implementation.

| Quantity | Predeclared limit |
| --- | --- |
| Exhaustive coverage | all 65,536 signed Q8.8 inputs, including all 4,097 inputs in `[-8, +8]` |
| Active MSE, `[-8, +8]` | at most 0.0001 |
| Full MSE, signed Q8.8 range | at most 0.00001 |
| Maximum absolute error, either range | at most 8 Q8.8 codes |
| LUT | strictly fewer than 112 |
| FF | strictly fewer than 51 |
| DSP | exactly 0 |
| Latency | at most 3 cycles, with identical minimum and maximum |
| Fmax | at least 25.0 MHz |
| Live datapath | more than one output code |

The independent FP64 reference, ECP5-25K target, CABGA381 package, 25.0 MHz constraint, nextpnr seed 1, and 60-second EDA timeout match exp_006. A verified run that meets every fixed gate but misses either resource target is a valid negative finding.

## Narrow fixed-point declaration

The external input and output remain signed Q8.8. The combinational magnitude remains 16 bits so every signed input code and both linear tails retain full coverage. The correction is signed Q1.5 with 6 bits, so its output-scale step is 8 Q8.8 codes. Line segments use an unsigned Q0.5 local coordinate with 5 bits. Slope coefficients are signed Q1.5 with 6 bits. Their product is signed Q1.10 with 11 bits. Adding 16 and taking the upper 6 bits rounds each slope term to the nearest Q1.5 code, with ties toward positive infinity.

Five segments replace exp_006's four segments. Their boundaries in real magnitude are 0, 0.25, 0.75, 1.5, 2.5, and 4.0. The signed Q1.5 intercept and slope pairs are `(0, 3)`, `(4, 2)`, `(5, -1)`, `(3, -3)`, and `(0, 0)`. The third segment's rounded slope term has only two output codes, so RTL folds it into a magnitude threshold at raw code 294. The other nonzero slopes use one shifted copy of the local coordinate.

For `|x| < 4`, positive outputs subtract the shifted 6-bit correction from a 10-bit magnitude in an 11-bit signed result. Negative outputs negate the shifted correction in 11 bits. For `|x| >= 4`, the positive tail returns the original 16-bit input and the negative tail returns zero.

The schedule uses one 16-bit input register, one 16-bit output register, and two valid registers. It places the complete arithmetic between the input and output registers. This gives a 2-cycle data path under the copied 3-cycle ceiling without a duplicate full-width magnitude pipeline. Constant shift-add expressions implement the slope products without a DSP.

## Construction

Let `z = |x|` and `d(z) = z - GELU(z)`. The five lines approximate `d` on `[0, 0.25)`, `[0.25, 0.75)`, `[0.75, 1.5)`, `[1.5, 2.5)`, and `[2.5, 4)`. The identities `GELU(x) = x - d(x)` and `GELU(-x) = -d(x)` share the correction between signs.

The local coordinates are `floor(raw / 2)`, `floor((raw - 64) / 4)`, `floor((raw - 192) / 6)`, and `floor((raw - 384) / 8)` for the first four segments. The fifth segment has zero slope and needs no coordinate logic. The folded third segment returns correction code 5 below raw magnitude 294 and code 4 at or above it.

The pipeline carries one full-width input and one full-width result. Arithmetic lies between the input and output registers, so nextpnr times the datapath rather than a routing-only stage path. No multiplier is instantiated.

## Test seam and negative control

The public seam is the 16-bit signed input, 16-bit signed output, valid handshake, and first-valid latency of `gelu_piecewise_linear_ultra_narrow`. The exhaustive testbench checks every output against an independent C++ FP64 reference and the copied absolute error bound. The frozen oracle independently recomputes both MSE values with `reference.py` and checks complete input coverage.

Before the datapath was installed, an aligned 2-cycle input-dependent passthrough stub failed the exact GELU accuracy symptom. The first reported mismatch was input raw code 19, expected code 10, actual code 19. The harness then reported `exhaustive accuracy limit failed`. The stub's data and valid pipelines both had two cycles, so stale data did not cause the rejection.

## Fresh oracle result

`run.sh` exited 0 and generated `metrics.json` at `2026-11-27T06:33:04Z`. The frozen oracle SHA-256 is `28d81d5b3c3fc6d38bcd7b995fadb3659b4643544d7df9b80c4308a10409e812`. All RTL, testbench, and reference hashes match the files used by the run. Tool versions and commands are recorded in `metrics.json`.

| Quantity | Predeclared limit | Fresh measurement |
| --- | --- | --- |
| Exhaustive coverage | all 65,536 signed Q8.8 inputs | 65,536 |
| Active MSE, `[-8, +8]` | at most 0.0001 | 4.6883068405997194e-05 |
| Full MSE, signed Q8.8 range | at most 0.00001 | 2.9309071542262345e-06 |
| Maximum absolute error, either range | at most 8 Q8.8 codes | 0.024675350701685 in both ranges |
| LUT | strictly fewer than 112 | 79 |
| FF | strictly fewer than 51 | 34 |
| DSP | exactly 0 | 0 |
| Latency | at most 3 cycles, with identical minimum and maximum | 2 cycles |
| Fmax | at least 25.0 MHz | 49.81816482543945 MHz |
| Live datapath | more than one output code | 32,726 |

Simulation produced 32,726 unique outputs from -48 to 32767 raw codes. Every vector reports latency 2. Both copied MSE limits and the copied absolute error bound pass. The oracle's 20 regression tests also pass under `unittest`.

## Explain the number

Measured. The 32,726 unique outputs and the negative-to-positive output range show that the output depends on the input. Total datapath removal and constant folding cannot explain this result. The nonzero mapped LUT and FF counts also show retained combinational and sequential logic.

Inference. The 34 measured FFs match one 16-bit input register, one 16-bit output register, and two valid registers. The 6-bit correction and 11-bit active arithmetic reduce the combinational width. Five segments add selection logic but remove the third segment's coordinate and shift-add path. Arithmetic lies between the input and output registers, so the reported Fmax times the datapath rather than a routing-only stage path. The run does not isolate each block's LUT contribution, so it does not prove which block limits the measured 79 LUTs.

The measured `DSP=0` agrees with the shift-add construction. Fmax is one routed result for the recorded package, constraint, and seed. No run-to-run spread was collected, so this is not a comparative speed claim.

## Finding

The ultra-narrow candidate passes both strict resource targets under exp_006's copied contract. It uses 79 LUTs and 34 FFs, compared with exp_006's 112 LUTs and 51 FFs, while retaining 0 DSPs and reducing latency from 3 cycles to 2 cycles. Active MSE is 4.6883068405997194e-05 and full MSE is 2.9309071542262345e-06. This establishes a lower-resource GELU candidate under the matched limits, not a general optimum.

## Reproduction and verification

Run `bash experiments/exp_008_gelu_piecewise_linear_ultra_narrow/run.sh` from any directory. The script pins the frozen oracle hash, runs exhaustive simulation and place-and-route, checks every fixed predicate and source hash, reports both resource hypotheses separately, and removes build artifacts after success.
