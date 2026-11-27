# GELU piecewise-linear narrow experiment

## Hypothesis and fixed predicate

A narrower internal datapath can preserve exp_004's external signed Q8.8 GELU interface and fixed accuracy contract with strictly fewer than 134 LUTs and strictly fewer than 61 FFs. This predicate and the internal format were declared before candidate RTL implementation.

| Quantity | Predeclared limit |
| --- | --- |
| Exhaustive coverage | all 65,536 signed Q8.8 inputs, including all 4,097 inputs in `[-8, +8]` |
| Active MSE, `[-8, +8]` | at most 0.0001 |
| Full MSE, signed Q8.8 range | at most 0.00001 |
| Maximum absolute error, either range | at most 8 Q8.8 codes |
| LUT | strictly fewer than 134 |
| FF | strictly fewer than 61 |
| DSP | exactly 0 |
| Latency | at most 3 cycles, with identical minimum and maximum |
| Fmax | at least 25.0 MHz |
| Live datapath | more than one output code |

The independent FP64 reference, ECP5-25K target, CABGA381 package, 25.0 MHz constraint, nextpnr seed 1, and 60-second EDA timeout match exp_004. A verified run that meets every fixed gate but misses either resource target is a valid negative finding.

## Narrow fixed-point declaration

The external input and output remain signed Q8.8. The combinational magnitude remains 16 bits so every signed input code and both linear tails retain full coverage. For `|x| < 4`, the local coordinate is unsigned Q0.6 with 6 bits. Segment intercepts and slope coefficients are signed Q2.5 with 7 bits. Their product is signed Q2.11 with 13 bits. Adding 63 and keeping the upper 7 bits rounds the slope term upward by less than one signed Q2.5 code. The correction is signed Q2.5 with 7 bits, so its output-scale step is 8 Q8.8 codes. Positive active outputs use a 10-bit magnitude and an 11-bit signed subtraction. Negative active outputs negate the shifted 7-bit correction in 11 bits. For `|x| >= 4`, the output is the original 16-bit input on the positive tail and zero on the negative tail.

The schedule uses one 16-bit input register, one 16-bit result register, and one 16-bit output register. It places the complete arithmetic between the input and result registers. Constant shift-add expressions implement the slope products without a DSP.

## Construction

Let `z = |x|` and `d(z) = z - GELU(z)`. Four lines approximate `d` on `[0, 0.5)`, `[0.5, 1)`, `[1, 2)`, and `[2, 4)`. The signed Q2.5 intercept and slope pairs are `(0, 5)`, `(5, -1)`, `(5, -4)`, and `(1, -2)`. Shift-add expressions form the products. Adding 63 before the 6-bit shift rounds each slope term upward by less than one correction code.

The identities `GELU(x) = x - d(x)` and `GELU(-x) = -d(x)` share the correction between signs. For `z >= 4`, the positive tail returns `x` and the negative tail returns zero. The pipeline carries one full-width input and two full-width results, not a duplicate magnitude path. Arithmetic lies between the input and result registers, so nextpnr times the datapath rather than routing-only stage paths. Three valid registers match the data stages. No multiplier is instantiated.

## Test seam and negative control

The public seam is the 16-bit signed input, 16-bit signed output, valid handshake, and first-valid latency of `gelu_piecewise_linear_narrow`. The exhaustive testbench checks every output against an independent C++ FP64 reference and the copied absolute error bound. The frozen oracle independently recomputes both MSE values with `reference.py` and checks complete input coverage.

Before the datapath was installed, a three-cycle input-dependent passthrough stub failed the exact GELU accuracy symptom. The first reported mismatch was input raw code 19, expected code 10, actual code 19. The harness then reported `exhaustive accuracy limit failed`. The stub's data and valid pipelines both had three cycles, so stale data did not cause the rejection.

The first candidate compile stopped on two width warnings. The slope product needed a 13-bit left operand, and the positive result needed a 5-bit sign extension above its 11-bit value. Those width fixes changed neither the reference nor the limits, coverage, or oracle.

An initial schedule put all arithmetic before the first register. Its interior paths carried only routing, so the reported Fmax did not time the datapath. The final schedule registers the input first and places the arithmetic between the input and result registers. The fresh result below supersedes that timing run.

## Fresh oracle result

`run.sh` exited 0 and generated `metrics.json` at `2026-11-27T04:49:10Z`. The frozen oracle SHA-256 is `28d81d5b3c3fc6d38bcd7b995fadb3659b4643544d7df9b80c4308a10409e812`. All RTL, testbench, and reference hashes match the files used by the run. Tool versions and commands are recorded in `metrics.json`.

| Quantity | Predeclared limit | Fresh measurement |
| --- | --- | --- |
| Exhaustive coverage | all 65,536 signed Q8.8 inputs | 65,536 |
| Active MSE, `[-8, +8]` | at most 0.0001 | 6.978275782625264e-05 |
| Full MSE, signed Q8.8 range | at most 0.00001 | 4.362487164522661e-06 |
| Maximum absolute error, either range | at most 8 Q8.8 codes | 0.027567114206139727 in both ranges |
| LUT | strictly fewer than 134 | 112 |
| FF | strictly fewer than 61 | 51 |
| DSP | exactly 0 | 0 |
| Latency | at most 3 cycles, with identical minimum and maximum | 3 cycles |
| Fmax | at least 25.0 MHz | 59.171600341796875 MHz |
| Live datapath | more than one output code | 32,739 |

Simulation produced 32,739 unique outputs from -40 to 32767 raw codes. Every vector reports latency 3. Both copied MSE limits and the copied absolute error bound pass. The oracle's 20 regression tests also pass under `unittest`.

## Explain the number

Measured. The 32,739 unique outputs and the negative-to-positive output range show that the output depends on the input. Total datapath removal and constant folding cannot explain this result. The nonzero mapped LUT and FF counts also show retained combinational and sequential logic.

Inference. The 51 measured FFs match one 16-bit input register, two 16-bit result registers, and three valid registers. This schedule removes the duplicate full-width magnitude path while keeping three cycles. The 7-bit correction and 11-bit active arithmetic reduce the combinational width. Arithmetic lies between the input and result registers, so the reported Fmax times the datapath rather than a routing-only stage path. The run does not isolate each block's LUT contribution, so it does not prove which block limits the measured 112 LUTs.

The measured `DSP=0` agrees with the shift-add construction. Fmax is one routed result for the recorded package, constraint, and seed. No run-to-run spread was collected, so this is not a comparative speed claim.

## Finding

The narrow candidate passes both strict resource targets under exp_004's copied contract. It uses 112 LUTs and 51 FFs, compared with exp_004's 134 LUTs and 61 FFs, while retaining 0 DSPs and 3-cycle latency. Active MSE is 6.978275782625264e-05 and full MSE is 4.362487164522661e-06. This establishes a lower-resource GELU candidate under the matched limits, not a general optimum.

## Reproduction and verification

Run `bash experiments/exp_006_gelu_piecewise_linear_narrow/run.sh` from any directory. The script pins the frozen oracle hash, runs exhaustive simulation and place-and-route, checks every fixed predicate and source hash, reports both resource hypotheses separately, and removes build artifacts after success.

The final directory contains no `obj_dir`, VCD, or Python cache.
