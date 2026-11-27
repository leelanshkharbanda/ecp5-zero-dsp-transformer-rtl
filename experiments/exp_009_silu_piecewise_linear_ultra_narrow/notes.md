# SiLU piecewise-linear ultra-narrow experiment

## Hypothesis and fixed predicate

A narrower correction and local-coordinate datapath can preserve exp_007's external signed Q8.8 SiLU interface and copied accuracy contract with strictly fewer than 151 LUTs, strictly fewer than 51 FFs, and latency no greater than 2 cycles. This predicate and the internal format are declared before candidate RTL implementation.

| Quantity | Predeclared limit |
| --- | --- |
| Exhaustive coverage | all 65,536 signed Q8.8 inputs, including all 4,097 inputs in `[-8, +8]` |
| Active MSE, `[-8, +8]` | at most 0.0001 |
| Full MSE, signed Q8.8 range | at most 0.00001 |
| Maximum absolute error, either range | at most 8 Q8.8 codes |
| LUT | strictly fewer than 151 |
| FF | strictly fewer than 51 |
| DSP | exactly 0 |
| Latency | at most 2 cycles, with identical minimum and maximum |
| Fmax | at least 25.0 MHz |
| Live datapath | more than one output code |

The independent FP64 reference, ECP5-25K target, CABGA381 package, 25.0 MHz constraint, nextpnr seed 1, and 60-second EDA timeout match exp_007. A verified run that meets every fixed gate but misses a resource or latency target is a valid negative finding.

## Ultra-narrow fixed-point declaration

The external input and output remain signed Q8.8. The combinational magnitude is unsigned 16-bit two's-complement negation, so `-32768` retains magnitude `32768`. The correction region is `|x| < 6`. For `x >= 6`, the positive tail returns `x`. For `x <= -6`, the negative tail returns zero.

Each segment uses an unsigned 5-bit Q0.5 local coordinate. For raw magnitude `m` and segment base `b`, the coordinate is `t = floor((m - b) / 8)`, with real value `t / 32`. Every segment is at most 1.0 wide, so `t` does not exceed 31. Slope coefficients are signed 6-bit Q1.5. Intercepts are signed 6-bit Q1.5. The slope product has mathematical format Q1.10 and is evaluated in a signed 12-bit container. The intercept is shifted left by 5 to align with that product. Adding 16 and taking the upper 6 bits rounds the complete line to signed Q1.5, with ties toward positive infinity. The 6-bit correction is shifted left by 3, so its output-scale step is 8 Q8.8 codes. Active positive and negative arithmetic uses signed 12 bits.

## Segments and coefficients

Let `z = |x|` and `d(z) = z - SiLU(z)`. Eight lines approximate `d`. The identities `SiLU(z) = z - d(z)` and `SiLU(-z) = -d(z)` share one correction between signs.

| Segment | Raw magnitude bounds | Real magnitude bounds | Base | Q1.5 intercept | Q1.5 slope |
| --- | --- | --- | --- | --- | --- |
| 0 | `[0, 64)` | `[0, 0.25)` | 0 | 0 | 16 |
| 1 | `[64, 192)` | `[0.25, 0.75)` | 64 | 4 | 8 |
| 2 | `[192, 384)` | `[0.75, 1.5)` | 192 | 8 | 2 |
| 3 | `[384, 640)` | `[1.5, 2.5)` | 384 | 9 | -3 |
| 4 | `[640, 832)` | `[2.5, 3.25)` | 640 | 6 | -3 |
| 5 | `[832, 1024)` | `[3.25, 4.0)` | 832 | 4 | -3 |
| 6 | `[1024, 1280)` | `[4.0, 5.0)` | 1024 | 2 | -1 |
| 7 | `[1280, 1536)` | `[5.0, 6.0)` | 1280 | 1 | 0 |
| Tail | `[1536, 32768]` | `[6.0, 128.0]` | none | 0 | 0 |

The nonzero slopes use one or two shifted copies of the local coordinate. No multiplier is instantiated. The schedule uses one 16-bit input register, one 16-bit output register, and two valid registers. Complete arithmetic lies between the input and output registers, giving a 2-cycle data path without a duplicate full-width magnitude pipeline.

## Test seam and negative control

The public seam is the 16-bit signed input, 16-bit signed output, valid handshake, and first-valid latency of `silu_piecewise_linear_ultra_narrow`. The exhaustive testbench checks every output against an independent C++ FP64 SiLU reference and the copied absolute error bound. The frozen oracle independently recomputes both MSE values with `reference.py` and checks complete input coverage.

The reference, testbench, and runner are written before the datapath. An aligned 2-cycle input-dependent passthrough stub must fail the SiLU accuracy check before the candidate datapath replaces it.

Before the datapath was installed, the aligned 2-cycle passthrough stub failed the intended accuracy check. The first reported mismatch was input raw code 18, expected code 9, actual code 18, with latency 2. The testbench then reported `exhaustive accuracy limit failed`. The data and valid pipelines both had two cycles, so stale data did not cause the rejection.

## Fresh oracle result

`run.sh` exited 0 and generated `metrics.json` at `2026-11-27T07:06:04Z`. The frozen oracle SHA-256 is `28d81d5b3c3fc6d38bcd7b995fadb3659b4643544d7df9b80c4308a10409e812`. All RTL, testbench, and reference hashes match the files used by the run. Tool versions and commands are recorded in `metrics.json`.

| Quantity | Predeclared limit | Fresh measurement |
| --- | --- | --- |
| Exhaustive coverage | all 65,536 signed Q8.8 inputs | 65,536 |
| Active MSE, `[-8, +8]` | at most 0.0001 | 8.594727284559059e-05 |
| Full MSE, signed Q8.8 range | at most 0.00001 | 5.404762947379886e-06 |
| Maximum absolute error, either range | at most 8 Q8.8 codes | 0.02754041421009347 in both ranges |
| LUT | strictly fewer than 151 | 113 |
| FF | strictly fewer than 51 | 34 |
| DSP | exactly 0 | 0 |
| Latency | at most 2 cycles, with identical minimum and maximum | 2 cycles |
| Fmax | at least 25.0 MHz | 48.797149658203125 MHz |
| Live datapath | more than one output code | 32,705 |

Simulation produced 32,705 unique outputs from -72 to 32767 raw codes. Every vector reports latency 2. Both copied MSE limits and the copied absolute error bound pass. The oracle's 20 regression tests also pass under `unittest`.

## Explain the number

Measured. The 32,705 unique outputs and the negative-to-positive output range show that the output depends on the input. Total datapath removal and constant folding cannot explain this result. The nonzero mapped LUT and FF counts also show retained combinational and sequential logic.

Measured. The 34 FFs match one 16-bit input register, one 16-bit output register, and two valid registers. Complete arithmetic lies between the input and output registers, so the reported Fmax times the datapath rather than a routing-only stage path.

Inference. Remaining LUT work includes eight-way segment selection, base selection, the 11-bit local offset, constant shift-add slopes, line addition and rounding, 12-bit sign correction, and tail selection. The 6-bit correction sets an 8-code output step. The oracle reports total mapped LUTs and does not isolate each block, so this run cannot name a single measured LUT limiter.

The measured `DSP=0` agrees with the shift-add construction. Fmax is one routed result for the recorded package, constraint, and seed. No run-to-run spread was collected, so this is not a comparative speed claim.

## Finding

The ultra-narrow candidate passes every strict resource and latency target under exp_007's copied contract. It uses 113 LUTs and 34 FFs compared with exp_007's 151 LUTs and 51 FFs, while retaining 0 DSPs and reducing latency from 3 cycles to 2 cycles. Active MSE is 8.594727284559059e-05 and full MSE is 5.404762947379886e-06. This is the new measured SiLU resource and latency frontier under the copied limits, not a general optimum.

## Reproduction and verification

Run `bash experiments/exp_009_silu_piecewise_linear_ultra_narrow/run.sh` from any directory. The script pins the frozen oracle hash, runs exhaustive simulation and place-and-route, checks every fixed predicate and source hash, reports all three hypotheses separately, and removes build artifacts after success.

The final directory contains no `obj_dir`, VCD, or Python cache.
