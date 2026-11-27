# GELU piecewise-linear experiment

## Hypothesis and fixed predicate

A signed Q8.8 piecewise-linear GELU unit can meet exp_001's copied accuracy and timing contract with strictly fewer than 156 LUTs, no DSPs, and no more than 3 cycles. This predicate was declared before candidate RTL implementation.

| Quantity | Predeclared limit | Fresh measurement |
| --- | --- | --- |
| Exhaustive coverage | all 65,536 signed Q8.8 inputs, including all 4,097 inputs in `[-8, +8]` | 65,536 |
| Active MSE, `[-8, +8]` | at most 0.0001 | 1.4368495114337762e-05 |
| Full MSE, signed Q8.8 range | at most 0.00001 | 8.982501904822055e-07 |
| Maximum absolute error, either range | at most 8 Q8.8 codes | 0.01805855591222505 in both ranges |
| LUT | strictly fewer than 156 | 134 |
| FF | at most 128 | 61 |
| DSP | exactly 0 | 0 |
| Latency | at most 3 cycles, with identical minimum and maximum | 3 cycles |
| Fmax | at least 25.0 MHz | 92.91090393066406 MHz |
| Live datapath | more than one output code | 32,765 |

The reference is exp_001's FP64 tanh-GELU formula. The target is ECP5-25K in CABGA381 with a 25.0 MHz constraint and nextpnr seed 1. Each EDA call has a 60-second timeout. A verified run must exit 0, match every source hash, and leave no build artifacts.

The LUT threshold tests the hypothesis. An otherwise verified result at or above 156 LUTs remains a valid negative finding and is recorded rather than discarded.

## Construction

Let `z = |x|` and `d(z) = z - GELU(z)`. Four lines approximate `d` on `[0, 0.5]`, `[0.5, 1]`, `[1, 2]`, and `[2, 4]`. The tails use `d = 0` for `z >= 4`. The identities `GELU(x) = x - d(x)` and `GELU(-x) = -d(x)` share one positive-magnitude approximation between signs.

Each segment uses a 6-bit normalized local coordinate. The slope coefficients are 40, 1, -30, and -9 in Q6. Explicit shift-add expressions implement those constant products. A signed correction datapath feeds one output subtraction, followed by tail selection. Three register stages produce the result.

## Test seam and negative control

The public seam is the 16-bit signed input, 16-bit signed output, valid handshake, and first-valid latency of `gelu_piecewise_linear`. The exhaustive testbench checks every output against an independent C++ FP64 reference and the copied absolute error bound. The frozen oracle independently recomputes both MSE values with `reference.py` and checks complete input coverage.

The harness rejected a passthrough stub before the datapath was installed. The final RTL also required explicit signed width selection and highest-set-bit segment decoding. Those fixes changed width handling and segment selection, not the reference, limits, coverage, or oracle.

## Fresh oracle result

`run.sh` exited 0 and generated `metrics.json` at `2026-11-27T03:54:03Z`. The frozen oracle SHA-256 is `28d81d5b3c3fc6d38bcd7b995fadb3659b4643544d7df9b80c4308a10409e812`. All RTL, testbench, and reference hashes match the files used by the run. Tool versions and commands are recorded in `metrics.json`.

Simulation covered 65,536 unique inputs and produced 32,765 unique outputs. Outputs range from -43 to 32767 raw codes. Every vector reports latency 3. Both copied MSE limits and the copied absolute error bound pass. The oracle's 20 regression tests also pass under `unittest`.

## Explain the number

Measured. The 32,765 unique outputs and the negative-to-positive output range show that the output depends on the input. Total datapath removal and folding the output to a constant cannot explain this result. The nonzero mapped LUT and FF counts also show retained combinational and sequential logic. Constant subexpressions can fold without removing the varying GELU datapath.

Inference. The correction stays small, so segment intercepts, slope products, and the correction register need fewer bits than a direct positive-GELU interpolator. The final stage still subtracts the correction from a 16-bit magnitude and selects the sign and tail. The measured `DSP=0` agrees with the explicit shift-add construction.

The run does not isolate the LUT contribution of each block. It therefore does not prove which block limits the measured 134 LUTs. The three explicit register stages account for latency 3. The testbench samples the first valid output, and the oracle reports the same minimum and maximum latency for every vector.

Fmax is one routed result for the recorded package, constraint, and seed. No run-to-run spread was collected, so this is not a comparative speed claim.

## Finding

The piecewise-linear correction construction passes the strict sub-156-LUT hypothesis under exp_001's copied contract. It uses 134 LUTs, compared with exp_001's 156 LUTs, while retaining 0 DSPs and 3-cycle latency. This establishes a lower-LUT GELU candidate under the matched error limits, not a general optimum for piecewise-linear GELU.

## Reproduction and verification

Run `bash experiments/exp_004_gelu_piecewise_linear/run.sh` from any directory. The script pins the frozen oracle hash, runs exhaustive simulation and place-and-route, checks every fixed predicate and source hash, reports the LUT hypothesis separately, and removes build artifacts after success.

The final directory contains no `obj_dir`, VCD, or Python cache.
