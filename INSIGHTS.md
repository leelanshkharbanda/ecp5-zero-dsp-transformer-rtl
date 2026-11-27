# Insights

## Baseline evidence

Measured. The complete Verilator, Yosys, and nextpnr flow produced fresh baseline metrics and removed its build directory. The result is recorded in `experiments/exp_000_baseline/metrics.json`.

Measured. Exhaustive simulation covered 65,536 unique inputs and produced 32,768 unique outputs. The baseline has zero active and full MSE.

Inference. Input-dependent outputs and retained flip-flops rule out total datapath removal. The resource counts alone do not show which ECP5 control resources absorbed the ReLU sign logic.

## Timing requirement

Measured. The output-register-only attempt reached nextpnr without an achieved frequency because the design had no interior timing path.

Rule. Give timing baselines an internal register stage. A design with only input-to-register and register-to-output paths cannot validate register-to-register timing.

## Latency requirement

Measured. Extra idle clock edges in the first testbench made the apparent latency exceed the implemented pipeline depth.

Rule. Sample at the stage where the output first becomes valid. Keep a stability check, but exclude idle edges from latency.

## Piecewise-quadratic GELU

Measured. `exp_001_gelu_piecewise_quadratic` passes every fixed resource, accuracy, and latency predicate under the repaired oracle. Evidence is in `experiments/exp_001_gelu_piecewise_quadratic/metrics.json`.

Inference. Sign sharing, linear tails, a 6-bit local coordinate, and shift-add products can meet this candidate's active and full MSE limits without DSPs. The matched shift-add polynomial comparison appears below.

## Shift-add polynomial GELU

Measured. `exp_002_gelu_shift_add_polynomial` passes the copied active and full MSE limits with 0 DSPs and latency 3. Evidence is in `experiments/exp_002_gelu_shift_add_polynomial/metrics.json`.

Measured. The polynomial uses 936 LUTs, compared with exp_001's 156 LUTs. Both candidates use 0 DSPs and 3 cycles under the same oracle and target settings.

Inference. Explicit shift-add multipliers for the polynomial powers cost more LUTs than the piecewise-quadratic construction. The piecewise-quadratic unit is more LUT-efficient at the matched error limits. Lower polynomial MSE does not reverse the resource result.

## Piecewise-quadratic SiLU

Measured. `exp_003_silu_piecewise_quadratic` passes exp_001's copied active and full MSE limits with 228 LUTs, 82 FFs, 0 DSPs, and latency 3. Evidence is in `experiments/exp_003_silu_piecewise_quadratic/metrics.json`.

Inference. The low-LUT GELU construction transfers to SiLU when the positive approximation uses unit-interval quadratics, shares constants between signs, and switches to linear tails at `|x| = 8`. The SiLU unit costs more LUTs and FFs than exp_001's GELU unit. A unified SiLU/GELU datapath remains unmeasured.

## Piecewise-linear GELU

Measured. `exp_004_gelu_piecewise_linear` passes the strict sub-156-LUT hypothesis with 134 LUTs, 61 FFs, 0 DSPs, and latency 3. Active MSE is 1.4368495114337762e-05 and full MSE is 8.982501904822055e-07. Evidence is in `experiments/exp_004_gelu_piecewise_linear/metrics.json`.

Inference. Approximating `|x| - GELU(|x|)` instead of GELU directly keeps the interpolated values small. Four power-of-two segments, a 6-bit local coordinate, and constant shift-add slopes reduce the arithmetic width while preserving the copied error limits. The final 16-bit subtraction and tail mux remain. The measurement does not attribute individual LUT counts to those blocks.

## Piecewise-linear SiLU

Measured. `exp_005_silu_piecewise_linear` passes the strict sub-228-LUT hypothesis with 211 LUTs, 61 FFs, 0 DSPs, and latency 3. Active MSE is 4.137895807156859e-05 and full MSE is 2.618563215489502e-06. Evidence is in `experiments/exp_005_silu_piecewise_linear/metrics.json`.

Inference. Approximating `z - SiLU(z)` keeps the interpolated correction small. Five power-of-two segments, a 6-bit local coordinate, and constant shift-add slopes meet the copied limits with fewer LUTs than the piecewise-quadratic SiLU unit. The identity `SiLU(-z) = -d(z)` shares the correction between signs. The final 16-bit subtraction and tail mux remain. The measurement does not attribute individual LUT counts to those blocks.

## Narrow piecewise-linear GELU

Measured. `exp_006_gelu_piecewise_linear_narrow` passes both strict resource targets with 112 LUTs, 51 FFs, 0 DSPs, 59.171600341796875 MHz, and latency 3. Active MSE is 6.978275782625264e-05 and full MSE is 4.362487164522661e-06. Evidence is in `experiments/exp_006_gelu_piecewise_linear_narrow/metrics.json`.

Inference. A signed Q2.5 7-bit correction and 11-bit active arithmetic retain the copied error limits. Registering the input before the arithmetic removes the duplicate full-width magnitude pipeline. The measured 51 FFs match one 16-bit input register, two 16-bit result registers, and three valid registers. The run does not attribute individual LUT counts to each block.

## Narrow piecewise-linear SiLU

Measured. `exp_007_silu_piecewise_linear_narrow` passes both strict resource targets with 151 LUTs, 51 FFs, 0 DSPs, 50.06759262084961 MHz, and latency 3. Active MSE is 7.478062003115406e-05 and full MSE is 4.706676756877772e-06. Evidence is in `experiments/exp_007_silu_piecewise_linear_narrow/metrics.json`.

Inference. A signed Q2.6 8-bit correction and 12-bit active arithmetic retain the copied SiLU error limits. Registering the input before the arithmetic removes the duplicate full-width magnitude pipeline. The measured 51 FFs match one 16-bit input register, two 16-bit result registers, and three valid registers. The run does not attribute individual LUT counts to each block.

## LUT accounting

Rule. Read the final Yosys mapped statistics and count both generic `LUT4` and `TRELLIS_COMB` cells. Input-dependent outputs and nonzero mapped LUT and FF counts distinguish a working datapath from an empty or constant netlist.

## Research status

Four GELU candidates and three SiLU candidates have passed their absolute predicates. The GELU frontier is exp_006's narrow piecewise-linear unit at 112 LUTs and 51 FFs. The SiLU frontier is exp_007's narrow piecewise-linear unit at 151 LUTs and 51 FFs. The SiLU results establish three separate constructions, not a shared SiLU/GELU unit. Softmax and RMSNorm remain unmeasured.
