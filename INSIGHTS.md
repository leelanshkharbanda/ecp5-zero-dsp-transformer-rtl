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

Inference. Sign sharing, linear tails, a 6-bit local coordinate, and shift-add products can meet this candidate's active and full MSE limits without DSPs. The run does not show a LUT saving against a shift-add polynomial unit. That comparator has not run.

## LUT accounting

Rule. Read the final Yosys mapped statistics and count both generic `LUT4` and `TRELLIS_COMB` cells. Input-dependent outputs and nonzero mapped LUT and FF counts distinguish a working datapath from an empty or constant netlist.

## Research status

Open. One GELU candidate has passed its absolute predicate. Its comparison with a shift-add polynomial unit remains open, and the other Transformer operations remain unmeasured.
