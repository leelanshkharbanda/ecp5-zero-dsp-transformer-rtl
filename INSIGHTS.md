# Insights

## Evidence scope

The ledger contains ten passing experiments. Each measured 16-bit single-input operation covers all 65,536 signed Q8.8 inputs and reports active-range and full-range FP64 MSE. The values below come from the corresponding verified `metrics.json` files.

## Measured activation frontiers

| Operation | Candidate | LUT | FF | DSP | Fmax MHz | Latency cycles | Active MSE | Full MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GELU | `exp_001_gelu_piecewise_quadratic` | 156 | 71 | 0 | 42.46104049682617 | 3 | 3.18598019683282e-05 | 1.9917237650183197e-06 |
| GELU | `exp_002_gelu_shift_add_polynomial` | 936 | 111 | 0 | 99.00989532470703 | 3 | 8.091800242909487e-06 | 5.058609862548855e-07 |
| GELU | `exp_004_gelu_piecewise_linear` | 134 | 61 | 0 | 92.91090393066406 | 3 | 1.4368495114337762e-05 | 8.982501904822055e-07 |
| GELU | `exp_006_gelu_piecewise_linear_narrow` | 112 | 51 | 0 | 59.171600341796875 | 3 | 6.978275782625264e-05 | 4.362487164522661e-06 |
| GELU | `exp_008_gelu_piecewise_linear_ultra_narrow` | 79 | 34 | 0 | 49.81816482543945 | 2 | 4.6883068405997194e-05 | 2.9309071542262345e-06 |
| SiLU | `exp_003_silu_piecewise_quadratic` | 228 | 82 | 0 | 36.65151596069336 | 3 | 5.7560152152067276e-05 | 3.630134750947924e-06 |
| SiLU | `exp_005_silu_piecewise_linear` | 211 | 61 | 0 | 85.80008697509766 | 3 | 4.137895807156859e-05 | 2.618563215489502e-06 |
| SiLU | `exp_007_silu_piecewise_linear_narrow` | 151 | 51 | 0 | 50.06759262084961 | 3 | 7.478062003115406e-05 | 4.706676756877772e-06 |
| SiLU | `exp_009_silu_piecewise_linear_ultra_narrow` | 113 | 34 | 0 | 48.797149658203125 | 2 | 8.594727284559059e-05 | 5.404762947379886e-06 |

The GELU resource frontier is `exp_008_gelu_piecewise_linear_ultra_narrow` at 79 LUTs and 34 FFs. The SiLU resource frontier is `exp_009_silu_piecewise_linear_ultra_narrow` at 113 LUTs and 34 FFs. Both use 0 DSPs and 2-cycle latency.

The GELU accuracy frontier is `exp_002_gelu_shift_add_polynomial` at 8.091800242909487e-06 active MSE and 5.058609862548855e-07 full MSE, but it uses 936 LUTs. For SiLU, `exp_005_silu_piecewise_linear` has lower LUT, FF, and MSE values than `exp_003_silu_piecewise_quadratic` under the copied contract. The narrow SiLU candidate trades higher MSE for fewer resources.

## Polynomial comparison

The matched GELU comparison uses the same FP64 reference, Q8.8 format, target, package, frequency constraint, seed, and error limits. The polynomial uses 936 LUTs versus 156 LUTs for the piecewise-quadratic candidate. Both use 0 DSPs and 3 cycles.

The polynomial lowers active MSE from 3.18598019683282e-05 to 8.091800242909487e-06 and full MSE from 1.9917237650183197e-06 to 5.058609862548855e-07. Its explicit shift-add multipliers and coefficient adders cost more LUTs. The later piecewise-linear candidates reach 134 LUTs and 112 LUTs, so the polynomial is an accuracy option rather than the resource frontier.

## Precision tradeoff

For GELU, `exp_004_gelu_piecewise_linear` uses 134 LUTs and 61 FFs with 1.4368495114337762e-05 active MSE and 8.982501904822055e-07 full MSE. `exp_006_gelu_piecewise_linear_narrow` uses 112 LUTs and 51 FFs with 6.978275782625264e-05 active MSE and 4.362487164522661e-06 full MSE. `exp_008_gelu_piecewise_linear_ultra_narrow` uses 79 LUTs and 34 FFs with 4.6883068405997194e-05 active MSE and 2.9309071542262345e-06 full MSE.

For SiLU, `exp_005_silu_piecewise_linear` uses 211 LUTs and 61 FFs with 4.137895807156859e-05 active MSE and 2.618563215489502e-06 full MSE. `exp_007_silu_piecewise_linear_narrow` uses 151 LUTs and 51 FFs with 7.478062003115406e-05 active MSE and 4.706676756877772e-06 full MSE. `exp_009_silu_piecewise_linear_ultra_narrow` uses 113 LUTs and 34 FFs with 8.594727284559059e-05 active MSE and 5.404762947379886e-06 full MSE.

All six candidates use 0 DSPs. The four earlier piecewise-linear candidates use 3 cycles. `exp_008` and `exp_009` use 2 cycles. The narrow RTL reduces correction and active arithmetic widths, then registers the input before the arithmetic. `exp_008` uses five segments and folds one slope into a threshold. `exp_009` transfers the Q1.5 correction and Q0.5 local-coordinate strategy to SiLU with eight segments and a 6.0 tail. These changes keep the external Q8.8 interface and remove full-width pipeline duplicates. The measurements support a resource-for-error tradeoff within the predeclared limits. They do not show that precision can shrink further without another accuracy cost.

## Timing evidence

Each Fmax value is one nextpnr route result for ECP5-25K, CABGA381, a 25.0 MHz constraint, and seed 1. No repeated-seed or repeated-route spread was collected. These values cannot rank candidate speed.

The first `exp_006` schedule placed the arithmetic outside the interior register path, so its timing result did not measure the datapath. The final schedule and its fresh `metrics.json` supersede that run. `exp_008` and `exp_009` place the arithmetic between their input and output registers, so their 2-cycle results time the datapath. Future timing claims need unchanged RTL, repeated routes, and a reported spread.

## Top 3 Buildable Post-Research Projects

1. Build a mode-selected GELU/SiLU core and test shared range reduction, interpolation, sign correction, and registers. Start from the verified separate RTL at `experiments/exp_008_gelu_piecewise_linear_ultra_narrow/rtl/gelu_piecewise_linear_ultra_narrow.sv` and `experiments/exp_009_silu_piecewise_linear_ultra_narrow/rtl/silu_piecewise_linear_ultra_narrow.sv`. Measurements verify only the separate single-input functions. A unified core, mode mux, multi-input schedule, resource total, latency, and accuracy remain unmeasured.

2. Build a Softmax exp and reciprocal datapath with explicit shift-add arithmetic and registered stages. Use `experiments/exp_002_gelu_shift_add_polynomial/rtl/gelu_shift_add_polynomial.sv` and `experiments/exp_008_gelu_piecewise_linear_ultra_narrow/rtl/gelu_piecewise_linear_ultra_narrow.sv` as verified implementation references. Their measurements cover GELU only. The exp input and output representation, full-range behavior, reciprocal zero and near-zero behavior, and Softmax error remain unmeasured.

3. Build an RMSNorm vector block around verified fixed-point activation stages. Candidate per-lane RTL is `experiments/exp_008_gelu_piecewise_linear_ultra_narrow/rtl/gelu_piecewise_linear_ultra_narrow.sv` and `experiments/exp_009_silu_piecewise_linear_ultra_narrow/rtl/silu_piecewise_linear_ultra_narrow.sv`. These files verify single-input GELU and SiLU behavior, not vector accumulation or normalization. RMSNorm vector coverage, LUT and FF counts, latency, and vector-level error remain unmeasured.
