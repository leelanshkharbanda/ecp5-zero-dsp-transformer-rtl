# Insights

## Evidence scope

The ledger contains sixteen passing experiments. Exp_000 through exp_009 measure 16-bit single-input operations over all 65,536 signed Q8.8 inputs and report active-range and full-range FP64 MSE. Exp_010 repeats the exp_008 GELU datapath with synchronous reset, exhaustive back-to-back II=1 evidence, DWMSE, and three routed seeds. Exp_011 repeats the exp_009 SiLU datapath under the same audit contract. Exp_013 measures one runtime mode-selected GELU/SiLU core over all 65,536 inputs per mode and a 131,072-record interleaved II=1 stream. Exp_021 measures uniform-grid ROM-interpolated Q6.10 SiLU over all 65,536 signed inputs with synchronous reset, II=1, and an independent mapped audit. Exp_022 measures uniform-grid ROM-interpolated Q6.10 GELU under the same exhaustive contract. Exp_023 measures one shared Q6.10 GELU/SiLU datapath with mode-selected ROM contents under the multi-mode oracle. The values below come from the corresponding verified `metrics.json` files.

## Measured activation frontiers

| Operation | Candidate | LUT | FF | DSP | Fmax MHz | Latency cycles | Active MSE | Full MSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GELU | `exp_001_gelu_piecewise_quadratic` | 156 | 71 | 0 | 42.46104049682617 | 3 | 3.18598019683282e-05 | 1.9917237650183197e-06 |
| GELU | `exp_002_gelu_shift_add_polynomial` | 936 | 111 | 0 | 99.00989532470703 | 3 | 8.091800242909487e-06 | 5.058609862548855e-07 |
| GELU | `exp_004_gelu_piecewise_linear` | 134 | 61 | 0 | 92.91090393066406 | 3 | 1.4368495114337762e-05 | 8.982501904822055e-07 |
| GELU | `exp_006_gelu_piecewise_linear_narrow` | 112 | 51 | 0 | 59.171600341796875 | 3 | 6.978275782625264e-05 | 4.362487164522661e-06 |
| GELU | `exp_008_gelu_piecewise_linear_ultra_narrow` | 79 | 34 | 0 | 49.81816482543945 | 2 | 4.6883068405997194e-05 | 2.9309071542262345e-06 |
| GELU | `exp_010_gelu_q88_timing_audit` | 80 | 34 | 0 | 50.976192474365234 | 1 | 4.6883068405997194e-05 | 2.9309071542262345e-06 |
| GELU Q6.10 | `exp_022_gelu_q610_rom_interp` | 123 | 34 | 0 | 60.7459602355957 | 1 | 5.643250445141283e-07 | 1.41089872045349e-07 |
| SiLU | `exp_003_silu_piecewise_quadratic` | 228 | 82 | 0 | 36.65151596069336 | 3 | 5.7560152152067276e-05 | 3.630134750947924e-06 |
| SiLU | `exp_005_silu_piecewise_linear` | 211 | 61 | 0 | 85.80008697509766 | 3 | 4.137895807156859e-05 | 2.618563215489502e-06 |
| SiLU | `exp_007_silu_piecewise_linear_narrow` | 151 | 51 | 0 | 50.06759262084961 | 3 | 7.478062003115406e-05 | 4.706676756877772e-06 |
| SiLU | `exp_009_silu_piecewise_linear_ultra_narrow` | 113 | 34 | 0 | 48.797149658203125 | 2 | 8.594727284559059e-05 | 5.404762947379886e-06 |
| SiLU | `exp_011_silu_q88_timing_audit` | 112 | 34 | 0 | 49.62779235839844 | 1 | 8.594727284559059e-05 | 5.404762947379886e-06 |
| SiLU Q6.10 | `exp_021_silu_q610_rom_interp` | 151 | 34 | 0 | 57.09392166137695 | 1 | 1.173643018944515e-06 | 4.207454387702731e-07 |
| GELU and SiLU Q6.10 | `exp_023_unified_gelu_silu_q610` | 231 | 35 | 0 | 55.7196159362793 | 1 | 8.555946819951857e-07 | 2.7757011366901384e-07 |

The Q8.8 GELU resource frontier is `exp_008_gelu_piecewise_linear_ultra_narrow` at 79 LUTs and 34 FFs, but its MaxAE remains above 0.005. The ML-safe Q6.10 GELU candidate is `exp_022_gelu_q610_rom_interp` at 123 LUTs and 34 FFs. The Q8.8 SiLU resource frontier is `exp_011_silu_q88_timing_audit` at 112 LUTs and 34 FFs. All three use 0 DSPs. The legacy exp_008 and exp_009 testbenches report 2 cycles. The streaming audits report 1 cycle for the same two-register schedule because they measure output cycle minus acceptance cycle.

The Q8.8 GELU accuracy frontier is `exp_002_gelu_shift_add_polynomial` at 8.091800242909487e-06 active MSE and 5.058609862548855e-07 full MSE, but it uses 936 LUTs. Under the Q6.10 oracle, `exp_022_gelu_q610_rom_interp` reaches 5.643250445141283e-07 active MSE and 1.41089872045349e-07 full MSE with MaxAE 0.004028964062792. The formats and references differ, so these values do not rank Q8.8 against Q6.10. For SiLU, `exp_005_silu_piecewise_linear` has lower LUT, FF, and MSE values than `exp_003_silu_piecewise_quadratic` under the copied contract. The narrow SiLU candidate trades higher MSE for fewer resources.

## Polynomial comparison

The matched GELU comparison uses the same FP64 reference, Q8.8 format, target, package, frequency constraint, seed, and error limits. The polynomial uses 936 LUTs versus 156 LUTs for the piecewise-quadratic candidate. Both use 0 DSPs and 3 cycles.

The polynomial lowers active MSE from 3.18598019683282e-05 to 8.091800242909487e-06 and full MSE from 1.9917237650183197e-06 to 5.058609862548855e-07. Its explicit shift-add multipliers and coefficient adders cost more LUTs. The later piecewise-linear candidates reach 134 LUTs and 112 LUTs, so the polynomial is an accuracy option rather than the resource frontier.

## Precision tradeoff

For GELU, `exp_004_gelu_piecewise_linear` uses 134 LUTs and 61 FFs with 1.4368495114337762e-05 active MSE and 8.982501904822055e-07 full MSE. `exp_006_gelu_piecewise_linear_narrow` uses 112 LUTs and 51 FFs with 6.978275782625264e-05 active MSE and 4.362487164522661e-06 full MSE. `exp_008_gelu_piecewise_linear_ultra_narrow` uses 79 LUTs and 34 FFs with 4.6883068405997194e-05 active MSE and 2.9309071542262345e-06 full MSE.

For SiLU, `exp_005_silu_piecewise_linear` uses 211 LUTs and 61 FFs with 4.137895807156859e-05 active MSE and 2.618563215489502e-06 full MSE. `exp_007_silu_piecewise_linear_narrow` uses 151 LUTs and 51 FFs with 7.478062003115406e-05 active MSE and 4.706676756877772e-06 full MSE. `exp_009_silu_piecewise_linear_ultra_narrow` uses 113 LUTs and 34 FFs with 8.594727284559059e-05 active MSE and 5.404762947379886e-06 full MSE.

All six candidates use 0 DSPs. The four earlier piecewise-linear candidates use 3 cycles. `exp_008` and `exp_009` use 2 cycles. The narrow RTL reduces correction and active arithmetic widths, then registers the input before the arithmetic. `exp_008` uses five segments and folds one slope into a threshold. `exp_009` transfers the Q1.5 correction and Q0.5 local-coordinate strategy to SiLU with eight segments and a 6.0 tail. These changes keep the external Q8.8 interface and remove full-width pipeline duplicates. The measurements support a resource-for-error tradeoff within the predeclared limits. They do not show that precision can shrink further without another accuracy cost.

## Reset and streaming audit

`exp_010_gelu_q88_timing_audit` preserves the exp_008 combinational datapath byte-for-byte and adds synchronous active-low reset on the valid registers. It passes all 65,536 accuracy inputs and a separate 65,536-input reverse burst with one acceptance per cycle, no idle cycles, no valid gaps, and in-flight reset clearing. The reset-safe version measures one more LUT than exp_008. FF count stays at 34 and DSP count stays at 0.

`exp_011_silu_q88_timing_audit` applies the same contract to exp_009. Its combinational datapath and declarations remain byte-for-byte unchanged. It passes both exhaustive phases and the in-flight reset check with 112 LUTs, 34 FFs, and 0 DSPs. The measured one-LUT decrease from exp_009 is not attributed to reset because the run does not isolate each block's mapped contribution.

The streaming profile reports latency as output cycle minus acceptance cycle. Exp_010 and exp_011 therefore report 1 cycle for the same two-register schedules that the legacy exp_008 and exp_009 testbenches reported as 2 cycles by counting the acceptance edge. The schedules did not change.

At a 100.0 MHz constraint, GELU seeds 1, 2, and 3 achieve 50.976192474365234 MHz, 50.382911682128906 MHz, and 51.6102409362793 MHz. The median is 50.976192474365234 MHz and the spread is 1.2273292541503906 MHz. SiLU seeds 1, 2, and 3 achieve 50.355003356933594 MHz, 49.62779235839844 MHz, and 48.969200134277344 MHz. The median is 49.62779235839844 MHz and the spread is 1.38580322265625 MHz. Neither audit declared an achieved-Fmax limit. Both critical paths run from the input register through activation arithmetic into the output register, so the results are not untimed-path artifacts.

GELU active MSE remains 4.6883068405997194e-05 and full MSE remains 2.9309071542262345e-06. Active DWMSE is 0.00012650115821159766 with sigma 1.5. MaxAE remains 0.024675350701685, above the 0.005 ML-safe target. SiLU active MSE remains 8.594727284559059e-05 and full MSE remains 5.404762947379886e-06. Active DWMSE is 9.616062486562985e-05 with sigma 1.5. MaxAE remains 0.02754041421009347, also above the 0.005 target. Reset and streaming compliance do not improve activation accuracy.

## Unified Q8.8 activation core

`exp_013_unified_gelu_silu_q88` shares sign folding, eight-segment decode, local coordinates, shift-add interpolation, line rounding, correction extraction, sign reconstruction, and output registers. Runtime mode selects coefficients and the tail threshold. The core measures 162 LUTs, 35 FFs, 0 DSPs, 1-cycle profile latency, and 49.72650146484375 MHz on one seed-1 route.

| Scope | Active MSE | Full MSE | Active MaxAE | Active DWMSE |
| --- | --- | --- | --- | --- |
| GELU | 4.126178364111407e-05 | 2.579491082422552e-06 | 0.021581331778909973 | 0.00010715101511810245 |
| SiLU | 8.554954763784106e-05 | 5.37989905309049e-06 | 0.02754041421009347 | 9.592530142895222e-05 |
| Aggregate | 6.340566563947754e-05 | 3.979695067756521e-06 | 0.02754041421009347 | 0.00010153815827352733 |

The hierarchy-preserved mux of separate audited cores measures 212 LUTs and 70 FFs. The shared candidate is smaller on both resources. Early mux controls without preserved hierarchy let Yosys merge duplicate instance logic and did not reject the resource gate. Separate RTL instances are not proof of separate mapped hardware.

The multi-mode oracle uses exact `erf` GELU, while exp_010 used a tanh reference. Copying exp_010 outputs under the new oracle slightly regressed GELU MSE and DWMSE. Retuned GELU coefficients on the shared coordinate remove that regression. SiLU keeps the audited slopes and changes two intercepts by one count, which improves MSE and DWMSE without increasing MaxAE. Worst MaxAE remains above the 0.005 ML-safe target, so the result is a resource finalist rather than an ML-safe finalist.

## Uniform-grid Q6.10 SiLU

`exp_021_silu_q610_rom_interp` tabulates the even SiLU correction on 64 uniform intervals over `[0, 8)`. A seven-bit value ROM and a signed five-bit delta ROM feed one four-bit fraction shift-add network. The design has no nonuniform segment decoder, no multiplication operator, and no inferred DSP. It measures 151 LUT4, 0 TRELLIS_COMB, 34 FFs, 0 DSPs, and 57.09392166137695 MHz on one seed-1 route.

The immutable Q6.10 oracle verifies all 65,536 inputs, 16,385 active inputs, synchronous reset, and a contiguous II=1 burst. Active MSE is 1.173643018944515e-06, full MSE is 4.207454387702731e-07, MaxAE is 0.0044251087806624345, and active DWMSE is 2.031681253174662e-06 with sigma 1.5. The independent audit reproduces the mapped counts and Fmax, proves no pre-mapping `$mul` or `$div`, and times a 17.514999978244305 ns register-to-register path.

The 151-LUT result is 167 LUTs below exp_020's rejected 318-LUT Q6.10 candidate. This supports the uniform-grid area premise under the fixed contract. It does not rank Q6.10 against Q8.8 because the scale and oracle differ. The one-seed Fmax has no spread and is not a speed comparison.

## Uniform-grid Q6.10 GELU

`exp_022_gelu_q610_rom_interp` tabulates the even GELU correction on 32 uniform intervals over `[0, 4)`. A six-bit value ROM and a signed five-bit delta ROM feed one four-bit fraction shift-add network. Exact ReLU tails start at magnitude 4. The design has no nonuniform segment decoder, no multiplication operator, and no inferred DSP. It measures 123 LUT4, 0 TRELLIS_COMB, 34 FFs, 0 DSPs, and 60.7459602355957 MHz on one seed-1 route.

The immutable Q6.10 oracle verifies all 65,536 inputs, 16,385 active inputs, synchronous reset, and a contiguous II=1 burst. Active MSE is 5.643250445141283e-07, full MSE is 1.41089872045349e-07, MaxAE is 0.004028964062792, and active DWMSE is 1.4614000705802626e-06 with sigma 1.5. The independent audit reproduces the mapped counts and Fmax, proves no pre-mapping `$mul` or `$div`, and times a 16.46199994534254 ns register-to-register path.

The first two candidates measured 196 and 168 LUTs. Halving the ROM depth saved 28 LUTs, but the fifth fraction bit still held the area gate. Returning to four fraction bits and fixing integer nodes within one code of FP64 round-to-nearest produced the 123-LUT pass. This supports the uniform-grid area premise under the fixed contract. The one-seed Fmax has no spread and is not a speed comparison. Downstream Transformer sensitivity remains unmeasured.

## Unified Q6.10 activation core

`exp_023_unified_gelu_silu_q610` shares one sign fold, one uniform index and fraction decode, one interpolation network, one rounding path, one correction extractor, one sign reconstruction path, one tail mux, and one output register set. Runtime mode selects the GELU or SiLU ROM contents and the tail threshold. The core measures 231 LUT4, 0 TRELLIS_COMB, 35 FFs, 0 DSPs, and 55.7196159362793 MHz on one seed-1 route.

| Scope | Active MSE | Full MSE | Active MaxAE | Active DWMSE |
| --- | --- | --- | --- | --- |
| GELU | 5.375463450458566e-07 | 1.3439478856775452e-07 | 0.004028964062792 | 1.3795237248127967e-06 |
| SiLU | 1.173643018944515e-06 | 4.207454387702731e-07 | 0.0044251087806624345 | 2.031681253174662e-06 |
| Aggregate | 8.555946819951857e-07 | 2.7757011366901384e-07 | 0.0044251087806624345 | 1.7056024889937295e-06 |

The 231-LUT core is 43 LUTs below the 274-LUT standalone sum and 9 LUTs below the strict gate. A hierarchy-preserved mux of the standalone cores measures 292 LUTs and 70 FFs. The shared candidate is smaller on both counted resources. Early control alignment used the current mode with the previous core output and failed II=1. Delaying the mux select by one stage fixed the control without changing the candidate.

Exp_022's single-mode oracle used an experiment-local `erfc` reference, while the multi-mode oracle uses built-in `erf`. Bit-identical GELU outputs showed a tiny active-MSE increase under the new reference. Two one-code GELU node changes removed that cross-oracle regression. GELU MSE and DWMSE improve, MaxAE stays unchanged, and SiLU matches exp_021 exactly.

The independent audit found 192 `$meminit_v2` cells and 4 `$memrd` cells for the four ROMs. It found no pre-mapping `$mul` or `$div`, no mapped multiplier, and no RTL multiplication operator. The worst timed path runs from `input_stage1_TRELLIS_FF_Q_5` to `y_TRELLIS_FF_Q_15` in 17.94699987024069 ns. The one-seed Fmax has no spread and is not a speed comparison. Downstream Transformer sensitivity remains open.

## Timing evidence

Exp_000 through exp_009 each report one nextpnr route for ECP5-25K, CABGA381, a 25.0 MHz constraint, and seed 1. Those runs have no repeated-seed spread and cannot rank candidate speed. Exp_010 uses a 100.0 MHz constraint and seeds 1, 2, and 3, so its values are not directly comparable with the legacy single-seed timings. The `q88_single_stream` profile passes `--timing-allow-fail` so a sub-constraint route still produces metrics. The `--freq` value remains the timing target.

The first `exp_006` schedule placed the arithmetic outside the interior register path, so its timing result did not measure the datapath. The final schedule and its fresh `metrics.json` supersede that run. `exp_008` and `exp_009` place the arithmetic between their input and output registers, so their 2-cycle results time the datapath. Future timing claims need unchanged RTL, repeated routes, and a reported spread.

## Top 3 Buildable Post-Research Projects

1. Validate the unified Q8.8 core in the downstream PyTorch sensitivity check. Export its exact bit-level tables from `experiments/exp_013_unified_gelu_silu_q88/`. Its resource and streaming behavior are measured, but worst MaxAE remains above 0.005, so treat it as a resource finalist rather than an ML-safe finalist.

2. Build a Softmax exp and reciprocal datapath with explicit shift-add arithmetic and registered stages. Use `experiments/exp_002_gelu_shift_add_polynomial/rtl/gelu_shift_add_polynomial.sv` and `experiments/exp_008_gelu_piecewise_linear_ultra_narrow/rtl/gelu_piecewise_linear_ultra_narrow.sv` as verified implementation references. Their measurements cover GELU only. The exp input and output representation, full-range behavior, reciprocal zero and near-zero behavior, and Softmax error remain unmeasured.

3. Build an RMSNorm vector block around verified fixed-point activation stages. Candidate per-lane RTL is `experiments/exp_008_gelu_piecewise_linear_ultra_narrow/rtl/gelu_piecewise_linear_ultra_narrow.sv` and `experiments/exp_009_silu_piecewise_linear_ultra_narrow/rtl/silu_piecewise_linear_ultra_narrow.sv`. These files verify single-input GELU and SiLU behavior, not vector accumulation or normalization. RMSNorm vector coverage, LUT and FF counts, latency, and vector-level error remain unmeasured.
