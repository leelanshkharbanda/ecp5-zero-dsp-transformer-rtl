# GELU Q8.8 timing and II=1 audit

## Predeclared contract

This experiment copies the exp_008 GELU datapath and adds synchronous active-low reset. It changes the measurement contract to the immutable `q88_single_stream` profile. The limits below are fixed before candidate RTL implementation. A verified resource or latency miss is a negative result, not permission to weaken a limit.

| Quantity | Fixed limit |
| --- | --- |
| Accuracy coverage | all 65,536 signed Q8.8 inputs |
| Active range | inclusive `[-8, +8]`, 4,097 inputs |
| Active MSE | at most 0.0001, copied from exp_008 |
| Full MSE | at most 0.00001, copied from exp_008 |
| Active and full MaxAE | at most 8 Q8.8 codes, `0.03125`, copied from exp_008 |
| DSP | exactly 0 |
| Latency | at most 2 cycles, identical minimum and maximum |
| LUT | at most 100, counted as final mapped `LUT4 + TRELLIS_COMB` |
| FF | at most 50 |
| Live datapath | more than one unique output |
| Reset | synchronous active-low `rst_n` clears in-flight `valid_out` |
| Streaming | one input every cycle, no idle draining, `II = 1` |

The target is ECP5-25K in CABGA381. The nextpnr constraint is 100.0 MHz with predeclared seeds 1, 2, and 3. There is no achieved-Fmax predicate. Every EDA call has a hard 60-second timeout. The initial profile SHA-256 was `b115ac43f5413bb5d628f69bd79c9336fe17da0cdbe43a4f6b314ea0204968be`. A proven oracle bug suppressed reportable timing misses, so dedicated tools commit `6ca4e18` added `--timing-allow-fail` without changing the frequency or any accuracy and resource limit. The current immutable profile SHA-256 is `193101d3f036f9a6694f8e679263eb62ee38b064398ba6a737cc11c8cf5538d1`.

## Test seam

The public seam is the signed 16-bit input, signed 16-bit output, valid handshake, reset, and first-valid latency of `gelu_q88_timing_audit`. The C++ testbench uses an independent FP64 tanh GELU reference. It checks every accuracy output against the copied 8-code bound and both copied MSE limits. It then runs a separate exhaustive reverse-order burst with one accepted input per cycle and records every acceptance and valid cycle.

The testbench proves reset is active-low and synchronous by asserting reset while a valid output is in flight. It checks that `valid_out` stays high before the reset edge, clears on the edge, stays low while reset remains asserted, and stays low after release without a new input.

The `Q88_SINGLE_STREAM_NEGATIVE_CONTROL=passthrough` mode reports input-dependent passthrough values while the RTL still runs GELU. The profile must reject the accuracy trace. The `Q88_SINGLE_STREAM_NEGATIVE_CONTROL=misaligned_valid` mode shifts one reported valid cycle without changing the RTL or accuracy trace. The profile must reject that report and remove stale metrics. The initial aligned passthrough stub is the test-first accuracy negative control.

## Test-first result

The aligned passthrough stub emitted all 65,536 accuracy records at latency 1 and wrote no metrics. The first mismatch was input raw code 19, expected code 10, actual code 19. The testbench then reported `exhaustive accuracy MSE limit failed`. Data and valid used the same two-register schedule, so the rejection isolates GELU accuracy rather than stage alignment.

## Negative-control result

The first candidate negative-control run stopped in the II=1 testbench because the reverse sequence used signed values as raw trace indices. Changing the sequence to unsigned raw codes 65535 down to 0 fixed the testbench on the first diagnosis attempt. The rerun reached the oracle parser, which rejected the shifted valid cycle with `missing=[3]`. The final passthrough mode was rejected by the active-MSE limit. The final misaligned-valid mode was rejected with `missing=[3]`. Both runs removed the stale metrics file.

## Fresh oracle result

`run.sh` exited 0 and wrote `metrics.json` at `2026-11-28T00:47:39Z`. The profile SHA-256 is `193101d3f036f9a6694f8e679263eb62ee38b064398ba6a737cc11c8cf5538d1`. All RTL, testbench, and reference hashes match the files used by the run.

| Quantity | Fixed limit | Fresh measurement |
| --- | --- | --- |
| Exhaustive accuracy and stream coverage | 65,536 unique inputs each | 65,536 each |
| Active range | inclusive `[-8, +8]` | 4,097 inputs |
| Active MSE | at most 0.0001 | 4.6883068405997194e-05 |
| Full MSE | at most 0.00001 | 2.9309071542262345e-06 |
| Active and full MaxAE | at most 0.03125 | 0.024675350701685 |
| Active DWMSE | report, sigma 1.5 | 0.00012650115821159766 |
| LUT | at most 100 | 80 |
| FF | at most 50 | 34 |
| DSP | exactly 0 | 0 |
| Latency | at most 2 cycles | 1 cycle |
| Reset | synchronous active-low clear | verified |
| II | 1, no idle input cycles | verified, zero gaps |

The three routed Fmax results are 50.976192474365234 MHz for seed 1, 50.382911682128906 MHz for seed 2, and 51.6102409362793 MHz for seed 3. The median is 50.976192474365234 MHz, the minimum is 50.382911682128906 MHz, the maximum is 51.6102409362793 MHz, and the spread is 1.2273292541503906 MHz. No seed met the 100.0 MHz constraint. No achieved-Fmax limit was declared, so this is a reportable timing result rather than a speed pass.

## Explain the number

Measured. Simulation produced 32,726 unique outputs from -48 to 32767 raw codes. Every signed 16-bit input appears once in each exhaustive phase. The stream accepts cycles 0 through 65535 without gaps and asserts valid on cycles 1 through 65536. Reset evidence covers active-low assertion, synchronous clearing, held reset, release, and an in-flight valid.

Measured. An independent rerun reproduced the trace hash `56e145353796ca1c2296780fe7129cc68abbd440aa3e50746025aef707c6e7c4`, stream-report hash `3518b4a67f6663c875d195f0265a498208caf800c2328b3632cb9753e120a9cb`, and netlist hash `5669479c411c813aba23b323e8f2f03724be3f02904f3c6706867c923a8b4954`. A fresh Yosys parse reproduced 80 LUTs, 34 FFs, and 0 DSPs. LUT means final mapped `LUT4 + TRELLIS_COMB`.

Measured. The seed-1 critical path runs from `input_stage1` register Q through combinational logic attributed to RTL lines 29, 38, and 64 into the `y` register D input. The path is register-to-register, so Fmax times the GELU datapath rather than an untimed input or output path.

Inference. The one-LUT increase from exp_008 is consistent with reset logic on the valid registers. The 34 FFs still match one 16-bit input register, one 16-bit output register, and two valid registers. The run does not isolate each block's LUT contribution, so it does not prove which block limits the measured 80 LUTs.

Inference. DWMSE is higher than active MSE because the Gaussian sigma-1.5 weights concentrate on inputs near zero. The metric is computed over the same 4,097 active inputs, so this is not a narrowed range.

The exp_008 combinational datapath is byte-for-byte unchanged. The 32,726 unique input-dependent outputs rule out total datapath removal or constant folding. Nonzero mapped LUT and FF counts show retained logic. Exhaustive signed coverage rules out a narrowed test range. The two-register schedule is unchanged. The new profile reports latency as output cycle minus acceptance cycle, so it reports 1 cycle where the legacy exp_008 testbench counted the acceptance edge and reported 2 cycles.

## Finding

The reset-safe exp_008 GELU datapath passes every fixed accuracy, DSP, latency, LUT, and FF predicate under back-to-back II=1 operation. It uses 80 LUTs, 34 FFs, and 0 DSPs. The three-seed median is 50.976192474365234 MHz with a 1.2273292541503906 MHz spread. Accuracy is unchanged from exp_008. MaxAE remains 0.024675350701685, above the 0.005 ML-safe target, so this audit does not close the accuracy gap.

## Reproduction and verification

Run `bash experiments/exp_010_gelu_q88_timing_audit/run.sh` from any directory. The script pins the profile hash, runs exhaustive accuracy and II=1 simulation, synthesizes once, routes seeds 1, 2, and 3, and verifies every fixed predicate and source hash. It removes build artifacts after success.

The focused profile suite passed 33 tests, including real-EDA passthrough, gapped-stream, misaligned-stream, and timing-miss controls. The registered passthrough proof also passed after the oracle fix. `obj_dir`, VCD files, and Python caches are absent.

## Checkpoints

1. Declare the fixed contract and build the exhaustive, reset, and II=1 testbench.
2. Run the aligned passthrough stub and record the intended accuracy failure.
3. Install the exp_008 datapath with reset and verify the negative control.
4. Run the immutable three-seed profile and audit the fresh evidence.
5. Record the result, commit only verified work, stamp the ledger, and confirm a clean tree.
