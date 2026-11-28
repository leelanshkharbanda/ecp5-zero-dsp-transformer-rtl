# SiLU Q8.8 timing and II=1 audit

## Predeclared contract

This experiment copies the exp_009 SiLU datapath and adds synchronous active-low reset. The limits below are fixed before candidate RTL implementation. A verified resource or latency miss is a negative result, not permission to weaken a limit.

| Quantity | Fixed limit |
| --- | --- |
| Accuracy coverage | all 65,536 signed Q8.8 inputs |
| Active range | inclusive `[-8, +8]`, 4,097 inputs |
| Active MSE | at most 0.0001, copied from exp_009 |
| Full MSE | at most 0.00001, copied from exp_009 |
| Active and full MaxAE | at most 8 Q8.8 codes, `0.03125`, copied from exp_009 |
| DSP | exactly 0 |
| Latency | at most 2 cycles, with identical minimum and maximum |
| LUT | at most 130, counted as final mapped `LUT4 + TRELLIS_COMB` |
| FF | at most 50 |
| Live datapath | more than one unique output |
| Reset | synchronous active-low `rst_n` clears in-flight `valid_out` |
| Streaming | one input every cycle, no idle draining, `II = 1` |

The target is ECP5-25K in CABGA381. The nextpnr constraint is 100.0 MHz with predeclared seeds 1, 2, and 3. There is no achieved-Fmax predicate. Every EDA call has a hard 60-second timeout. The immutable `q88_single_stream` profile SHA-256 is `193101d3f036f9a6694f8e679263eb62ee38b064398ba6a737cc11c8cf5538d1`.

## Data shape and test seam

The public seam is the signed 16-bit Q8.8 input, signed 16-bit Q8.8 output, valid handshake, synchronous reset, and first-valid latency of `silu_q88_timing_audit`. The accuracy phase checks every input against an independent C++ FP64 SiLU reference. It enforces the copied absolute error bound and both copied MSE limits.

The stream phase accepts all 65,536 inputs in reverse raw-code order. Each record stores acceptance cycle, signed input, output cycle, and signed output. The testbench records every acceptance cycle and every observed valid cycle. It asserts reset while a valid output is in flight and checks that `valid_out` clears only on the clock edge.

The `Q88_SINGLE_STREAM_NEGATIVE_CONTROL=passthrough` mode reports input-dependent passthrough values while the RTL still runs SiLU. The profile must reject the accuracy trace. The `Q88_SINGLE_STREAM_NEGATIVE_CONTROL=misaligned_valid` mode shifts one reported valid cycle without changing the RTL or accuracy trace. The profile must reject that report and remove stale metrics. The initial aligned passthrough stub is the test-first accuracy negative control.

## Test-first result

The aligned passthrough stub emitted exhaustive accuracy records at latency 1 and wrote no metrics. The first mismatch was input raw code 18, expected code 9, actual code 18. The testbench then reported `exhaustive accuracy MSE limit failed`. Data and valid used the same two-register schedule, so the rejection isolates SiLU accuracy rather than stage alignment.

## Negative-control result

With the candidate installed, the passthrough control reached the oracle and failed `active_MSE=10.46973982793208` against the fixed `0.0001` limit. The misaligned-valid control reached the stream parser and failed with `missing=[3]`. Both runs exited nonzero. The misaligned-valid run started with stale metrics and removed them without publishing a replacement.

## Fresh oracle result

`run.sh` exited 0 and wrote `metrics.json` at `2026-11-28T01:05:45Z`. The profile SHA-256 is `193101d3f036f9a6694f8e679263eb62ee38b064398ba6a737cc11c8cf5538d1`. The RTL, testbench, and reference hashes match the files used by the run.

| Quantity | Fixed limit | Fresh measurement |
| --- | --- | --- |
| Exhaustive accuracy and stream coverage | 65,536 unique inputs each | 65,536 each |
| Active range | inclusive `[-8, +8]` | 4,097 inputs |
| Active MSE | at most 0.0001 | 8.594727284559059e-05 |
| Full MSE | at most 0.00001 | 5.404762947379886e-06 |
| Active and full MaxAE | at most 0.03125 | 0.02754041421009347 |
| Active DWMSE | report, sigma 1.5 | 9.616062486562985e-05 |
| LUT | at most 130 | 112 |
| FF | at most 50 | 34 |
| DSP | exactly 0 | 0 |
| Latency | at most 2 cycles | 1 cycle |
| Reset | synchronous active-low clear | verified |
| II | 1, no idle input cycles | verified, zero gaps |

The routed Fmax results are 50.355003356933594 MHz for seed 1, 49.62779235839844 MHz for seed 2, and 48.969200134277344 MHz for seed 3. The median is 49.62779235839844 MHz, the minimum is 48.969200134277344 MHz, the maximum is 50.355003356933594 MHz, and the spread is 1.38580322265625 MHz. No seed met the 100.0 MHz constraint. No achieved-Fmax limit was declared, so this is a reportable timing result rather than a speed pass.

## Explain the number

Measured. Simulation produced 32,705 unique outputs from -72 to 32767 raw codes. Every signed 16-bit input appears once in each exhaustive phase. The stream accepts cycles 0 through 65535 without gaps and asserts valid on cycles 1 through 65536. Reset evidence covers active-low assertion, synchronous clearing, held reset, release, and an in-flight valid.

Measured. An independent rerun reproduced trace hash `41cfbedbbff501f5990da9ad498c8ac41f9536c91eb919b751bc7d4008a2c763`, stream-report hash `0e997b491dfbfadf00fbd2a9f6c0a3ddb0530c06771092e7eae7543ace50c5b3`, and netlist hash `08205d174096f9a1a92eb27850fb8570163fbe929b2161cecf59d3215a3f5e96`. A fresh Yosys parse reproduced 112 LUT4, 0 TRELLIS_COMB, 34 TRELLIS_FF, and 0 MULT18X18D. LUT means final mapped `LUT4 + TRELLIS_COMB`.

Measured. Independent routes reproduced every seed's Fmax, report hash, and text configuration hash. Route logs contain runtime timing fields, so their bytes vary between identical routes. The fresh run's log hashes remain bound in `metrics.json`.

Measured. The seed-1 critical path runs from `input_stage1` register Q through combinational logic attributed to RTL lines 30 and 37 into the `y` register M input. It totals 19.86 ns, with 7.78 ns logic and 12.07 ns routing. The path is register-to-register, so Fmax times the SiLU datapath rather than an untimed input or output path.

Inference. The 34 FFs match one 16-bit input register, one 16-bit output register, and two valid registers. Reset clears only the valid registers. The measured one-LUT decrease from exp_009 is not attributed to reset because this run does not isolate each block's mapped contribution.

The exp_009 combinational datapath and declarations are byte-for-byte unchanged. The 32,705 unique input-dependent outputs rule out total datapath removal or constant folding. Nonzero mapped LUT and FF counts show retained logic. Exhaustive signed coverage rules out a narrowed test range. The two-register schedule is unchanged. The streaming profile reports latency as output cycle minus acceptance cycle, so it reports 1 cycle where the legacy exp_009 testbench counted the acceptance edge and reported 2 cycles.

## Finding

The reset-safe exp_009 SiLU datapath passes every fixed accuracy, DSP, latency, LUT, and FF predicate under back-to-back II=1 operation. It uses 112 LUTs, 34 FFs, and 0 DSPs. The three-seed median is 49.62779235839844 MHz with a 1.38580322265625 MHz spread. Accuracy is unchanged from exp_009. MaxAE remains 0.02754041421009347, above the 0.005 ML-safe target, so this audit does not close the accuracy gap.

## Reproduction and verification

Run `bash experiments/exp_011_silu_q88_timing_audit/run.sh` from any directory. The script pins the profile hash, runs exhaustive accuracy and II=1 simulation, synthesizes once, routes seeds 1, 2, and 3, and verifies every fixed predicate and source hash. It removes build artifacts after success.

The focused profile suite passed 33 tests, including real-EDA passthrough, gapped-stream, misaligned-stream, and timing-miss controls. The candidate passthrough and misaligned-valid controls both failed as intended. `obj_dir`, VCD files, and Python caches are absent.

## Checkpoints

1. Declare the fixed contract and build the exhaustive, reset, and II=1 testbench.
2. Run the aligned passthrough stub and record the intended accuracy failure.
3. Install the exp_009 datapath with reset and verify both negative controls.
4. Run the immutable three-seed profile and audit the fresh evidence.
5. Record the result, commit only verified work, stamp the ledger, and confirm a clean tree.
