# Unified Q8.8 GELU/SiLU experiment

## Predeclared contract

This experiment tests one signed Q8.8 datapath. `mode=0` selects GELU and `mode=1` selects SiLU. The limits below are fixed before candidate RTL. A miss is a negative result, not permission to move a limit.

| Quantity | GELU limit copied from exp_010 | SiLU limit copied from exp_011 |
| --- | --- | --- |
| Active MSE | 4.6883068405997194e-05 | 8.594727284559059e-05 |
| Full MSE | 2.9309071542262345e-06 | 5.404762947379886e-06 |
| Active MaxAE | 0.024675350701685 | 0.02754041421009347 |
| Full MaxAE | 0.024675350701685 | 0.02754041421009347 |
| Active DWMSE, sigma 1.5 | 0.00012650115821159766 | 9.616062486562985e-05 |

| Quantity | Fixed limit |
| --- | --- |
| Accuracy coverage | all 65,536 signed Q8.8 inputs independently per mode |
| Active range | inclusive [-8, +8], 4,097 inputs per mode |
| Streaming | separate 131,072-record burst, mode alternating every cycle, II = 1, no idle input cycles |
| Reset | synchronous active-low `rst_n` clears in-flight `valid_out` |
| LUT | strictly less than 192, counted as final mapped `LUT4 + TRELLIS_COMB` |
| FF | at most 68 |
| DSP | exactly 0 |
| Profile latency | at most 1 cycle, with identical minimum and maximum |
| Live datapath | more than one unique output |
| Frequency | 100.0 MHz nextpnr constraint, seed 1, no achieved-Fmax predicate |

The target is ECP5-25K in CABGA381. Every EDA call has a hard 60-second timeout. The immutable profile is `tools/profiles/multi_mode_16b.py`. Its initial SHA-256 was `4a28facca94b60eec29c7ed9c00b2ce0ebb52bf9036c85408c6ff29973681cc6`. A real 2000 MHz control proved that nextpnr exited 1 on a timing miss and suppressed fresh metrics. Dedicated tools commit `26b6256` added `--timing-allow-fail` without changing the frequency or accuracy contract. The current profile SHA-256 is `14f4c3c2fcdbf00dbe7b4d2334b5ade5d12a553e9240a7c75f4eeb02ab691ff6`. The 25 unit tests, five real-EDA integration tests, and refreshed registered baseline pass after that repair.

## Design sketch

The candidate shares the sign-folded magnitude, eight-segment decode, segment-base subtraction, local coordinate, slope and intercept selection, line summation, rounding, correction extraction, sign reconstruction, and output registers. Runtime mode selects only coefficients and the tail threshold. The common arithmetic preserves one interpolation path instead of muxing two complete cores.

A mux of the audited separate cores is the resource control. It keeps both input registers, both output registers, both valid pipelines, and a two-register mode pipeline. The first control synthesis merged duplicate instance logic and measured below the candidate gate. `keep` attributes and distinct data reset values did not fully prevent cross-instance optimization. The control now marks both core instances `keep_hierarchy` so Yosys must preserve the physical module boundary. The control must miss the strict LUT or FF gate. Its testbench uses the original coarse activation limits of 0.0001 active MSE, 0.00001 full MSE, and 0.03125 MaxAE. The immutable oracle still applies the worst copied candidate accuracy limits and exact FP64 references. This control checks resource sharing only. It does not relax any candidate predicate.

## Test seam

The public seam is `clk`, `rst_n`, `valid_in`, `mode`, signed 16-bit `x`, signed 16-bit `y`, and `valid_out`. The C++ testbench uses independent FP64 `erf` GELU and stable-branch SiLU references. It checks every accuracy output and all five copied per-mode metrics. It then runs the exhaustive interleaved II=1 burst and records every acceptance, output, and valid cycle.

The first RTL stub is aligned passthrough. It must fail activation accuracy before any candidate logic is installed. The final testbench also supports `UNIFIED_Q88_NEGATIVE_CONTROL=passthrough`, which reports passthrough values while the RTL still runs the candidate. The oracle must reject that trace and remove stale metrics.

## Test-first result

The aligned passthrough stub failed before publishing metrics. The first mismatch was mode 0, input raw code 19, expected code 10, actual code 19. The testbench then reported `active_MSE=10.642497`, `full_MSE=2730.789831`, `MaxAE=8.000000`, and `DWMSE=1.047751` against the fixed GELU limits. Data and valid used the same two-register schedule, so the failure isolates activation accuracy.

## Fresh oracle result

`run.sh` exited 0 and wrote `metrics.json` at `2026-11-28T02:44:33Z`. The profile SHA-256 is `14f4c3c2fcdbf00dbe7b4d2334b5ade5d12a553e9240a7c75f4eeb02ab691ff6`. The research run used the built-in exact FP64 references and omitted `--reference`.

| Scope | Active MSE | Full MSE | Active MaxAE | Full MaxAE | Active DWMSE |
| --- | --- | --- | --- | --- | --- |
| GELU | 4.126178364111407e-05 | 2.579491082422552e-06 | 0.021581331778909973 | 0.021581331778909973 | 0.00010715101511810245 |
| SiLU | 8.554954763784106e-05 | 5.37989905309049e-06 | 0.02754041421009347 | 0.02754041421009347 | 9.592530142895222e-05 |
| Aggregate | 6.340566563947754e-05 | 3.979695067756521e-06 | 0.02754041421009347 | 0.02754041421009347 | 0.00010153815827352733 |

Every per-mode value meets its copied exp_010 or exp_011 limit. GELU improves all five metrics. SiLU improves both MSE values and DWMSE, and its MaxAE is unchanged.

| Quantity | Fixed limit | Fresh measurement |
| --- | --- | --- |
| Exhaustive accuracy coverage | 65,536 inputs per mode | 131,072 unique mode/input records |
| Active coverage | 4,097 inputs per mode | 4,097 per mode |
| Mixed-mode stream | 131,072 records, II = 1 | 131,072 records, mode alternating every cycle |
| Idle input cycles | 0 | 0 |
| Valid gaps | 0 | 0 |
| Reset | synchronous active-low clear | verified, including in-flight valid |
| LUT | strictly less than 192 | 162 |
| FF | at most 68 | 35 |
| DSP | exactly 0 | 0 |
| Latency | at most 1 cycle | 1 cycle |
| Unique outputs | more than one | 32,777 |

The output range is -72 to 32767 raw Q8.8 codes. The stream report SHA-256 is `a399118670c8fedff235e8cc11071444a83099e27c647b579ea9ef2134ecf489`. The RTL hash is `b93651e15439536d37ae6230dcd36eaad0d8fd118c5aaad55f54007f7fb7d22d`. The testbench hash is `b18f623e71d950bea4bc5bc3cbe252412cfdbe7d52e3b1aea920e1270773305b`. The independent `reference.py` hash pinned by `run.sh` is `2d31200342a12f0c65b617994e89a134abd6a6896c359ddeaafc12ba15b14a92`.

The single seed-1 route achieves `49.72650146484375` MHz at the 100.0 MHz constraint. No achieved-Fmax predicate was declared. This is one route, so it is not a finalist speed claim or a spread measurement.

## Negative controls

The candidate passthrough control reports input values while the RTL still runs the unified core. The oracle rejected `aggregate.active_MSE=10.55611856303973` against the fixed limit `8.594727284559059e-05`. The run exited nonzero and removed the stale passing metrics file.

The hierarchy-preserved mux of separate audited cores passes the coarse functional control but fails the strict research resource gate. Its fresh `controls/mux_of_separate_cores/metrics.json` records 212 LUTs, 70 FFs, 0 DSPs, and 1-cycle latency. The candidate uses 162 LUTs and 35 FFs. Early control syntheses allowed Yosys to merge duplicate instance logic and did not reject the gate. Marking both instances `keep_hierarchy` preserved the physical module boundary and produced the intended resource rejection. `controls/mux_of_separate_cores/verify.sh` reproduces the run and exits 0 only when the control misses the LUT or FF gate.

## Explain the number

Measured. The candidate shares one two's-complement sign fold, one eight-segment threshold decoder, one segment-base subtraction, one local coordinate, one set of shift-add terms, one 12-bit line sum and rounding path, one correction extractor, and one sign and tail reconstruction path. Runtime mode selects coefficients and the tail threshold. It does not mux two complete activation datapaths.

Measured. The 35 FFs match one 16-bit input register, one mode register, one valid-stage register, one 16-bit output register, and one output-valid register. Only the valid registers use synchronous reset. Data registers do not affect validity after reset.

Measured. The GELU coefficients use the shared segment coordinate and target the profile's exact `erf` reference. The audited exp_010 core used a tanh reference, so copying its outputs under the new oracle slightly regressed GELU MSE and DWMSE. The unified coefficients remove that regression. SiLU keeps the audited slopes and uses intercepts 289 and 65 in segments 3 and 6. Those two one-count changes improve SiLU MSE and DWMSE without increasing MaxAE.

Measured. An independent Yosys parse reproduced the metrics total of 162 LUTs using the profile's `LUT4 + TRELLIS_COMB` accounting, plus 35 FFs and 0 DSPs. The synthesized JSON cell sum matches the same totals. The candidate RTL has no `keep` attributes or alternate tops. Yosys `check -assert` passes.

Measured. An independent seed-1 route reproduced `49.72650146484375` MHz. Its worst clock path runs from `input_stage1_TRELLIS_FF_Q_3` to `y_TRELLIS_FF_Q_11`. The path is register-to-register through activation arithmetic, so Fmax does not come from an untimed input or output path.

Inference. The resource reduction comes from shared range reduction, decode, interpolation, correction, and registers. The separate-core control retains two physical datapaths and exceeds both strict resource limits.

The 32,777 unique input-dependent outputs rule out total datapath removal or constant folding. Exhaustive signed coverage for each mode rules out a narrowed test range. All 131,072 mixed-mode records alternate mode every cycle and match the separate accuracy trace. Reset evidence covers active-low assertion, synchronous clearing, held reset, release without input, and an in-flight valid.

## Finding

The unified Q8.8 core passes every fixed per-mode accuracy, resource, DSP, reset, streaming, and latency predicate. It uses 162 LUTs, 35 FFs, and 0 DSPs at 1-cycle profile latency. The hierarchy-preserved separate-core control uses 212 LUTs and 70 FFs. The shared candidate is smaller on both counted resources. Worst MaxAE remains `0.02754041421009347`, above the `0.005` ML-safe target. This experiment closes the Q8.8 sharing question, not the ML-safe accuracy gap.

## Reproduction and verification

Run `bash experiments/exp_013_unified_gelu_silu_q88/run.sh` from any directory. Run `bash experiments/exp_013_unified_gelu_silu_q88/controls/mux_of_separate_cores/verify.sh` to reproduce the resource rejection. The focused multi-mode suite passed 25 unit tests and five real-EDA integration tests. The registered passthrough baseline was refreshed after the oracle repair. `obj_dir`, VCD files, and Python caches are absent after passing runs.
