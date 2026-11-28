# Unified Q6.10 GELU and SiLU

## Goal and measured baselines

This experiment tests whether one runtime mode-selected core beats the 274-LUT sum of the verified standalone Q6.10 cores while preserving their accuracy. The baseline sum is 123 LUTs for exp_022 GELU plus 151 LUTs for exp_021 SiLU. Both baselines use 34 FFs, 0 DSPs, and 1-cycle profile latency.

The public data shape is `clk`, active-low `rst_n`, `valid_in`, `mode`, signed 16-bit `x`, signed 16-bit `y`, and `valid_out`. The signed Q6.10 scale is 1024.0. Mode 0 selects GELU. Mode 1 selects SiLU. Mode stays live through the input register.

## Fixed predicate

These gates are fixed before candidate RTL. A miss is a negative result. No limit or coverage range may move after measurement.

| Quantity | Fixed gate |
| --- | --- |
| Scale | exactly 1024.0, signed Q6.10 |
| Mode | runtime mode 0 is GELU, runtime mode 1 is SiLU |
| Accuracy coverage | all 65,536 signed inputs independently per mode |
| Active range | inclusive [-8, +8], 16,385 inputs per mode |
| Streaming | 131,072 records, mode alternating every cycle, II = 1, no idle input cycles |
| Reset | synchronous active-low `rst_n` clears in-flight `valid_out` |
| LUT | strictly less than 240, final `LUT4 + TRELLIS_COMB` |
| FF | at most 68 |
| DSP | exactly 0 |
| Latency | at most 1 cycle, identical minimum and maximum |
| Multiplier | no RTL multiplication operator, no pre-mapping `$mul`, no mapped DSP |
| Timing | ECP5-25K CABGA381, `--freq 100.0`, seed 1, no achieved-Fmax predicate |

The immutable oracle is `tools/profiles/multi_mode_q610.py`. Its SHA-256 is `b7e0c0c9ca395c3a2f2d8317ba48e211aff42913c863bd1359afbf4ebc8150ef`. Every EDA call has a hard 60-second timeout.

## Exact copied accuracy limits

The limits below copy the corresponding verified standalone `metrics.json` values. Each limit applies to its own mode. Active and full MaxAE have the same copied value in both baselines.

| Mode | Metric | Copied limit |
| --- | --- | --- |
| GELU | active MSE | 5.643250445141283e-07 |
| GELU | full MSE | 1.41089872045349e-07 |
| GELU | active MaxAE | 0.004028964062792 |
| GELU | full MaxAE | 0.004028964062792 |
| GELU | active DWMSE | 1.4614000705802626e-06 |
| SiLU | active MSE | 1.173643018944515e-06 |
| SiLU | full MSE | 4.207454387702731e-07 |
| SiLU | active MaxAE | 0.0044251087806624345 |
| SiLU | full MaxAE | 0.0044251087806624345 |
| SiLU | active DWMSE | 2.031681253174662e-06 |

DWMSE uses normalized Gaussian input-PDF weights with sigma 1.5. The immutable profile and final audit enforce each exact per-mode limit. The C++ testbench checks exhaustive coverage and the copied MaxAE limits. It does not duplicate MSE or DWMSE reduction because C++ libm and summation order differ from NumPy by a few ULPs. The exact oracle gate remains unchanged. The profile command uses the largest copied MSE and MaxAE limits because its CLI applies one value to every scope. The audit then applies the stricter mode-specific values.

## Sharing hypothesis

The candidate shares one two's-complement sign fold, one uniform-grid index slice, one four-bit fraction slice, one interpolation adder tree, one rounding path, one correction extractor, one sign reconstruction path, one tail mux, and one output register set. Runtime mode selects the ROM contents and the tail threshold.

Both ROM pairs use the same 1/8 grid step and scale-256 correction nodes. GELU keeps exp_022's 32-entry grid over [0, 4). SiLU keeps exp_021's 64-entry grid over [0, 8). The common six-bit index is `magnitude[12:7]`. GELU reads the low five bits. SiLU reads all six bits. The common fraction is `magnitude[6:3]`.

The GELU table retunes nodes 8 and 9 by one scale-256 code. Exp_022 used an experiment-local `erfc` reference, while the immutable multi-mode profile uses built-in `erf`. Bit-identical exp_022 outputs showed a tiny active-MSE increase under the multi-mode reference. The two node changes remove that cross-oracle regression without changing ROM depth, arithmetic widths, MaxAE, or any limit.

The model domain is two activation specifications with a name, ROM depth, tail threshold, value table, delta table, and copied accuracy limits. `reference.py` stores those specifications in frozen records. The RTL uses one arithmetic structure and mode-selected table reads rather than two complete datapaths.

## Negative controls

Before the passing run, the immutable profile must reject all three controls and publish no metrics.

1. `UNIFIED_Q610_NEGATIVE_CONTROL=ignored_mode` reports GELU outputs for both modes while the RTL still runs the candidate. The profile must reject identical paired-mode outputs.
2. `UNIFIED_Q610_NEGATIVE_CONTROL=gap` removes one observed valid cycle. The profile must reject the missing valid evidence.
3. `UNIFIED_Q610_NEGATIVE_CONTROL=reset` falsifies the synchronous-reset field after the real reset checks pass. The profile must reject incomplete reset evidence.

A hierarchy-preserved mux of copied standalone cores is a separate resource control. It must preserve both module hierarchies, pass the same functional contract, and measure at least 240 LUTs. The control must not replace the candidate metrics.

## Throughput checkpoint

- **Blocking first steps.** Freeze the interface, ROM contents, widths, rounding, exact copied limits, and negative controls. Run the independent exhaustive model before candidate RTL.
- **Independent workstreams.** The immutable oracle, candidate RTL, testbench, reference model, mapped audit, and separate-core control have separate files. Only the candidate and its records are in scope. No subagent tool was available, so the roles ran sequentially in this session.
- **Shared mutable state.** `metrics.json` is single-owner evidence. Negative controls run before the passing profile so a rejected run cannot overwrite passing evidence.
- **Smallest safe decomposition.** Implement one shared ROM interpolation datapath. Keep the separate-core control outside `rtl/` so the candidate oracle cannot synthesize it.
- **Stop rule.** Accept only a fresh exit-0 profile run plus exact per-mode gates, strict resource gates, mapped audit, negative controls, and cleanup. Use at most three diagnosis attempts. Apply Attack the Premise if two fixes share a premise.

## Pre-RTL model and test-first result

`python3 experiments/exp_023_unified_gelu_silu_q610/reference.py --check-rtl` passed before the measured candidate run. The canonical ROM SHA-256 is `0164c29aad2c9e64bdb48b05e8df467143897b7205f4553023f89d7b9473a2ea`. The exhaustive model predicted GELU active MSE `5.375463450458566e-07`, full MSE `1.3439478856775452e-07`, MaxAE `0.004028964062792`, and DWMSE `1.379523724812797e-06`. It predicted the exp_021 SiLU metrics exactly. These are model predictions, not hardware measurements.

The first model check exposed a cross-oracle reference difference. Exp_022's single-mode profile used its experiment-local `erfc` reference. The immutable multi-mode profile uses built-in `erf`. A differential run proved all 65,536 GELU outputs were identical, but the exhaustive model showed a tiny active-MSE increase under the multi-mode reference. Ranked hypotheses were model arithmetic mismatch, ROM mismatch, FP64 reference mismatch, and metric-reduction mismatch. The differential isolated the reference mismatch. A paired search changed GELU nodes 8 and 9 by one code and lowered active MSE without changing MaxAE or any limit.

An aligned passthrough stub then failed the intended accuracy check. The exact command used the candidate path and top with the stub installed.

```bash
source tools/env.sh
python3 tools/profiles/multi_mode_q610.py experiments/exp_023_unified_gelu_silu_q610 \
  --top unified_gelu_silu_q610 --package CABGA381 --freq 100.0 --seed 1 \
  --max-active-mse 1.173643018944515e-06 \
  --max-full-mse 4.207454387702731e-07 \
  --max-active-max-abs-error 0.0044251087806624345
```

The command exited 1. The testbench reported `per-mode accuracy predicate failed for mode 0`. No metrics file was published. The candidate RTL was then restored.

## Verification commands and outcomes

The focused oracle suite ran with the CAD environment sourced.

```bash
source tools/env.sh
python3 -m unittest discover -s tests -p 'test_multi_mode_q610*.py' -v
```

All 36 tests passed, including the eight local EDA integration tests.

The hierarchy-preserved separate-core control ran with this command.

```bash
bash experiments/exp_023_unified_gelu_silu_q610/controls/mux_of_separate_cores/verify.sh
```

It exited 0 and measured 292 LUTs, 70 FFs, 0 DSPs, and 1-cycle latency. The control passed the functional contract and failed the strict candidate resource gate as intended.

The three negative controls used the same profile command as the red stub with one environment variable.

```bash
UNIFIED_Q610_NEGATIVE_CONTROL=ignored_mode python3 tools/profiles/multi_mode_q610.py experiments/exp_023_unified_gelu_silu_q610 \
  --top unified_gelu_silu_q610 --package CABGA381 --freq 100.0 --seed 1 \
  --max-active-mse 1.173643018944515e-06 \
  --max-full-mse 4.207454387702731e-07 \
  --max-active-max-abs-error 0.0044251087806624345
```

The command also ran with `ignored_mode` replaced by `gap` and `reset`. Each run exited 1 and published no metrics. The profile rejected identical paired-mode outputs, missing valid cycle 2, and false synchronous-reset evidence, respectively.

The full verifiable unit ran with this command.

```bash
bash experiments/exp_023_unified_gelu_silu_q610/run.sh
```

It exited 0. The run repeated the separate-core control, all three negative controls, the research profile, the independent mapped audit, exact per-mode limit checks, source-hash checks, and cleanup. The independent audit command inside the run was `python3 experiments/exp_023_unified_gelu_silu_q610/audit.py`.

## Fresh oracle result

`metrics.json` was written at `2026-11-28T18:07:19Z`. The profile SHA-256 is `b7e0c0c9ca395c3a2f2d8317ba48e211aff42913c863bd1359afbf4ebc8150ef`. The run used the built-in FP64 activation reference and omitted the fixture override.

| Scope | Active MSE | Full MSE | Active MaxAE | Full MaxAE | Active DWMSE |
| --- | --- | --- | --- | --- | --- |
| GELU | 5.375463450458566e-07 | 1.3439478856775452e-07 | 0.004028964062792 | 0.004028964062792 | 1.3795237248127967e-06 |
| SiLU | 1.173643018944515e-06 | 4.207454387702731e-07 | 0.0044251087806624345 | 0.0044251087806624345 | 2.031681253174662e-06 |
| Aggregate | 8.555946819951857e-07 | 2.7757011366901384e-07 | 0.0044251087806624345 | 0.0044251087806624345 | 1.7056024889937295e-06 |

GELU improves both MSE values and DWMSE from exp_022 while keeping MaxAE unchanged. SiLU matches every exp_021 accuracy value exactly. No per-mode metric regresses.

| Quantity | Gate | Fresh result |
| --- | --- | --- |
| LUT | strictly less than 240 | 231 LUT4 plus 0 TRELLIS_COMB |
| FF | at most 68 | 35 |
| DSP | exactly 0 | 0 |
| Latency | at most 1 cycle | 1 |
| Fmax | report only | 55.7196159362793 MHz |
| Accuracy records | 65,536 per mode | 131,072 |
| Stream records | 131,072, interleaved II = 1 | 131,072 |
| Mode switches | every accepted cycle | 131,071 |
| Valid gaps | 0 | 0 |
| Reset | synchronous active-low clear | verified, including in-flight valid |

The 231-LUT core is 43 LUTs below the 274-LUT standalone sum and 9 LUTs below the strict gate. It is 61 LUTs below the hierarchy-preserved 292-LUT mux control. The control also exceeds the FF gate with 70 FFs.

The fresh source hashes are `6aa02430131a08b120c6c4daf8dc08a7737509ff0b4bd3a0fa46baa97cb99116` for RTL and `abad78c9408678bc267f0c14cb969c731fcd061eefbf35cce1e7712c526a2567` for the testbench. The reference hash is `7c8dcad1b167804200ae0c6c80ca165d343ef9760a2aba8e3391bc98a8f9310e`. The stream report hash is `bb14339b841300be92b30993de1754010d0a5169f398b882bb23bd45a7b6dd90`.

## Explain the number

Measured. The run produced 33,047 unique outputs from raw code -284 through 32767. Both modes cover all 65,536 signed inputs. The stream contains every near-zero, tail, and outlier code required by the profile. This rules out total datapath removal, constant folding, and a narrowed input range.

Measured. The 35 FFs match one 16-bit input register, one mode register, one valid-stage register, one 16-bit output register, and one output-valid register. Only the valid registers use synchronous reset. Data registers do not affect validity after reset.

Measured. The pre-mapping census contains 222 cells. The largest group is 192 `$meminit_v2` cells, followed by 4 `$memrd` cells. These represent the GELU and SiLU value and delta ROMs. The remaining logic includes 6 `$add`, 11 `$mux`, 3 `$dff`, 2 `$sdff`, and single `$ge`, `$neg`, `$not`, and `$sub` cells. The four ROMs bound the area because both mode-specific coefficient sets must remain live. The run does not isolate each block's mapped LUT contribution.

Measured. An independent Yosys pass found no pre-mapping `$mul` or `$div` cells. The RTL contains no `*` operator. Final mapped accounting is 231 LUT4 plus 0 TRELLIS_COMB, 35 TRELLIS_FF, and 0 MULT18X18D. The netlist cell census contains no multiplier cell. The audit netlist SHA-256 is `85e64424cd6fdeb5e4f3689d466f4d1a0dbe0569500a8f17c693c05fe0642a7a`.

Measured. The independent route reproduced 55.7196159362793 MHz. Its worst register-to-register path runs from `input_stage1_TRELLIS_FF_Q_5` to `y_TRELLIS_FF_Q_15`. The path totals 17.94699987024069 ns, with 6.247000031173229 ns logic and 11.174999862909317 ns routing. Fmax times the ROM selection, interpolation, sign, and tail datapath. It does not come from an untimed input or output path. The routing report SHA-256 is `5604826eedd387ae454502828952d486bc991e0a30bbb87e6d021e6b7f028545`.

The Fmax value is one seed-1 route at a 100.0 MHz constraint. No achieved-Fmax predicate or repeated-seed spread was declared. This is not a comparative speed claim.

Structural inference. The resource reduction comes from one shared sign fold, index and fraction decode, interpolation network, rounding path, correction extractor, sign reconstruction, tail mux, and output register set. Runtime mode selects ROM contents and the tail threshold. The separate-core control keeps two physical datapaths and exceeds both strict resource gates.

## Finding and applied principles

The unified Q6.10 core passes every fixed accuracy, resource, DSP, reset, streaming, and latency predicate. It uses 231 LUTs, 35 FFs, 0 DSPs, and 1-cycle profile latency. Worst MaxAE is 0.0044251087806624345 and aggregate active DWMSE is 1.7056024889937295e-06. The result closes the unified Q6.10 sharing question. Track D sensitivity remains open.

Model the Domain placed the two activation specifications, ROM depths, tails, and copied limits in frozen records. Build the Lever produced the exhaustive reference model, negative controls, independent audit, and one-command run script. Test Behavior, Not Implementation kept the red check on activation error and stream behavior. Prove It Works required fresh profile metrics, an independent route, and cleanup. Explain the Number tied area to the live ROM census and timing to a registered datapath path. Sequence Work into Verifiable Units separated the model, red stub, candidate measurement, controls, and final run.

## Reproduction and cleanup

Run `bash experiments/exp_023_unified_gelu_silu_q610/run.sh` from any directory. The script sources `tools/env.sh`, verifies the immutable profile hash, runs the separate-core control and negative controls, writes fresh metrics, runs the mapped audit, and removes `obj_dir`, VCD files, and Python caches on success.
