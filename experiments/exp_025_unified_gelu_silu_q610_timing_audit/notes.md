# Unified Q6.10 three-seed timing audit

## Done predicate

Accept only one fresh `multi_mode_q610_stream` run that exits 0 and passes `audit.py`. The run must preserve the `exp_023` RTL and testbench byte for byte, pass every fixed accuracy and resource gate, route exactly seeds 1, 2, and 3 at 100.0 MHz, publish all timing values and their arithmetic summary, and leave no build, VCD, or Python cache artifacts. A fixed-gate miss is a negative result. No limit may move after measurement.

## Unchanged-RTL control

This audit copies only these two files from `exp_023_unified_gelu_silu_q610`:

| File | SHA-256 |
| --- | --- |
| `rtl/unified_gelu_silu_q610.sv` | `6aa02430131a08b120c6c4daf8dc08a7737509ff0b4bd3a0fa46baa97cb99116` |
| `tb/tb_unified_gelu_silu_q610.cpp` | `abad78c9408678bc267f0c14cb969c731fcd061eefbf35cce1e7712c526a2567` |

The copies must match both the pinned hashes and the baseline bytes. The audit does not modify `exp_023`, its metrics, or any oracle profile. The fixed oracle is `tools/profiles/multi_mode_q610_stream.py` with SHA-256 `3dee8669336ba3f8b96544f1d90f7583511a9962927cfe9f8d34efb78c772f49`. Its behavioral contract is `tools/profiles/multi_mode_q610.py` with SHA-256 `b7e0c0c9ca395c3a2f2d8317ba48e211aff42913c863bd1359afbf4ebc8150ef`.

## Fixed measurement contract

| Quantity | Fixed contract |
| --- | --- |
| Encoding | signed Q6.10, scale exactly 1024.0 |
| Mode dispatch | runtime mode 0 selects GELU, runtime mode 1 selects SiLU |
| Accuracy coverage | all 65,536 signed inputs independently per mode |
| Active range | inclusive [-8, +8], 16,385 inputs per mode |
| Streaming coverage | separate 131,072-record alternating-mode burst |
| Streaming schedule | one input every cycle, no idle cycles, II = 1 |
| Reset | synchronous active-low `rst_n` clears in-flight `valid_out` |
| Target | ECP5-25K, CABGA381 |
| Routing constraint | `--freq 100.0`, `--timing-allow-fail` |
| Route seeds | exactly 1, 2, and 3, in that order |
| Achieved-Fmax predicate | none, no `--min-fmax` |
| EDA timeout | hard 60 seconds per tool call |
| Reuse | one Verilator build, one simulation, one Yosys netlist, three routes |

A value below 100.0 MHz is reportable and does not fail this audit.

## Exact copied accuracy gates

Each aggregate and per-mode value must be no greater than its fixed limit. Active and full MaxAE have separate fields and both must pass.

| Scope | Active MSE | Full MSE | Active MaxAE | Full MaxAE | Active DWMSE |
| --- | --- | --- | --- | --- | --- |
| Aggregate | 1.173643018944515e-06 | 4.207454387702731e-07 | 0.0044251087806624345 | 0.0044251087806624345 | 2.031681253174662e-06 |
| GELU | 5.643250445141283e-07 | 1.41089872045349e-07 | 0.004028964062792 | 0.004028964062792 | 1.4614000705802626e-06 |
| SiLU | 1.173643018944515e-06 | 4.207454387702731e-07 | 0.0044251087806624345 | 0.0044251087806624345 | 2.031681253174662e-06 |

DWMSE uses normalized Gaussian input-PDF weights with sigma 1.5. Aggregate MaxAE must equal the worse per-mode value. Aggregate DWMSE must be finite.

## Fixed resource and latency gates

| Quantity | Fixed gate |
| --- | --- |
| LUT | strictly less than 240, counted as final `LUT4 + TRELLIS_COMB` |
| FF | at most 68 |
| DSP | exactly 0 |
| Latency | exactly 1 cycle, with identical minimum and maximum |

## Evidence boundary

Only a fresh `metrics.json` produced by the pinned profile can supply hardware, accuracy, or timing numbers. The audit independently checks profile and source hashes, coverage, mode dispatch, accuracy/stream equality, reset, II=1, contiguous cycles, every fixed gate, target settings, commands, tool versions, reuse counts, per-seed artifact hashes, timing arithmetic, freshness, and cleanup.

The profile records achieved Fmax and hashes for each route report, log, and text configuration. It does not record a critical path. The unchanged RTL has a registered ROM and interpolation datapath, but this audit cannot name that datapath as the timing limiter without fresh critical-path evidence.

The three seeds are one route per seed, not three repeated runs per seed. The measured spread describes placement and routing variation across seeds 1, 2, and 3 for one reused simulation and netlist. It is not a statistical confidence interval.

## Reproduction

Run `bash experiments/exp_025_unified_gelu_silu_q610_timing_audit/run.sh` from any directory. The script pins the oracle and source hashes, removes stale metrics, records `RUN_STARTED_NS`, runs the fixed profile command once, runs `audit.py`, and removes generated artifacts on success.

## Fresh oracle result

`run.sh` exited 0 once and `audit.py` passed. The fresh `metrics.json` timestamp is `2026-11-28T22:05:54Z`. The profile and behavioral-contract hashes match the pinned values. The copied RTL and testbench hashes match `exp_023` byte for byte.

| Scope | Vectors | Active vectors | Active MSE | Full MSE | Active MaxAE | Full MaxAE | Active DWMSE | DWMSE sigma |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GELU | 65536 | 16385 | 5.375463450458566e-07 | 1.3439478856775452e-07 | 0.004028964062792 | 0.004028964062792 | 1.3795237248127967e-06 | 1.5 |
| SiLU | 65536 | 16385 | 1.173643018944515e-06 | 4.207454387702731e-07 | 0.0044251087806624345 | 0.0044251087806624345 | 2.031681253174662e-06 | 1.5 |
| Aggregate | 131072 | 32770 | 8.555946819951857e-07 | 2.7757011366901384e-07 | 0.0044251087806624345 | 0.0044251087806624345 | 1.7056024889937295e-06 | 1.5 |

| Seed | Achieved Fmax MHz |
| --- | --- |
| 1 | 55.7196159362793 |
| 2 | 55.533958435058594 |
| 3 | 55.196773529052734 |

The median is `55.533958435058594` MHz. The minimum is `55.196773529052734` MHz. The maximum is `55.7196159362793` MHz. The spread is `0.5228424072265625` MHz. Top-level `Fmax` equals the median.

| Quantity | Fresh measurement |
| --- | --- |
| LUT | 231 |
| FF | 35 |
| DSP | 0 |
| Latency | 1 cycle |
| Accuracy records | 131072, with 65536 per mode |
| Stream records | 131072, with 65536 per mode |
| Mode switches | 131071 |
| Unique outputs | 33047 |
| Output raw range | -284 through 32767 |
| Idle input cycles | 0 |
| Valid gaps | 0 |
| Reset | synchronous active-low clear, including in-flight valid |

The simulation trace SHA-256 is `07ed5a37d139e29a707936bb7bb20af767615365cd98613f033774cbccdea4ef`. The reused synthesis netlist SHA-256 is `3d925f7e04a92763f5107cbca2e718f5f4897906fbe0be39c5c949da9d71ebf0`. The stream-report SHA-256 is `bb14339b841300be92b30993de1754010d0a5169f398b882bb23bd45a7b6dd90`.

| Seed | Report SHA-256 | Log SHA-256 | Text configuration SHA-256 |
| --- | --- | --- | --- |
| 1 | `0a986a97f04a8ac93d2fdf840780f8f89f75a8c246b2f3654945101725c32cfc` | `aa1265c0a783f8f1dff27bfb5b0caac39425a19665a1f0a4a7460a8b1da04fcc` | `f6dc2c97e8551eba3f2228d936f1b632e815e7ea3a72b7d74b4881dc406c5faa` |
| 2 | `ce717a4986260b5b7acf87953162a5aeca364f46dbe600b7e31a8a796bc9fc15` | `9099037a9d5cd0454793c12f65a2ef321a0d82d13b7199997efeae2cff32e8d4` | `1090c2f4919f946162501cab6d89344a13f3bfcb852b588025fa12b63be06bd9` |
| 3 | `e702b4bf99441579ec6f6836d4d5f68fba37f076190c2af8dd54a05b8e2ae1f0` | `25f638c9ee51f4bed4b201d74030a36f6f310e92ec059a17292bf532e2283da0` | `02b4a83f39b303e6a7f57cce3f82e4ccdca7e6fbd72ae05a0f8e3378bdae6a25` |

## Explain the number

Measured. This audit has `run_count=1` for each of three nextpnr route seeds. One Verilator build, one simulation, and one Yosys netlist serve all three routes. The `0.5228424072265625` MHz spread is `55.7196159362793 - 55.196773529052734`. It measures route-seed variation for this netlist and toolchain. It does not measure repeat-run variance or provide a confidence interval.

Measured. All three achieved values are below the 100.0 MHz routing constraint. The predeclaration has no `--min-fmax` predicate, so each value remains reportable. Seed 2 supplies the median because its achieved value lies between the other two.

Measured. Exhaustive per-mode coverage, the alternating 131072-record stream, zero idle cycles, zero valid gaps, mode dispatch, accuracy/stream equality, and in-flight reset clearing all pass. The 33047 unique outputs rule out total datapath removal or constant folding. The 231 LUTs, 35 FFs, and 0 DSPs pass the fixed resource gates.

Evidence boundary. The fresh profile records Fmax and per-route artifact hashes but no critical path. The unchanged RTL contains a registered ROM and interpolation datapath. This run cannot identify that datapath as the timing limiter. No critical-path or logic-delay claim is made here.

Before measurement, the in-memory audit dry test failed twice because its synthetic baseline lacked the `reuse` and `accuracy_stream_equal` fields. Adding those schema fields made the third attempt pass. No gate or audit rule changed. The dry test rejected GELU accuracy, the strict LUT bound, timing arithmetic, `--min-fmax`, source hash, reset, and reuse mutations.

## Applied principles

Build the Lever puts the complete predicate in `run.sh` and `audit.py`. Model the Domain represents the fixed contract, limits, and route seeds as named records. Prove It Works requires the fresh artifact and cleanup scan. Explain the Number limits the timing claim to one route per seed and refuses an unrecorded critical-path inference. Sequence Work into Verifiable Units separates predeclaration, the single measurement, the audit, and the evidence commits.
