# Uniform-grid ROM interpolation for Q6.10 SiLU

## Premise and fixed predicate

Exp_020 missed the strict `<180` LUT gate with 318 LUTs after exhaustive accuracy, reset, and II=1 verification. Its 14-way inverse-CDF segment decode and segment-selected shift-add interpolation shared the rejected area premise. This experiment replaces that decode with one uniform-grid ROM pair and one shared four-bit fraction datapath.

The public data shape is a signed 16-bit Q6.10 `in_code`, signed 16-bit Q6.10 `out_code`, `in_valid`, `valid_out`, `clk`, and active-low `rst_n`. The scale is 1024.0. Accuracy covers all 65,536 signed codes. The active range is inclusive `[-8, +8]` and contains 16,385 codes.

| Quantity | Fixed limit |
| --- | --- |
| Active MaxAE | at most 0.005 |
| Full MaxAE | at most 0.005 |
| Active MSE | at most 2.0e-6 |
| Full MSE | at most 5.0e-7 |
| Active DWMSE | at most 5.0e-6, Gaussian sigma 1.5 |
| LUT | strictly fewer than 180, final `LUT4 + TRELLIS_COMB` |
| DSP | exactly 0 |
| Latency | at most 3 cycles, fixed candidate latency 1 cycle |
| Reset | synchronous active-low `rst_n` clears in-flight `valid_out` |
| Streaming | one input every cycle, no idle draining, II=1, zero valid gaps |
| Live datapath | more than one unique output |

The target is ECP5-25K in CABGA381. The nextpnr constraint is 100.0 MHz with seed 1. There is no achieved-Fmax predicate. Every EDA call has a hard 60-second timeout. The immutable `q610_single` profile SHA-256 is `8cfe41067a8da73b961a7ba92c3465f68fd3acfc796df2e9357c1ce192c637fa`.

## Uniform grid and correction-domain symmetry

Let `z = abs(x)` and `d(z) = z - SiLU(z) = z / (1 + exp(z))`. The identities `SiLU(z) = z - d(z)` and `SiLU(-z) = -d(z)` share one correction between signs.

The grid is `z_i = i / 8` for `i = 0..64`. One interval is 128 raw Q6.10 codes, or 0.125. The ROM region is `0 <= z < 8`. For `z >= 8`, the correction is zero, so positive inputs pass through and negative inputs return zero.

For an active magnitude `m`, the six-bit segment index is `i = floor(m / 128) = m[12:7]`. The four-bit fraction is `f = floor((m mod 128) / 8) = m[6:3]`. The low three magnitude bits do not affect the output. No nonuniform segment decoder exists.

## ROM contents and interpolation rounding

The value ROM has 64 unsigned seven-bit entries. The delta ROM has 64 signed five-bit entries. Both use asynchronous combinational reads. The internal correction scale is 256.

For `i = 0..63`, `V_i = floor(256 * d(i / 8) + 0.5)`. Define `V_64 = 0` and `Delta_i = V_(i+1) - V_i`. Node rounding uses ties toward positive infinity. The exact decimal contents are fixed before RTL.

```text
V = [0, 15, 28, 39, 48, 56, 62, 66, 69, 71, 71, 71, 70, 68, 66, 64,
     61, 58, 55, 52, 49, 45, 42, 39, 36, 34, 31, 29, 26, 24, 22, 20,
     18, 17, 15, 14, 13, 11, 10, 9, 9, 8, 7, 6, 6, 5, 5, 4,
     4, 3, 3, 3, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1]
Delta = [15, 13, 11, 9, 8, 6, 4, 3, 2, 0, 0, -1, -2, -2, -2, -3,
         -3, -3, -3, -3, -4, -3, -3, -3, -2, -3, -2, -3, -2, -2, -2, -2,
         -1, -2, -1, -1, -2, -1, -1, 0, -1, -1, -1, 0, -1, 0, -1, 0,
         -1, 0, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, -1]
```

The interpolation forms `p = Delta_i * f` with four fixed shifted copies of the signed delta selected by `f[3:0]` and one adder tree. The RTL contains no `*` operator and instantiates no general multiplier. The aligned numerator is `n = 16 * V_i + p`. The internal scale 256 converts to Q6.10 scale 1024 by multiplying by four, so the correction is `c = floor((n + 2) / 4)`. This is one final round-to-nearest operation with ties toward positive infinity. The positive output is `m - c`. The negative output is `-c`.

## Test-first workflow

1. Freeze this design and the independent FP64 reference. Run the exhaustive fixed-point model self-check.
2. Build the C++ accuracy, reset, and II=1 testbench. Run an aligned passthrough stub and record the intended SiLU accuracy failure.
3. Install the ROM datapath. Verify the ROM literals against `reference.py`.
4. Reject passthrough, valid-gap, and reset-evidence negative controls through the immutable profile.
5. Run the full profile at 100.0 MHz. Audit fresh hashes, coverage, mapped resources, multiplier absence, and the timed path.
6. Record the verdict, commit only verified work, stamp the ledger, and confirm a clean tree.

The verified baselines are exp_009 at 113 LUTs and exp_011 at 112 LUTs under Q8.8. They establish the correction-domain and reset-safe streaming pattern, not a Q6.10 area prediction.

## Baseline oracle verification

`python -m unittest discover -s tests -p 'test_q610*.py' -v` passed 25 tests. `tests/fixtures/q610_passthrough/run.sh` passed with zero error. The fixture rewrote its tracked metrics during that proof, so only that accidental fixture change was restored immediately. No tool, profile, baseline experiment, or fixture source was edited.

## Pre-RTL model and test-first result

`python reference.py` passed the exhaustive 65,536-code model check before candidate RTL. The model predicted active MSE `1.173643018944515e-06`, full MSE `4.207454387702731e-07`, MaxAE `0.0044251087806624345`, and DWMSE `2.031681253174662e-06`. These are model predictions, not hardware measurements. The canonical ROM SHA-256 is `54756393d4c942583ee6055cd34599d03ec6beaf5d0094b6940b14d7c6710cfc`.

The first model self-check exposed two harness mistakes before RTL. The symmetry check paired negative codes in reverse magnitude order, and the scale conversion initially divided by four instead of multiplying by four. The checks now pair equal magnitudes and use `c = floor((16 * V_i + Delta_i * f + 2) / 4)`. No predicate changed.

The aligned two-register passthrough stub then ran through `q610_single` with every fixed limit. Simulation exited 1 at input raw code 11 with `active or full MaxAE limit failed`. No metrics were published. This is the intended red accuracy control, with data and valid aligned at one cycle.

## Bounded diagnosis

Three candidate diagnosis attempts were used. First, Verilator rejected the signed literal form `5'sd-1`. The RTL now uses `-5'sd1`, and the literal checker accepts the same syntax. Second, exhaustive accuracy passed but the testbench expected the passthrough endpoint `-1`; SiLU rounds raw input `-1` to output `0`. The endpoint check now requires a valid output and relies on the independent error gate. Third, the II=1 check indexed positive signed codes as if every code were negative.

Attack the Premise applies to the second and third failures. Both assumed that passthrough endpoint constants and signed-code array indexing transfer to SiLU. A census of the testbench found two copied endpoint assumptions and one `previous_code + 32768` index. The fix derives the final input from the burst and casts signed codes directly to `uint16_t` raw indices. No accuracy or coverage predicate changed.

Two verification-script defects appeared after the datapath passed. The Q6.10 metrics schema has no `reference` object, so `run.sh` now checks the reference through `source_sha256`. The audit summary now guards optional nextpnr path fields whose schema contains strings. Neither defect changed RTL, test vectors, limits, or measured values.

## Negative controls

Each command started from the candidate and exited 1. Each run removed stale metrics and published no replacement.

| Command | Observed rejection |
| --- | --- |
| `Q610_ROM_NEGATIVE_CONTROL=passthrough bash experiments/exp_021_silu_q610_rom_interp/run.sh` | `active_MSE=10.46580049406672 exceeds limit 2e-06` |
| `Q610_ROM_NEGATIVE_CONTROL=gap bash experiments/exp_021_silu_q610_rom_interp/run.sh` | `stream valid-cycle evidence has gaps or extras; missing=[2] extra=[]` |
| `Q610_ROM_NEGATIVE_CONTROL=reset bash experiments/exp_021_silu_q610_rom_interp/run.sh` | `stream reset evidence does not prove synchronous` |

The passthrough control changes both the accuracy trace and matching stream records, so its rejection isolates activation accuracy. The gap control removes one observed valid cycle. The reset control falsifies the reset report after the real synchronous reset checks pass.

## Fresh oracle result

`bash experiments/exp_021_silu_q610_rom_interp/run.sh` exited 0 and wrote `metrics.json` at `2026-11-28T15:58:48Z`. The profile SHA-256 is `8cfe41067a8da73b961a7ba92c3465f68fd3acfc796df2e9357c1ce192c637fa`. The RTL, testbench, and reference hashes match the files used by the run.

| Quantity | Fixed limit | Fresh measurement |
| --- | --- | --- |
| Exhaustive accuracy and stream coverage | 65,536 unique inputs each | 65,536 each |
| Active range | inclusive `[-8, +8]` | 16,385 inputs |
| Active MSE | at most 2.0e-6 | 1.173643018944515e-06 |
| Full MSE | at most 5.0e-7 | 4.207454387702731e-07 |
| Active MaxAE | at most 0.005 | 0.0044251087806624345 |
| Full MaxAE | at most 0.005 | 0.0044251087806624345 |
| Active DWMSE | at most 5.0e-6, sigma 1.5 | 2.031681253174662e-06 |
| LUT | strictly fewer than 180 | 151 |
| FF | report | 34 |
| DSP | exactly 0 | 0 |
| Latency | at most 3 cycles | 1 cycle |
| Reset | synchronous active-low clear | verified |
| II | 1, no idle input cycles | verified, zero gaps |
| Fmax | report only | 57.09392166137695 MHz |

The fresh source hashes are `ea199c9a52d5cfd45e036b22de56764e4657c64c33488d481ad66409020327b8` for RTL, `0d9961d479b937c2a4e40f72348b320310bf4c6c978a944070b0d884fe9139e7` for the testbench, and `5566a289c96d94a536a53532c5d3865baef70f3535c2a3848c8500465ccafe37` for the reference. The stream report SHA-256 is `50a62c92c65ff2bf2cb098eb934f03c1cd21ec25b74a4cbba1b514980c1a57f4`.

## Explain the number

Measured. The run produced 32,768 unique outputs from raw code `-284` through `32767`. All 65,536 signed inputs appear once in each exhaustive phase. This rules out total datapath removal, constant folding, and a narrowed input range. The active range still contains all 16,385 Q6.10 codes.

Measured. The 34 FFs match one 16-bit input register, one 16-bit output register, and two valid registers. The stream accepts cycles 0 through 65535 and asserts valid on cycles 1 through 65536. Reset evidence covers active-low assertion, synchronous clearing, held reset, release, and an in-flight valid.

Measured. An independent Yosys pass found no pre-mapping `$mul` or `$div` cells. The RTL contains no `*` operator. Final mapped accounting is 151 LUT4 plus 0 TRELLIS_COMB, 34 TRELLIS_FF, and 0 MULT18X18D. LUT therefore means 151. The audit netlist SHA-256 is `b1119f4198e220478ee804cebcf442c6d3c353cd1dfab48b88ccd162d03cfbe8`.

Measured. The independent route reproduced 57.09392166137695 MHz. Its worst register-to-register path runs from `input_stage1_TRELLIS_FF_Q_3` to `out_code_TRELLIS_FF_Q_14`. The path totals 17.514999978244305 ns, with 6.021999977529049 ns logic and 10.968000024557114 ns routing. Fmax times the ROM interpolation datapath, not an untimed input or output path. The routing report SHA-256 is `8ab166086d2ec122e83232d64986c1ab119ab3a981d8a149175faa2754c46d8f`.

Structural inference. The area includes a 64-entry seven-bit value ROM, a 64-entry five-bit delta ROM, one four-bit shift-add interpolation network, sign reconstruction, tail selection, and two valid registers. The run does not isolate each block's mapped LUT contribution. The 151-LUT result is 167 LUTs below exp_020's rejected 318-LUT candidate under the same Q6.10 oracle and area gate.

The Fmax value is one seed-1 route at a 100.0 MHz constraint. No achieved-Fmax limit or repeated-seed spread was declared, so this is not a comparative speed claim. The Q8.8 exp_009 and exp_011 baselines use a different scale and oracle and do not provide a direct Q6.10 area comparison.

## Finding and applied principles

The uniform-grid candidate passes every fixed gate. It uses 151 LUTs, 34 FFs, 0 DSPs, and one-cycle latency. MaxAE is 0.0044251087806624345 and DWMSE is 2.031681253174662e-06. This establishes a standalone ML-safe Q6.10 SiLU resource candidate under the declared exhaustive contract. Downstream Transformer sensitivity remains Track D work.

TDD made the passthrough stub fail before candidate RTL. Model the Domain put the grid, ROM values, deltas, and rounding in one executable reference. Attack the Premise removed the copied passthrough endpoint and indexing assumptions. Prove It Works required fresh oracle metrics and an independent mapped audit. Explain the Number tied the resource, timing, and accuracy claims to coverage, hashes, cell counts, and the registered critical path. Show me your work records the forks and checkpoints in `decisions.tsv`.

## Reproduction and cleanup

Run these commands from the repository root after sourcing `tools/env.sh`.

```bash
python experiments/exp_021_silu_q610_rom_interp/reference.py --check-rtl
python -m unittest discover -s tests -p 'test_q610_single.py' -v
bash experiments/exp_021_silu_q610_rom_interp/run.sh
python experiments/exp_021_silu_q610_rom_interp/audit.py
```

The final oracle unit run passed 21 tests. The final directory contains no `obj_dir`, `obj_dir_audit`, VCD, or Python cache.
