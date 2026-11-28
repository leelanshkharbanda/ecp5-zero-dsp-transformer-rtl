# Uniform-grid ROM interpolation for Q6.10 GELU

## Fixed predicate

This experiment ports exp_021's verified uniform-grid ROM interpolation to GELU. It does not use exp_020's rejected nonuniform segment decode. The public data shape is a signed 16-bit Q6.10 `in_code`, signed 16-bit Q6.10 `out_code`, `in_valid`, `valid_out`, `clk`, and active-low `rst_n`. The scale is 1024.0. Accuracy and streaming each cover all 65,536 signed codes. The active range is inclusive `[-8, +8]` and contains 16,385 codes.

| Quantity | Fixed limit |
| --- | --- |
| Active MaxAE | at most 0.005 |
| Full MaxAE | at most 0.005 |
| Active MSE | at most 2.0e-6 |
| Full MSE | at most 5.0e-7 |
| Active DWMSE | at most 5.0e-6, Gaussian sigma 1.5 |
| LUT | strictly fewer than 140, final `LUT4 + TRELLIS_COMB` |
| DSP | exactly 0 |
| Latency | at most 3 cycles, fixed candidate latency 1 cycle |
| Reset | synchronous active-low `rst_n` clears in-flight `valid_out` |
| Streaming | one input every cycle, no idle draining, II=1, zero valid gaps |
| Live datapath | more than one unique output |

The target is ECP5-25K in CABGA381. The nextpnr constraint is 100.0 MHz with seed 1. There is no achieved-Fmax predicate. Every EDA call has a hard 60-second timeout. The immutable `q610_single` profile SHA-256 must equal `8cfe41067a8da73b961a7ba92c3465f68fd3acfc796df2e9357c1ce192c637fa`.

## Uniform grid and correction-domain symmetry

Let `z = abs(x)` and `c_g(z) = z - GELU(z) = z * Phi(-z)`. The exact identities `GELU(z) = z - c_g(z)` and `GELU(-z) = -c_g(z)` share one correction between signs.

The grid is `z_i = i / 8` for `i = 0..64`. One interval is 128 raw Q6.10 codes, or 0.125. The ROM region is `0 <= z < 8`. For `z >= 8`, the implementation uses exact ReLU tails, so positive inputs pass through and negative inputs return zero. The correction is already below one output code at the tail boundary.

For an active magnitude `m`, the six-bit segment index is `i = floor(m / 128) = m[12:7]`. The five-bit fraction is `f = floor((m mod 128) / 4) = m[6:2]`. The low two magnitude bits do not affect the output. No nonuniform segment decoder exists.

## ROM contents and interpolation rounding

The value ROM has 64 unsigned six-bit entries. The delta ROM has 64 signed five-bit entries. Both use asynchronous combinational reads. The internal node scale is 256.

For `i = 0..63`, `V_i = floor(256 * c_g(i / 8) + 0.5)`. Define `V_64 = 0` and `Delta_i = V_(i+1) - V_i`. Node rounding uses ties toward positive infinity. The exact decimal contents are fixed before candidate RTL.

```text
V = [0, 14, 26, 34, 39, 43, 44, 43, 41, 38, 34, 30, 26, 22, 18, 15,
     12, 9, 7, 5, 4, 3, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0,
     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
Delta = [14, 12, 8, 5, 4, 1, -1, -2, -3, -4, -4, -4, -4, -4, -3, -3,
         -3, -2, -2, -1, -1, -1, -1, 0, 0, -1, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
```

The interpolation forms `p = Delta_i * f` with five fixed shifted copies of the signed delta selected by `f[4:0]` and one adder tree. The RTL contains no `*` operator and instantiates no general multiplier. The aligned numerator is `n = 32 * V_i + p`, held in signed 12 bits. The internal scale converts to Q6.10 by dividing by eight, so the correction is `c = floor((n + 4) / 8)`. This is one final round-to-nearest operation with ties toward positive infinity. The positive output is `m - c`. The negative output is `-c`.

## Independent reference and test-first workflow

The Python and C++ references independently evaluate FP64 `GELU(x) = 0.5 * x * erfc(-x / sqrt(2))`. The Python fixed-point model derives the ROM from FP64, while the C++ testbench computes expected activation error directly with `std::erfc`.

1. Freeze this design and run the exhaustive fixed-point model self-check before changing the scaffold RTL.
2. Build the C++ accuracy, reset, and II=1 testbench. Run an aligned passthrough stub and record the intended GELU accuracy failure.
3. Install the ROM datapath. Verify every ROM literal against `reference.py`.
4. Reject passthrough, valid-gap, and reset-evidence negative controls through the immutable profile.
5. Run the full profile at 100.0 MHz. Audit fresh hashes, coverage, mapped resources, multiplier absence, and the timed path.
6. Record the verdict, commit only verified work, stamp the ledger, and confirm a clean tree.

## Throughput checkpoint

- **Blocking first steps.** Freeze the grid, ROMs, widths, rounding, and gates. Verify the oracle hash and fail the passthrough accuracy control before candidate RTL.
- **Independent workstreams.** n/a: one coupled RTL, reference, and testbench contract does not benefit from parallel writes.
- **Shared mutable state.** One owner writes exp_022 files and metrics. Research records change only after a verified pass. Tools, profiles, baselines, and unrelated experiments remain unchanged.
- **Smallest safe decomposition.** One direct implementation unit keeps ROM literals, model arithmetic, testbench expectations, and mapped audit aligned. This harness has no subagent tool.

## Pre-RTL model prediction

The exhaustive fixed-point model predicts active MSE `7.975051654407269e-07`, full MSE `1.9938846032327744e-07`, active and full MaxAE `0.003975552421307753`, and active DWMSE `2.2312905049350143e-06`. These are model predictions, not hardware measurements. The maximum interpolated correction is 176 raw Q6.10 codes.

## Design revision after measured attempt 1

The first candidate passed exhaustive accuracy, reset, II=1, DSP, and latency checks. The immutable profile and independent mapped audit both measured 196 LUT4 plus 0 TRELLIS_COMB, so the fixed `<140` gate failed. No failed RTL or metrics were committed.

Attack the Premise rejects the assumed need for 64 ROM intervals across `[0, 8)`. The correction rounds to zero from `z = 3.25`, and the research brief already defines GELU's ReLU tail at `|x| >= 4`. The revision keeps the same 0.125 grid, scale-256 nodes, five-bit fraction, shift-add interpolation, and every accuracy gate. It uses 32 ROM intervals across `[0, 4)`, a five-bit index `m[11:7]`, and exact ReLU tails from raw magnitude 4096. The exhaustive input and active ranges do not change.

## Final declaration before measured attempt 3

The 32-entry, five-bit-fraction revision still measured 168 LUT4 plus 0 TRELLIS_COMB. Halving the ROM depth saved 28 LUTs, so ROM depth alone did not close the area gate. The two area candidates shared the untested premise that a five-bit fraction was necessary. The final declaration removes that premise and returns to exp_021's four-bit shift-add shape.

The final grid remains `z_i = i / 8` for `i = 0..32`, with 32 value entries and 32 delta entries. The index is `m[11:7]`. The four-bit fraction is `f = m[6:3]`, so its quantum is eight raw codes and the low three magnitude bits do not affect the output. The value width is six bits. The signed delta width is five bits. The product and aligned numerator widths are nine and eleven signed bits. Exact ReLU tails start at magnitude 4096.

The fixed node codes below come from exhaustive coordinate descent over the nearest scale-256 integer nodes. Each node stays within one code of FP64 round-to-nearest. The search minimizes active MaxAE while preserving every predeclared MSE, full MSE, MaxAE, and DWMSE gate. `V_0 = V_32 = 0`. The final delta is `V_32 - V_31`.

```text
V = [0, 15, 26, 34, 40, 43, 44, 43, 40, 38, 34, 29, 26, 21, 18, 14,
     12, 9, 7, 5, 4, 3, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0]
Delta = [15, 11, 8, 6, 3, 1, -1, -3, -2, -4, -5, -3, -5, -3, -4, -2,
         -3, -2, -2, -1, -1, -1, -1, 0, 0, -1, 0, 0, 0, 0, 0, 0]
```

The interpolation forms `p = Delta_i * f` with four fixed shifted copies and one adder tree. The aligned numerator is `n = 16 * V_i + p`. The correction is `c = floor((n + 2) / 4)`, with ties toward positive infinity. The RTL contains no `*` operator and no general multiplier.

The final exhaustive model predicts active MSE `5.643250445141283e-07`, full MSE `1.41089872045349e-07`, active and full MaxAE `0.004028964062792`, and active DWMSE `1.4614000705802628e-06`. These are model predictions, not hardware measurements. The canonical ROM SHA-256 is `f03be4e4900fce40b66585de3752f453fdf0d81fe97fb4af3dff29d6f26a9e47`.

## Test-first and negative-control results

`python experiments/exp_022_gelu_q610_rom_interp/reference.py --check-rtl` passed the exhaustive model, ROM literal, symmetry, tail, and range checks. The C++ testbench also checks literal FP64 values `GELU(0) = 0`, `GELU(1) = 0.8413447460685429`, and `GELU(-1) = -0.15865525393145707` before simulation.

Before candidate RTL, the aligned one-cycle passthrough stub ran through `q610_single` with every fixed limit. Simulation exited 1 at input raw code 11 with `active or full MaxAE limit failed`. No metrics were published. This is the intended red accuracy control with data and valid aligned.

Each final negative control exited 1, removed stale metrics, and published no replacement.

| Command | Observed rejection |
| --- | --- |
| `Q610_GELU_ROM_NEGATIVE_CONTROL=passthrough bash experiments/exp_022_gelu_q610_rom_interp/run.sh` | `active_MSE=10.638585669257813 exceeds limit 2e-06` |
| `Q610_GELU_ROM_NEGATIVE_CONTROL=gap bash experiments/exp_022_gelu_q610_rom_interp/run.sh` | `stream valid-cycle evidence has gaps or extras; missing=[2] extra=[]` |
| `Q610_GELU_ROM_NEGATIVE_CONTROL=reset bash experiments/exp_022_gelu_q610_rom_interp/run.sh` | `stream reset evidence does not prove synchronous` |

The passthrough control changes both the accuracy trace and matching stream records, so its rejection isolates activation accuracy. The gap control removes one observed valid cycle. The reset control falsifies the reset report after the real synchronous reset checks pass.

## Fresh oracle result

`bash experiments/exp_022_gelu_q610_rom_interp/run.sh` exited 0 and wrote `metrics.json` at `2026-11-28T16:33:25Z`. The profile SHA-256 is `8cfe41067a8da73b961a7ba92c3465f68fd3acfc796df2e9357c1ce192c637fa`. The RTL, testbench, and reference hashes match the files used by the run.

| Quantity | Fixed limit | Fresh measurement |
| --- | --- | --- |
| Exhaustive accuracy and stream coverage | 65,536 unique inputs each | 65,536 each |
| Active range | inclusive `[-8, +8]` | 16,385 inputs |
| Active MSE | at most 2.0e-6 | 5.643250445141283e-07 |
| Full MSE | at most 5.0e-7 | 1.41089872045349e-07 |
| Active MaxAE | at most 0.005 | 0.004028964062792 |
| Full MaxAE | at most 0.005 | 0.004028964062792 |
| Active DWMSE | at most 5.0e-6, sigma 1.5 | 1.4614000705802626e-06 |
| LUT | strictly fewer than 140 | 123 |
| FF | report | 34 |
| DSP | exactly 0 | 0 |
| Latency | at most 3 cycles | 1 cycle |
| Reset | synchronous active-low clear | verified |
| II | 1, no idle input cycles | verified, zero gaps |
| Fmax | report only | 60.7459602355957 MHz |

The fresh source hashes are `5a1a8e7edb5391865bd03f2a0128b3730805862286abe12c9f9be1fd2f57e8a9` for RTL, `eb248dd70b4dd436ac93db61eaefeb09dde50b828940f4ffe87a3079c5a54ef8` for the testbench, and `6bc079953b401793c7ebb4a7099d7e76e58194ce505dbc07b2a773dd25033b57` for the reference. The stream report SHA-256 is `72a0f19870d28cd0ba77bed00b7f4493b44791a66e4bcc5388ca4ffe3ef92731`.

## Explain the number

Measured. The run produced 32,764 unique outputs from raw code `-176` through `32767`. All 65,536 signed inputs appear once in each exhaustive phase. This rules out total datapath removal, constant folding, and a narrowed input range. The active range still contains all 16,385 Q6.10 codes.

Measured. The 34 FFs match one 16-bit input register, one 16-bit output register, and two valid registers. The stream accepts cycles 0 through 65535 and asserts valid on cycles 1 through 65536. Reset evidence covers active-low assertion, synchronous clearing, held reset, release, and an in-flight valid.

Measured. The pre-mapping census contains 88 cells. The 64 `$meminit_v2` cells represent the two 32-entry ROMs. The remaining cells include 6 `$add`, 8 `$mux`, 2 `$memrd`, 1 `$sub`, 1 `$neg`, and the valid registers. The distributed ROM pair is the largest cell group, while the shared interpolation and sign logic determine the rest. The run does not isolate each block's mapped LUT contribution.

Measured. An independent Yosys pass found no pre-mapping `$mul` or `$div` cells. The RTL contains no `*` operator. Final mapped accounting is 123 LUT4 plus 0 TRELLIS_COMB, 34 TRELLIS_FF, and 0 MULT18X18D. LUT therefore means 123. The audit netlist SHA-256 is `78bf5db2a1d9f4ba50d725892137b7ddf2f3b98c1d7e0105c3488024be39178b`.

Measured. The independent route reproduced 60.7459602355957 MHz. Its worst register-to-register path runs from `input_stage1_TRELLIS_FF_Q_2` to `out_code_TRELLIS_FF_Q_1`. The path totals 16.46199994534254 ns, with 5.714999966323376 ns logic and 10.222000002861023 ns routing. Fmax times the ROM interpolation datapath, not an untimed input or output path. The routing report SHA-256 is `2ca92aff59f1f37a91d39618cec6977307d35f139bdeb2573594ffbda40e397d`.

The Fmax value is one seed-1 route at a 100.0 MHz constraint. No achieved-Fmax limit or repeated-seed spread was declared, so this is not a comparative speed claim. The 123-LUT result is 17 LUTs below the fixed area limit. It is not directly comparable with Q8.8 candidates because the scale and oracle differ.

## Bounded diagnosis and applied principles

Three candidate attempts were used. The first 64-entry, five-bit-fraction candidate measured 196 LUTs. The second 32-entry, five-bit-fraction candidate measured 168 LUTs. Halving the ROM depth saved 28 LUTs, so the shared fraction datapath still held the area imbalance. Attack the Premise rejected the assumed need for the fifth fraction bit. The third candidate returned to four bits and fixed optimized integer nodes within one code of FP64 round-to-nearest. It measured 123 LUTs without changing any gate or coverage.

Two audit-script defects appeared after the datapath passed. The census parser first expected the cell name before its count, while Yosys prints the count first. The corrected parser then included synthesized cells because its section boundary was too broad. Both fixes changed only `audit.py`. The final full run reproduced the oracle metrics and mapped audit.

TDD made the passthrough stub fail before candidate RTL. Model the Domain put the grid, ROM values, deltas, widths, and rounding in one executable reference. Attack the Premise replaced ROM-depth and fraction-width assumptions after measured failures. Prove It Works required fresh oracle metrics, final negative controls, and an independent mapped audit. Explain the Number tied area, timing, and accuracy to coverage, hashes, cell counts, and the registered critical path. Show me your work records the forks and checkpoints in `decisions.tsv`.

## Finding and reproduction

The uniform-grid candidate passes every fixed gate. It uses 123 LUTs, 34 FFs, 0 DSPs, and one-cycle latency. MaxAE is 0.004028964062792 and DWMSE is 1.4614000705802626e-06. This closes the standalone Q6.10 GELU area and ML-safe MaxAE gates under the declared exhaustive contract. Downstream Transformer sensitivity remains Track D work.

Run these commands from the repository root after sourcing `tools/env.sh`.

```bash
python experiments/exp_022_gelu_q610_rom_interp/reference.py --check-rtl
python -m unittest discover -s tests -p 'test_q610*.py' -v
bash experiments/exp_022_gelu_q610_rom_interp/run.sh
python experiments/exp_022_gelu_q610_rom_interp/audit.py
```

The final oracle unit run passed 25 tests in 19.660 seconds. The final directory contains no `obj_dir`, `obj_dir_audit`, VCD, or Python cache.
