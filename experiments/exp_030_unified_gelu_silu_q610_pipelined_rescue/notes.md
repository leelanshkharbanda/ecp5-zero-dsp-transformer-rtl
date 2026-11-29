# exp_030 registered-ROM Q6.10 rescue

## Question and evidence boundary

Re-capture the deleted `exp_026` registered-ROM architecture with fresh evidence under Rule B. The candidate is a latency-2 version of `exp_023`, not a new activation approximation. Acceptance requires a fresh passing `metrics.json`, independent mapped accounting, and an exhaustive comparison against the committed `exp_023` model. Historical `exp_026` numbers are context only and cannot support this claim.

## Rule A floor proof plan

Before candidate RTL, `floor_control.py` evaluates exact FP64 GELU and SiLU over all 65,536 signed Q6.10 inputs per mode. It rounds to signed Q6.10 with round-to-nearest-even and saturation, then calls the immutable profile's `compute_error_metrics` reduction. The floor must pass every aggregate and per-mode MSE, MaxAE, and DWMSE gate with positive headroom. The artifact records input, FP64 truth, rounded output, and baseline output SHA-256 values.

The same script computes the committed `exp_023` integer model over all 131,072 mode/input records. Its packed int16 output hash is the bit-exact oracle for the candidate. Passthrough and two-cycle latency-only controls must fail both accuracy and bit-exact comparison. `model_control.json` is generated before any candidate RTL and checked again by `run.sh`.

The pre-RTL floor passed. Aggregate active MSE is `5.898853088889422e-08`, full MSE is `1.9422296392198068e-08`, active MaxAE is `0.0004882311235978598`, full MaxAE is `0.00048824656216810375`, and active DWMSE is `7.74023500504664e-08`. GELU active MSE is `4.001792647765493e-08`, full MSE is `1.0005092244512575e-08`, MaxAE is `0.00048820988714527724`, and active DWMSE is `7.748475823824009e-08`. SiLU active MSE is `7.795913530013352e-08`, full MSE is `2.883950053988356e-08`, active MaxAE is `0.0004882311235978598`, full MaxAE is `0.00048824656216810375`, and active DWMSE is `7.731994186269272e-08`. Every gate has positive headroom.

`model_control.json` has SHA-256 `9ed10f055ecbb6bf6ebc5195b59aeb38d8f7ef9259ad1b6c4b992af4db5c407e`. Its input SHA-256 is `feaa48d03c8da471dc3dc764e605a2fb0546826c6175e283de86720607be5723`, FP64 truth SHA-256 is `0d1b1679a5d02e0bfb3f2f7c82d179540b9722008f45bc8e9501c0ed1c1737a0`, and rounded-floor output SHA-256 is `694d8288120e7d4cfd0c226a0799ee61dab95f87e26c38f646b04becfb403c3f`. The `exp_023` packed-output SHA-256 is `79a5e0782e7628e4f286b301acee6ec428417798ed0faf22e10923850b155f8c`. Passthrough and latency-only controls were rejected as required.

## Stage boundary

Copy `exp_023` without changing ROM contents, interpolation coefficients, rounding, tails, or arithmetic. The four ROM arrays feed the mode-selected `value_comb` and `delta_comb` reads. Stage 1 computes the existing magnitude, fraction, sign, and tail metadata, then registers `value_stage2`, `delta_stage2`, `fraction_stage2`, `magnitude_stage2`, `negative_stage2`, `tail_stage2`, and `valid_stage2` immediately after those reads. Stage 2 performs the unchanged interpolation, rounding, sign reconstruction, tail selection, and output register through `y <= result_comb` and `valid_out <= valid_stage2`. There is no additional arithmetic pipeline stage. The result has exactly two cycles of latency.

The recovered `exp_026` RTL is byte-identical to the deleted candidate and has SHA-256 `2f6831c903f3e9de9a9a0e617b3787cccf5ab44693a06d237153baa17af227f7`. It keeps one synchronous `always_ff` block containing the input stage, the one interior post-ROM register stage, and the output stage. The testbench keeps the recovered behavior and adds the independent little-endian int16 record artifact. Its SHA-256 is `57602989e564fc77d693ac008cb77a23161f3cac197305db70cee5fc706ecd92`.

The synchronous active-low `rst_n` clears `valid_out` and the interior in-flight valid. The testbench retains exhaustive accuracy and adds a separate alternating-mode, back-to-back II=1 burst with no idle input cycles.

## Hard gates

- Rule A floor passes aggregate and both per-mode accuracy gates with headroom.
- Candidate outputs match `exp_023` for 65,536 inputs per mode and 131,072 total records.
- Signed Q6.10 scale 1024, mode 0 GELU, mode 1 SiLU, and alternating-mode II=1 streaming.
- Synchronous active-low reset clears output valid and in-flight valid.
- Aggregate active MSE <= 1.173643018944515e-06, full MSE <= 4.207454387702731e-07, active and full MaxAE <= 0.0044251087806624345, and active DWMSE <= 2.031681253174662e-06.
- GELU active MSE <= 5.643250445141283e-07, full MSE <= 1.41089872045349e-07, MaxAE <= 0.004028964062792, and active DWMSE <= 1.4614000705802626e-06. SiLU uses the aggregate limits.
- Additional rescue MaxAE <= 0.0045.
- LUT < 231, FF <= 70, DSP = 0, EBR = 0, and latency exactly 2.
- ECP5-25K CABGA381, 100.0 MHz routing pressure, `--timing-allow-fail`, seeds exactly 1, 2, and 3, and no `--min-fmax`.
- Median Fmax >= 75.0 MHz. The >= 95.0 MHz target is stretch-only and cannot trigger deletion under Rule B.
- No RTL multiplication or division, no pre-mapping `$mul` or `$div`, and no mapped DSP.
- One simulation and one synthesis serve all three routes. Every EDA subprocess has a 60-second timeout.

## Verification plan

`run.sh` verifies the immutable profile and `exp_023` source hashes, removes stale measurement artifacts, records `RUN_STARTED_NS`, checks the deterministic floor, builds one negative-control simulator, and proves `ignored_mode`, `gap`, `reset`, and `bit_exact_mismatch` controls fail. It then invokes the fixed profile once and runs `audit.py`.

`audit.py` verifies the floor artifact, fresh metrics, profile and source hashes, exhaustive coverage, aggregate and per-mode gates, II=1, reset, alternating mode, latency 2, resource ceilings, seeds, commands, reuse counts, timing arithmetic, tool versions, and cleanup. It independently synthesizes the candidate, asserts no pre-mapping `$mul` or `$div`, counts final `DP16KD` and `MULT18X18D` cells, reproduces seed-1 timing, and removes raw logs. The testbench writes an independent packed-output artifact for exhaustive comparison with `exp_023`; `audit.py` verifies its hash and record count.

A hard-gate failure ends the experiment without weakening limits or rerunning changed gates. Passing every hard gate preserves the candidate as Track A finalist even when the 95.0 MHz stretch target is unmet. No critical-path claim is made without fresh path evidence.

## Measured result

The single fixed run completed at `2026-11-29T09:24:16Z` with exit 0. `audit.json` has `status="pass"`. The candidate is bit-exact to `exp_023` for 131072 of 131072 records with zero mismatches. Candidate and baseline packed-output SHA-256 values are both `79a5e0782e7628e4f286b301acee6ec428417798ed0faf22e10923850b155f8c`. The independent record artifact SHA-256 is `ac280556fb6b45ae8ad0c1dfa1648fdb9be14ae986c44a8c10fb154efa7a5404`.

The measured resources are 203 LUT4 plus 0 TRELLIS_COMB, 66 FFs, 0 DSPs, 0 DP16KD EBRs, and exactly 2 cycles of latency. The independent map reproduces 203 LUTs and 66 FFs, finds no `MULT18X18D` or `DP16KD`, and asserts no pre-mapping `$mul` or `$div`. The immutable profile records one Verilator build, one simulation, one synthesis, and three routes.

All three routes used ECP5-25K CABGA381 at 100.0 MHz with `--timing-allow-fail` and no `--min-fmax`. Seed 1 achieved `79.9488296508789` MHz, seed 2 achieved `80.50233459472656` MHz, and seed 3 achieved `84.16799926757812` MHz. The median is `80.50233459472656` MHz and the spread is `4.219169616699219` MHz. The hard median floor of 75.0 MHz passes. The 95.0 MHz stretch target is unmet by `14.497665405273438` MHz and does not block promotion under Rule B.

Aggregate active MSE is `8.555946819951857e-07`, full MSE is `2.7757011366901384e-07`, active and full MaxAE are `0.0044251087806624345`, and active DWMSE is `1.7056024889937295e-06`. GELU active MSE is `5.375463450458566e-07`, full MSE is `1.3439478856775452e-07`, active and full MaxAE are `0.004028964062792`, and active DWMSE is `1.3795237248127967e-06`. SiLU active MSE is `1.173643018944515e-06`, full MSE is `4.207454387702731e-07`, active and full MaxAE are `0.0044251087806624345`, and active DWMSE is `2.031681253174662e-06`. Every aggregate and per-mode gate passes. The additional rescue MaxAE limit of 0.0045 passes.

Against the committed `exp_023` and `exp_025` baseline, `exp_030` uses 28 fewer LUTs, 31 more FFs, and one additional latency cycle. Its median Fmax is `24.968376159667966` MHz higher and its spread is `3.6963272094726565` MHz wider. Accuracy is unchanged. The candidate therefore dominates on area and median speed while trading higher FF count and latency. Rule B preserves it as the Track A finalist.

The independent seed-1 audit records a `12.508000127971172` ns path from `magnitude_stage2_TRELLIS_FF_Q_8` to `y_TRELLIS_FF_Q_14`. This is fresh seed-1 path evidence only. It does not establish a cross-seed timing limiter. The measured three-seed median remains the speed claim.

The four negative controls failed for their intended reasons. The immutable profile SHA-256 is `3dee8669336ba3f8b96544f1d90f7583511a9962927cfe9f8d34efb78c772f49`. Tool versions are Verilator `5.055 devel rev v5.054-404-gf01db861b (mod)`, Yosys `0.71+128 (git sha1 8759daead, Release, Clang /usr/local/osxcross/target/bin/aarch64-apple-darwin25.5-clang++ 21.1.8)`, and nextpnr-ecp5 `nextpnr-0.11.1-127-gc54af70b`. Generated directories, VCD files, raw logs, and Python caches are absent.
