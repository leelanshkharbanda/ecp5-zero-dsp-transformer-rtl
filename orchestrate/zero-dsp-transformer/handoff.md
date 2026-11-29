# Track B handoff

Date: 2026-11-29
Branch: `research`
HEAD: `4a64b44`

## Verified frontier

- `exp_023_unified_gelu_silu_q610` is the Track A finalist.
- Measured result: 231 LUTs, 35 FFs, 0 DSPs, 1-cycle profile latency, II=1, synchronous reset.
- `exp_025_unified_gelu_silu_q610_timing_audit` routes byte-identical `exp_023` RTL and testbench. Seed 1 achieves 55.7196159362793 MHz, seed 2 achieves 55.533958435058594 MHz, and seed 3 achieves 55.196773529052734 MHz. The median is 55.533958435058594 MHz and the spread is 0.5228424072265625 MHz.
- The timing audit uses one simulation and one netlist for all three routes. Each seed has run count 1. No `--min-fmax` predicate was declared. The fresh profile records no critical path, so no ROM/interpolation timing-limiter claim is made.
- Worst active MaxAE is 0.0044251087806624345. Aggregate active DWMSE is 1.7056024889937295e-06.
- `exp_026` tested one extra ROM-output register and is a negative timing result. It was bit-exact to `exp_023` for 131072/131072 mode/input records with latency 2 and passed reset, II=1, accuracy, and resource checks. It measured 203 LUT4 plus 0 TRELLIS_COMB, 66 FFs, 0 DSPs, 0 DP16KD EBRs, and no pre-mapping `$mul` or `$div`.
- The single fixed `exp_026` three-seed run measured 79.9488296508789, 80.50233459472656, and 84.16799926757812 MHz. The median was 80.50233459472656 MHz and the spread was 4.219169616699219 MHz. It missed the fixed median >=95.0 MHz gate by 14.497665405273438 MHz. Worst MaxAE was 0.0044251087806624345 and aggregate DWMSE was 1.7056024889937295e-06.
- The immutable `exp_026` profile recorded no critical path, so no limiter is claimed. No threshold was weakened, no changed-limit rerun occurred, and no failed RTL or metrics were committed. The failed directory and metrics were removed. `exp_023` and `exp_025` remain the Track A baseline.
- `exp_027` failed the fixed one-bit `E2Softmax` model gate before RTL. The legacy MaxProbErr and MSE values remain historical evidence of the pre-RTL failure. The legacy KL values are invalid because v2 computed KL with overnormalized `q`. The length 256 KL `-0.08425042612852403` must not be used as a valid KL result. No corrected `exp_027` KL verdict is claimed.
- Tools fix `4a64b44` normalizes candidate probability mass before KL, MaxProbErr, and MSE, and records raw mass. The corrected profile SHA-256 is `3d943b71e7ff8659b5611c0950bd10d02345bf5645c49cbba5b52d61ef5e860e`. Independent verification passed 21 focused and 360 full tests. The thresholds remain KL <= 0.05, MaxErr <= 0.125, and MSE <= 5e-5. No RTL was authored and the failed `exp_027` directory was removed.
- The separate Q6.10 cores are `exp_022` GELU at 123 LUTs and `exp_021` SiLU at 151 LUTs.
- The unified core beats their 274-LUT sum and the 292-LUT hierarchy-preserved mux control.
- The legacy Track D oracle is verified in tools commit `593a816`. It proves table export, deterministic compact-probe inference, threshold evaluation, and negative controls, not a downstream pass. The trained Track D v2 oracle is verified in `24da9a8`.
- `exp_024` ran once on the fixed compact probe. Aggregate, GELU, and SiLU each missed the predeclared `cosine >= 0.9999` gate. The profile exited 1 and published no metrics or table sidecars. No threshold was weakened, no measurement was rerun, and no failed RTL or metrics were committed. Zero-retraining viability remains unproven.
- Track B has no committed finalist. The dual-unit Softmax near-miss was 502 LUTs and remains uncommitted.
- Track C has no committed finalist. Exact-bit RMSNorm reached 8191 LUTs and 11 DSPs and is rejected.

## Available harness

- Legacy oracle: `tools/measure_hw.py`, SHA-256 `28d81d5b3c3fc6d38bcd7b995fadb3659b4643544d7df9b80c4308a10409e812`.
- Q6.10 single-input profile: `tools/profiles/q610_single.py`.
- Q6.10 unified profile: `tools/profiles/multi_mode_q610.py`.
- Q6.10 unified multi-seed profile: `tools/profiles/multi_mode_q610_stream.py`, SHA-256 `3dee8669336ba3f8b96544f1d90f7583511a9962927cfe9f8d34efb78c772f49`, verified in `a44cb5a`.
- EBR-aware streaming v2 profiles: `tools/profiles/streaming_softmax_v2.py` and `tools/profiles/streaming_rmsnorm_v2.py`, verified in `664022f`. The Softmax v2 normalization correction is in `4a64b44`, with profile SHA-256 `3d943b71e7ff8659b5611c0950bd10d02345bf5645c49cbba5b52d61ef5e860e` and 21 focused plus 360 full tests passing.
- Legacy Track D sensitivity profile: `tools/profiles/track_d_activation.py`, verified in `593a816`.
- Trained Track D v2 sensitivity profile: `tools/profiles/track_d_activation_v2.py`, verified in `24da9a8`.
- Q8.8 streaming and multi-mode profiles: `tools/profiles/q88_single_stream.py`, `tools/profiles/multi_mode_16b.py`.
- Streaming profiles: `tools/profiles/streaming_softmax.py`, `tools/profiles/streaming_rmsnorm.py`.
- Ledger SHA stamper: `tools/stamp_ledger.py`.
- Local CPU PyTorch environment: `.tools/track-d-venv`.
- Verified environment: Python 3.14.6, Torch 2.15.0, NumPy 2.5.4, SciPy 1.18.1, CUDA unavailable.

## Next run

1. Read `AGENTS.md`, Track B in `RESEARCH_BRIEF.md`, ranked question 1 in `AGENDA.md`, and `orchestrate/zero-dsp-transformer/preferences.md`.
2. Resume at `exp_028`, a two-bit model-only `E2Softmax` experiment. Run the corrected `tools/profiles/streaming_softmax_v2.py --model-check` before any RTL.
3. Keep the 64-row and 256-row accuracy thresholds fixed at KL <= 0.05, MaxErr <= 0.125, and MSE <= 5e-5. Predeclare any later reset, per-element II=1, `<=320` LUT, 0-DSP, `<=1` EBR, and optional latency gates before RTL. Row latency is unmeasured. Do not reuse the invalid legacy `exp_027` KL values as a baseline.
4. Keep `exp_026` closed as a negative timing result. Do not rerun it with changed limits or promote its uncommitted 203-LUT candidate over `exp_023` and `exp_025`.
5. Keep the `exp_024` negative result closed. A new downstream question needs a new predeclaration and fresh artifacts. Do not rerun the failed probe or weaken its gate.
6. After the next six to eight committed experiments, run a fresh synthesizer subagent.

## Standing constraints

- Main context stays thin. No main-thread Verilog authoring or raw EDA log reading.
- Every subagent returns only its requested five-line or three-line summary.
- Use synchronous active-low `rst_n` clearing `valid_out` and back-to-back II=1 evidence.
- Every measured number comes from a fresh verified oracle artifact.
- Use at most three debugging attempts per experiment. Attack the premise after shared failures.
- Keep the max-3 operator/format rotation.
- The user requires poteto-mode on every run. The Skill tool cannot activate it, so read `/Users/leelanshkharbanda/.qoder/skills/poteto-mode/SKILL.md` directly.
