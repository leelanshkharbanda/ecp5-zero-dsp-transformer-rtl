# Track D handoff

Date: 2026-11-29
Branch: `research`
HEAD: `e8c842b`

## Verified frontier

- `exp_023_unified_gelu_silu_q610` is the Track A finalist.
- Measured result: 231 LUTs, 35 FFs, 0 DSPs, 55.7196159362793 MHz on seed 1, 1-cycle profile latency, II=1, synchronous reset.
- Worst active MaxAE is 0.0044251087806624345. Aggregate active DWMSE is 1.7056024889937295e-06.
- The separate Q6.10 cores are `exp_022` GELU at 123 LUTs and `exp_021` SiLU at 151 LUTs.
- The unified core beats their 274-LUT sum and the 292-LUT hierarchy-preserved mux control.
- Track A has no three-seed timing sweep yet.
- Track B has no committed finalist. The dual-unit Softmax near-miss was 502 LUTs and remains uncommitted.
- Track C has no committed finalist. Exact-bit RMSNorm reached 8191 LUTs and 11 DSPs and is rejected.

## Available harness

- Legacy oracle: `tools/measure_hw.py`, SHA-256 `28d81d5b3c3fc6d38bcd7b995fadb3659b4643544d7df9b80c4308a10409e812`.
- Q6.10 single-input profile: `tools/profiles/q610_single.py`.
- Q6.10 unified profile: `tools/profiles/multi_mode_q610.py`.
- Q8.8 streaming and multi-mode profiles: `tools/profiles/q88_single_stream.py`, `tools/profiles/multi_mode_16b.py`.
- Streaming profiles: `tools/profiles/streaming_softmax.py`, `tools/profiles/streaming_rmsnorm.py`.
- Ledger SHA stamper: `tools/stamp_ledger.py`.
- Local CPU PyTorch environment: `.tools/track-d-venv`.
- Verified environment: Python 3.14.6, Torch 2.15.0, NumPy 2.5.4, SciPy 1.18.1, CUDA unavailable.

## Interrupted Track D oracle work

The first Track D profile agent failed with `fetch failed` before creating `tools/profiles/track_d_activation.py`. The following uncommitted files are salvageable:

- `tests/test_track_d_activation.py`
- `tests/test_track_d_activation_identity.py`
- `tests/fixtures/track_d_activation_identity/rtl/track_d_identity_q610.sv`
- `tools/profiles/track_d_activation_export.cpp`
- `tools/profiles/track_d_activation_decisions.tsv`

Do not assume these files pass. Inspect them in a fresh subagent and either complete them or replace them with a smaller test-first implementation.

## Next run

1. Read `AGENTS.md`, Track D in `RESEARCH_BRIEF.md`, ranked question 1 in `AGENDA.md`, and `orchestrate/zero-dsp-transformer/preferences.md`.
2. Spawn a fresh harness subagent to finish `tools/profiles/track_d_activation.py`.
   - Export all 65,536 Q6.10 codes for GELU and SiLU from the exp_023 RTL with Verilator.
   - Run deterministic compact PyTorch Transformer inference with fixed weights and seeded synthetic tokens.
   - Report hidden-state cosine, perplexity delta, top-1 agreement, activation MSE, and activation MaxAE.
   - Use 60-second subprocess timeouts and fresh `metrics.json`.
   - Prove an identity RTL baseline gives zero delta and a perturbed table fails strict thresholds.
   - Update `skills/hw-eval/SKILL.md` and commit with a `tools:` message.
3. Spawn a fresh experiment subagent for `exp_024_track_d_unified_q610_sensitivity`.
   - Predeclare cosine, perplexity-delta, top-1, activation-MSE, and MaxAE thresholds before running.
   - Use the exact exp_023 RTL tables and the new Track D profile.
   - On pass, update notes, `LEDGER.csv`, `AGENDA.md`, `decisions.tsv`, and `INSIGHTS.md`, commit, and stamp the real SHA.
4. After the next six to eight committed experiments, run a fresh synthesizer subagent.

## Standing constraints

- Main context stays thin. No main-thread Verilog authoring or raw EDA log reading.
- Every subagent returns only its requested five-line or three-line summary.
- Use synchronous active-low `rst_n` clearing `valid_out` and back-to-back II=1 evidence.
- Every measured number comes from a fresh verified oracle artifact.
- Use at most three debugging attempts per experiment. Attack the premise after shared failures.
- Keep the max-3 operator/format rotation.
- The user requires poteto-mode on every run. The Skill tool cannot activate it, so read `/Users/leelanshkharbanda/.qoder/skills/poteto-mode/SKILL.md` directly.
