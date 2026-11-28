# Track D handoff

Date: 2026-11-28
Branch: `research`
HEAD: post-`exp_025` timing audit on `research`

## Verified frontier

- `exp_023_unified_gelu_silu_q610` is the Track A finalist.
- Measured result: 231 LUTs, 35 FFs, 0 DSPs, 1-cycle profile latency, II=1, synchronous reset.
- `exp_025_unified_gelu_silu_q610_timing_audit` routes byte-identical `exp_023` RTL and testbench. Seed 1 achieves 55.7196159362793 MHz, seed 2 achieves 55.533958435058594 MHz, and seed 3 achieves 55.196773529052734 MHz. The median is 55.533958435058594 MHz and the spread is 0.5228424072265625 MHz.
- The timing audit uses one simulation and one netlist for all three routes. Each seed has run count 1. No `--min-fmax` predicate was declared. The fresh profile records no critical path, so no ROM/interpolation timing-limiter claim is made.
- Worst active MaxAE is 0.0044251087806624345. Aggregate active DWMSE is 1.7056024889937295e-06.
- The separate Q6.10 cores are `exp_022` GELU at 123 LUTs and `exp_021` SiLU at 151 LUTs.
- The unified core beats their 274-LUT sum and the 292-LUT hierarchy-preserved mux control.
- The Track D oracle is verified in tools commit `593a816`. It proves table export, deterministic compact-probe inference, threshold evaluation, and negative controls, not a downstream pass.
- `exp_024` ran once on the fixed compact probe. Aggregate, GELU, and SiLU each missed the predeclared `cosine >= 0.9999` gate. The profile exited 1 and published no metrics or table sidecars. No threshold was weakened, no measurement was rerun, and no failed RTL or metrics were committed. Zero-retraining viability remains unproven.
- Track B has no committed finalist. The dual-unit Softmax near-miss was 502 LUTs and remains uncommitted.
- Track C has no committed finalist. Exact-bit RMSNorm reached 8191 LUTs and 11 DSPs and is rejected.

## Available harness

- Legacy oracle: `tools/measure_hw.py`, SHA-256 `28d81d5b3c3fc6d38bcd7b995fadb3659b4643544d7df9b80c4308a10409e812`.
- Q6.10 single-input profile: `tools/profiles/q610_single.py`.
- Q6.10 unified profile: `tools/profiles/multi_mode_q610.py`.
- Q6.10 unified multi-seed profile: `tools/profiles/multi_mode_q610_stream.py`, SHA-256 `3dee8669336ba3f8b96544f1d90f7583511a9962927cfe9f8d34efb78c772f49`, verified in `a44cb5a`.
- Track D sensitivity profile: `tools/profiles/track_d_activation.py`, verified in `593a816`.
- Q8.8 streaming and multi-mode profiles: `tools/profiles/q88_single_stream.py`, `tools/profiles/multi_mode_16b.py`.
- Streaming profiles: `tools/profiles/streaming_softmax.py`, `tools/profiles/streaming_rmsnorm.py`.
- Ledger SHA stamper: `tools/stamp_ledger.py`.
- Local CPU PyTorch environment: `.tools/track-d-venv`.
- Verified environment: Python 3.14.6, Torch 2.15.0, NumPy 2.5.4, SciPy 1.18.1, CUDA unavailable.

## Next run

1. Read `AGENTS.md`, Track B in `RESEARCH_BRIEF.md`, ranked question 1 in `AGENDA.md`, and `orchestrate/zero-dsp-transformer/preferences.md`.
2. Start a fresh bounded Softmax experiment. The premise is a two-pass row protocol with one shared `Log2Exp` unit. Store 4-bit log2 codes against a fixed row reference during input, finalize the online max, rebase the stored codes, then normalize through one shared `ALDivision` path at one element per cycle.
3. Fix the 64-row and 256-row accuracy, reset, per-element II=1, and LUT gates before RTL. Row latency is unmeasured. Do not retry the committed-none 502-LUT dual-unit shape.
4. Keep the `exp_024` negative result closed. A new downstream question needs a new predeclaration and fresh artifacts. Do not rerun the failed probe or weaken its gate.
5. After the next six to eight committed experiments, run a fresh synthesizer subagent.

## Standing constraints

- Main context stays thin. No main-thread Verilog authoring or raw EDA log reading.
- Every subagent returns only its requested five-line or three-line summary.
- Use synchronous active-low `rst_n` clearing `valid_out` and back-to-back II=1 evidence.
- Every measured number comes from a fresh verified oracle artifact.
- Use at most three debugging attempts per experiment. Attack the premise after shared failures.
- Keep the max-3 operator/format rotation.
- The user requires poteto-mode on every run. The Skill tool cannot activate it, so read `/Users/leelanshkharbanda/.qoder/skills/poteto-mode/SKILL.md` directly.
