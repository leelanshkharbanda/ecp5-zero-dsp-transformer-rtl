---
name: hw-eval
description: Run or review ECP5 25k hardware experiments with immutable measurement profiles. Use when creating RTL candidates, checking exhaustive Q8.8 or Q6.10 accuracy, mode-selected GELU/SiLU in Q8.8 or Q6.10, streaming attention-row Softmax, 64-element streaming RMSNorm vectors with outlier and epsilon-sensitive regimes, II=1 streaming, auditing synchronous reset or multi-seed Fmax spread, interpreting LUT/FF/DSP/Fmax/latency results, recording measured evidence, or stamping ledger commit SHAs.
---

# Evaluate hardware experiments

## Before the run

1. Read `AGENTS.md`, `AGENDA.md`, and the latest baseline notes.
2. Source `tools/env.sh` from Bash or Zsh. Use the local CAD suite and Python environment.
3. Choose a new experiment directory. Keep `rtl/`, `tb/`, `reference.py`, and `run.sh` separate from the baseline.
4. Write the falsifiable predicate and its accuracy limits before implementing RTL.
5. Add reference and testbench checks first. Keep the FP64 reference independent of the RTL.
6. Select the immutable profile by contract: `tools/measure_hw.py` for legacy signed Q8.8 single-input operations, `tools/profiles/q88_single_stream.py` for signed Q8.8 reset/II=1 and multi-seed timing audits, `tools/profiles/q610_single.py` for signed Q6.10 single-input operations, `tools/profiles/multi_mode_16b.py` for mode-selected signed Q8.8 GELU/SiLU, `tools/profiles/multi_mode_q610.py` for mode-selected signed Q6.10 GELU/SiLU, `tools/profiles/multi_mode_q610_stream.py` for Q6.10 multi-mode multi-seed timing audits, `tools/profiles/streaming_softmax.py` for 64-element and 256-element attention rows, or `tools/profiles/streaming_rmsnorm.py` for 64-element RMSNorm vectors.

## Q6.10 single-input profile

Use `q610_single` for signed 16-bit Q6.10 operations. It fixes the scale at 1024.0, drives all 65,536 codes, and measures the active range `[-8,+8]` plus the full range.

```bash
source tools/env.sh
python tools/profiles/q610_single.py EXPERIMENT \
  --top TOP \
  --package CABGA381 \
  --freq 100.0 \
  --seed 1 \
  --max-active-mse LIMIT \
  --max-full-mse LIMIT \
  --max-active-max-abs-error LIMIT
```

The frequency constraint defaults to `--freq 100.0`. A routed result below 100 MHz remains reportable; add `--min-fmax MHZ` only when the experiment explicitly declares a speed predicate. Each nextpnr command includes `--timing-allow-fail`, so a timing miss produces metrics rather than a tool exit failure. Accuracy predicates are optional and must be declared before implementation. Every Verilator, Yosys, and nextpnr invocation has a hard 60-second timeout.

### Testbench evidence contract

The C++ testbench receives `+stream_report=PATH` from the profile and writes two fresh artifacts:

1. stdout contains exactly 65,536 unique TSV records: `input<TAB>output<TAB>latency`. Inputs and outputs are signed int16; the input set is exhaustive.
2. The JSON stream report contains `schema_version=1`, `input_count`, `first_accept_cycle`, `last_accept_cycle`, `input_interval_cycles=1`, `latency_cycles`, `probe_end_cycle`, `valid_cycles`, `records`, and `reset`.
   - `records` contains one `[accept_cycle,input,output_cycle,output]` array per accepted input, in acceptance order.
   - `valid_cycles` lists every cycle with `valid_out=1`, in order, and must equal the records' output cycles.
   - The burst accepts one input every cycle with contiguous acceptance cycles and no idle input cycles.
   - `reset` proves `active_low`, `synchronous`, `valid_out_low_after_assertion`, `valid_out_low_after_release`, and `cleared_inflight_valid`; the testbench asserts active-low `rst_n` while a valid output is in flight and checks the synchronous clearing edge.

The profile independently rejects missing or duplicate records, int16/cycle range violations, valid gaps, output-cycle or input/output misalignment, incomplete reset evidence, and any report whose claims do not prove II=1. It cross-checks every stream output and its latency against the exhaustive accuracy trace.

### Metrics evidence contract

Accept only exit 0 with a newly written `metrics.json`. Verify:

- `profile_name=q610_single` and `oracle_sha256` equals the profile file's SHA-256.
- `input.scale=1024.0`, `input.exhaustive=true`, and 65,536 accuracy and stream vectors.
- `verification.ii=1`, `back_to_back=true`, `valid_gaps=0`, and `reset_clears_valid_out=true`.
- `LUT=LUT4+TRELLIS_COMB`, FF, DSP, achieved Fmax, and latency from the same run.
- `active_MSE`, `full_MSE`, `active_max_abs_error`, and `active_DWMSE`; DWMSE normalizes Gaussian input-PDF weights with sigma 1.5 over the active samples.
- Tool versions, target settings, commands, source hashes, and `eda_timeout_seconds=60`.

A failed run removes stale metrics and writes no replacement. A passing run removes `obj_dir`, VCDs, and Python caches before atomically writing metrics.

Run the focused regression suite and the registered passthrough proof:

```bash
python -m unittest discover -s tests -p 'test_q610*.py' -v
tests/fixtures/q610_passthrough/run.sh
```

The integration suite includes a deliberately gapped stream negative control that must fail without producing or reusing metrics.

## Q8.8 streaming multi-seed profile

Use `q88_single_stream` for signed 16-bit Q8.8 single-input operations that need the Q-A1 synchronous-reset, back-to-back II=1, and multi-seed timing contract. It fixes the scale at 256.0 and measures the inclusive active range `[-8,+8]` plus the full range.

```bash
source tools/env.sh
python tools/profiles/q88_single_stream.py EXPERIMENT \
  --top TOP \
  --package CABGA381 \
  --freq 100.0 \
  --seeds 1,2,3 \
  --max-active-mse LIMIT \
  --max-full-mse LIMIT \
  --max-active-max-abs-error LIMIT
```

`--seeds` is a predeclared, ordered, unique comma-separated list and defaults to `1`. The frequency constraint defaults to `--freq 100.0`; lower achieved Fmax remains reportable unless `--min-fmax MHZ` is explicit, in which case every seed must pass. Each nextpnr command includes `--timing-allow-fail` so a timing miss produces metrics instead of a tool exit failure. One exhaustive simulation and one Yosys netlist are reused across all routes. Each seed gets its own nextpnr config, report, and log. A fresh `metrics.json` is atomically published only after every seed succeeds; any failure removes stale metrics and writes no replacement. Every Verilator, simulation, Yosys, nextpnr, and tool-version invocation has a hard 60-second timeout.

### Testbench evidence contract

The C++ testbench receives `+stream_report=PATH` and writes two fresh artifacts:

1. stdout contains exactly 65,536 unique TSV records: `input<TAB>output<TAB>latency`. Inputs and outputs are signed int16 and the input set is exhaustive.
2. The JSON stream report contains `schema_version=1`, `input_count`, `first_accept_cycle`, `last_accept_cycle`, `input_interval_cycles=1`, `input_valid_cycles`, `latency_cycles`, `probe_end_cycle`, `valid_cycles`, `records`, and `reset`.
   - `input_valid_cycles` is the contiguous acceptance-cycle list, proving one input every cycle with no idle draining.
   - `records` contains one `[accept_cycle,input,output_cycle,output]` array per accepted input, in acceptance order.
   - `valid_cycles` lists every observed `valid_out=1` cycle and must equal the records' output cycles.
   - `reset` proves `active_low`, `synchronous`, `valid_out_low_after_assertion`, `valid_out_low_after_release`, and `cleared_inflight_valid`; the testbench asserts active-low `rst_n` while a valid output is in flight and checks the synchronous clearing edge.

The profile independently rejects missing or duplicate records, int16/cycle violations, valid gaps or duplicate valid cycles, idle input evidence, stale or misaligned outputs, inconsistent latency, incomplete reset evidence, and any report whose claims do not prove II=1. It cross-checks every stream output and its latency against the exhaustive accuracy trace.

### Metrics evidence contract

Accept only exit 0 with a newly written `metrics.json`. Verify:

- `profile_name=q88_single_stream` and `oracle_sha256` equals the profile file's SHA-256.
- `input.scale=256.0`, `input.exhaustive=true`, and 65,536 accuracy and stream vectors.
- `verification.ii=1`, `back_to_back=true`, `idle_input_cycles=0`, `valid_gaps=0`, and `reset_clears_valid_out=true`.
- `LUT=LUT4+TRELLIS_COMB`, FF, DSP, latency, active/full MSE, active MaxAE, and Gaussian-PDF-weighted active DWMSE with sigma 1.5 from the same run.
- `timing.results` records every seed's achieved Fmax; `timing.median`, `min`, `max`, and `spread` summarize them. Top-level `Fmax` is the median.
- `reuse` records one simulation, one synthesis, the route count, and trace/netlist hashes; per-seed routing report/log/config hashes bind the timing evidence.
- Tool versions, target settings, commands, source hashes, and `eda_timeout_seconds=60`.

Run the focused regression suite and registered passthrough proof:

```bash
python -m unittest discover -s tests -p 'test_q88_single_stream*.py' -v
tests/fixtures/q88_single_stream_passthrough/run.sh
```

The integration suite includes deliberately gapped and misaligned stream negative controls that must fail without producing or reusing metrics. The passthrough's zero-error metrics prove scaling, reset, stream evidence, reuse, and timing plumbing only, not activation accuracy.

## Multi-mode 16-bit GELU/SiLU profile

Use `multi_mode_16b` for one signed Q8.8 datapath with runtime `mode=0` selecting GELU and `mode=1` selecting SiLU. Research runs use the profile's independent built-in FP64 references and omit `--reference`; the explicit `reference(values, modes)` override is reserved for plumbing fixtures and is marked `research_use=false` in metrics.

```bash
source tools/env.sh
python tools/profiles/multi_mode_16b.py EXPERIMENT \
  --top TOP \
  --package CABGA381 \
  --freq 100.0 \
  --seed 1 \
  --max-active-mse LIMIT \
  --max-full-mse LIMIT \
  --max-active-max-abs-error LIMIT
```

The profile drives all 65,536 signed Q8.8 codes independently for each mode, then a separate 131,072-record mixed-mode burst that alternates mode every accepted cycle. Accuracy limits apply to the aggregate and to each mode independently, so one mode cannot hide the other's regression. The active range is inclusive `[-8,+8]`; DWMSE uses normalized Gaussian input-PDF weights with sigma 1.5. The frequency constraint defaults to `--freq 100.0`, lower achieved Fmax remains reportable unless `--min-fmax MHZ` is explicit, and every Verilator, Yosys, nextpnr, and simulation invocation has a hard 60-second timeout. Each nextpnr command includes `--timing-allow-fail`, so a timing miss produces metrics instead of a tool exit failure.

### Testbench evidence contract

The C++ testbench receives `+stream_report=PATH` and writes two fresh artifacts:

1. stdout contains exactly 131,072 TSV records: `mode<TAB>input<TAB>output<TAB>latency`. Mode is 0 or 1, input/output are signed int16, and each mode covers every signed 16-bit input exactly once.
2. The JSON stream report contains `schema_version=1`, `input_count`, `first_accept_cycle`, `last_accept_cycle`, `input_interval_cycles=1`, `input_valid_cycles`, `latency_cycles`, `probe_end_cycle`, `valid_cycles`, `records`, and `reset`.
   - `records` contains one `[accept_cycle,mode,input,output_cycle,output]` array per accepted input, in acceptance order.
   - Mode alternates on every record; `input_valid_cycles` is the contiguous acceptance-cycle list, proving back-to-back II=1 with no idle input cycles.
   - `valid_cycles` lists every `valid_out=1` cycle in order and must equal the records' output cycles.
   - `reset` proves `active_low`, `synchronous`, `valid_out_low_after_assertion`, `valid_out_low_after_release`, and `cleared_inflight_valid`; the testbench asserts active-low `rst_n` while a valid output is in flight and checks the synchronous clearing edge.

The profile rejects ignored or invalid modes, missing or duplicate mode/input records, valid gaps, idle input evidence, stale or misaligned outputs, inconsistent latency, incomplete reset evidence, and any stream/accuracy domain mismatch. It cross-checks every mixed-mode output against the separate exhaustive accuracy trace.

### Metrics evidence contract

Accept only exit 0 with a newly written `metrics.json`. Verify:

- `profile_name=multi_mode_16b` and `oracle_sha256` equals the profile file's SHA-256.
- `input.scale=256.0`, `input.total_vectors=131072`, `input.exhaustive_per_mode=true`, and 65,536 accuracy/stream records for each of GELU and SiLU.
- `reference.kind=builtin_fp64_activation_reference` for research; fixture overrides must be `explicit_fixture_override` with `research_use=false`.
- `verification.mixed_mode=true`, `interleaved=true`, `ii=1`, `back_to_back=true`, `idle_input_cycles=0`, `valid_gaps=0`, and `reset_clears_valid_out=true`.
- `accuracy.aggregate` and `accuracy.per_mode.{gelu,silu}` each report active/full MSE, active/full MaxAE, active DWMSE, and `dwmse_sigma=1.5`.
- `LUT=LUT4+TRELLIS_COMB`, FF, DSP, achieved Fmax, and latency from the same run.
- Tool versions, target settings, commands, source hashes, and `eda_timeout_seconds=60`.

A failed run removes stale metrics and writes no replacement. A passing run removes `obj_dir`, VCDs, and Python caches before atomically writing metrics. Run the focused regression suite and registered passthrough proof:

```bash
python -m unittest discover -s tests -p 'test_multi_mode*.py' -v
tests/fixtures/multi_mode_passthrough/run.sh
```

The integration suite includes deliberately ignored-mode and gapped-stream negative controls that must fail without producing or reusing metrics. The passthrough's zero-error metrics prove mode dispatch and evidence plumbing only, not GELU or SiLU accuracy.

## Q6.10 multi-mode GELU/SiLU profile

Use `multi_mode_q610` for one signed Q6.10 datapath with runtime `mode=0` selecting GELU and `mode=1` selecting SiLU. Research runs use the built-in independent FP64 references. The `--fixture-reference` override accepts only the SHA-256-bound passthrough self-test and marks metrics with `research_use=false`.

```bash
source tools/env.sh
python tools/profiles/multi_mode_q610.py EXPERIMENT \
  --top TOP \
  --package CABGA381 \
  --freq 100.0 \
  --seed 1 \
  --max-active-mse LIMIT \
  --max-full-mse LIMIT \
  --max-active-max-abs-error LIMIT
```

The profile fixes the scale at 1024.0 and drives all 65,536 signed codes independently for each mode. A separate 131,072-record burst alternates mode every accepted cycle with no idle input cycles. Accuracy limits apply to the aggregate and each mode. The active range is inclusive `[-8,+8]`, and DWMSE uses normalized Gaussian input-PDF weights with sigma 1.5. The frequency constraint defaults to `--freq 100.0`; lower achieved Fmax remains reportable unless `--min-fmax MHZ` is explicit. Every Verilator, simulation, Yosys, nextpnr, and tool-version call has a hard 60-second timeout. Each nextpnr command includes `--timing-allow-fail`.

### Testbench evidence contract

The C++ testbench receives `+stream_report=PATH` and writes two fresh artifacts:

1. Stdout contains exactly 131,072 TSV records: `mode<TAB>input<TAB>output<TAB>latency`. Mode is 0 or 1, input and output are signed int16, and each mode covers every signed 16-bit input exactly once.
2. The JSON stream report contains `schema_version=1`, `input_count`, contiguous `first_accept_cycle` through `last_accept_cycle`, `input_interval_cycles=1`, `input_valid_cycles`, `latency_cycles`, `probe_end_cycle`, `valid_cycles`, `records`, and `reset`.
   - Each record is `[accept_cycle,mode,input,output_cycle,output]` in acceptance order.
   - Mode alternates on every record. `input_valid_cycles` equals the contiguous acceptance-cycle list.
   - `valid_cycles` equals the records' output cycles exactly. Missing, duplicate, stale, gapped, or misaligned outputs fail.
   - `reset` proves `active_low`, `synchronous`, `valid_before_assertion`, `valid_out_low_after_assertion`, `valid_out_low_after_release`, and `cleared_inflight_valid`.

The profile rejects ignored mode, invalid mode, missing or duplicate records, valid gaps, idle input evidence, inconsistent latency, incomplete reset evidence, and any stream output that differs from the accuracy trace. It rejects outputs that are identical for every paired mode input. Metrics retain per-mode near-zero, tail, and outlier coverage plus the observed mode-switch count.

### Metrics evidence contract

Accept only exit 0 with a newly written `metrics.json`. Verify:

- `profile_name=multi_mode_q610` and `oracle_sha256` equals the profile file's SHA-256.
- `input.scale=1024.0`, `input.total_vectors=131072`, `input.exhaustive_per_mode=true`, and 65,536 accuracy and stream records per mode.
- `reference.kind=builtin_fp64_activation_reference` for research. The self-test override is `explicit_fixture_override` with `research_use=false`.
- `verification.mixed_mode=true`, `interleaved=true`, `ii=1`, `back_to_back=true`, `idle_input_cycles=0`, `valid_gaps=0`, and `reset_clears_valid_out=true`.
- `accuracy.aggregate` and `accuracy.per_mode.{gelu,silu}` each report active and full MSE, active and full MaxAE, active DWMSE, and `dwmse_sigma=1.5`.
- `LUT=LUT4+TRELLIS_COMB`, FF, DSP, achieved Fmax, and latency from the same run.
- Tool versions, target settings, commands, source hashes, reset evidence, regime coverage, mode-switch count, stream-report hash, and `eda_timeout_seconds=60`.

A failed run removes stale metrics and writes no replacement. A passing run removes `obj_dir`, VCDs, and Python caches before atomically writing metrics. Run the focused suite and registered dual-mode baseline:

```bash
python -m unittest discover -s tests -p 'test_multi_mode_q610*.py' -v
tests/fixtures/multi_mode_q610_passthrough/run.sh
```

The suite includes ignored-mode, reset-not-clearing, valid-gap, and mixed-stream misalignment negative controls. The passthrough's zero-error metrics prove Q6.10 scaling, mode dispatch, reset, II=1 evidence, and EDA plumbing only. They do not prove GELU or SiLU accuracy.

## Q6.10 multi-mode multi-seed timing profile
Use `multi_mode_q610_stream` for a three-seed timing audit of an unchanged signed Q6.10 mode-selected GELU/SiLU datapath. It reuses the `multi_mode_q610` behavioral contract and adds ordered nextpnr seeds. Research runs use the built-in FP64 references and omit `--fixture-reference`.
```bash
source tools/env.sh
python tools/profiles/multi_mode_q610_stream.py EXPERIMENT \
  --top unified_gelu_silu_q610 --package CABGA381 --freq 100.0 --seeds 1,2,3 \
  --max-active-mse 1.173643018944515e-06 --max-full-mse 4.207454387702731e-07 \
  --max-active-max-abs-error 0.0044251087806624345
```
`--seeds` is an ordered, unique comma-separated list of positive integers and defaults to `1`. The `--seed SEED` alias preserves the single-seed `multi_mode_q610` CLI. The profile drives all 65,536 signed Q6.10 codes independently for each mode, then a separate 131,072-record alternating-mode II=1 burst. It enforces the same mode-dispatch, accuracy, stream, reset, and accuracy/stream equality rules as `multi_mode_q610`.

One Verilator build, one simulation, and one Yosys netlist serve every requested seed. Each seed gets its own nextpnr config, report, and log. Every EDA call has a hard 60-second timeout. Each route uses `--freq 100.0` and `--timing-allow-fail` by default. A sub-constraint result remains reportable unless `--min-fmax MHZ` is explicit, in which case every seed must pass.
### Metrics evidence contract
Accept only exit 0 with a newly written `metrics.json`. Verify:

- `profile_name=multi_mode_q610_stream`, `oracle_sha256`, and `behavioral_contract.sha256` match the profile files used by the run.
- `input.scale=1024.0`, `input.total_vectors=131072`, `input.exhaustive_per_mode=true`, and 65,536 accuracy and stream records per mode.
- `verification.mixed_mode=true`, `interleaved=true`, `accuracy_stream_equal=true`, `ii=1`, `back_to_back=true`, `idle_input_cycles=0`, `valid_gaps=0`, and complete synchronous-reset evidence.
- `accuracy.aggregate` and `accuracy.per_mode.{gelu,silu}` retain active/full MSE, active/full MaxAE, active DWMSE, and `dwmse_sigma=1.5`.
- `target.seeds` preserves the requested order. `timing.results` contains every seed. `timing.median/min/max/spread` summarizes the results, and top-level `Fmax` equals the median.
- `reuse` records one Verilator build, one simulation, one synthesis, the route count, and trace/netlist hashes. `routing_evidence` binds each seed's report, log, and config hashes.
- Tool versions, commands, source hashes, stream-report hash, regime coverage, mode-switch count, and `eda_timeout_seconds=60` come from the same run.

A failed run removes stale metrics and publishes no replacement. A passing run removes `obj_dir`, VCDs, and Python caches before atomically publishing metrics. Run the focused suite and registered identity proof:

```bash
source tools/env.sh
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p 'test_multi_mode_q610_stream*.py' -v
PYTHONDONTWRITEBYTECODE=1 tests/fixtures/multi_mode_q610_stream_passthrough/run.sh
```

The suite includes ignored-mode, gapped and misaligned stream, false reset evidence, duplicate/invalid seed, explicit-minimum, and later-route-failure controls. The identity fixture proves scaling, mode handling, reset, II=1, reuse, atomic publication, and timing plumbing only. It provides no activation accuracy or research timing claim.
## Track D activation sensitivity profile

Use `track_d_activation` to export exact signed Q6.10 GELU and SiLU tables from one mode-selected RTL source, then measure downstream sensitivity in a fixed compact Transformer. This profile simulates and runs CPU Torch inference. It does not synthesize, route, or measure hardware timing.

Research runs use separate FP32 references. Mode 0 uses `F.gelu(x, approximate="none")`. Mode 1 uses `F.silu(x)`. The quantized model replaces only the activation with the exported RTL table. The registered identity self-test uses a Q6.10 identity reference and sets `research_use=false`.

```bash
source tools/env.sh
.tools/track-d-venv/bin/python tools/profiles/track_d_activation.py \
  --rtl experiments/exp_023_unified_gelu_silu_q610/rtl/unified_gelu_silu_q610.sv \
  --top unified_gelu_silu_q610 \
  --output-metrics EXPERIMENT/metrics.json \
  --model-config '{"vocab_size":32,"d_model":16,"n_layers":2,"n_heads":2,"d_ff":32,"seq_len":8,"batch_size":2}' \
  --seeds 11,22,33 \
  --max-activation-mse LIMIT \
  --max-activation-max-ae LIMIT \
  --max-perplexity-delta LIMIT \
  --min-final-hidden-cosine LIMIT \
  --min-top1-agreement LIMIT
```

Declare all five limits before the run. The profile has no built-in research thresholds. The perplexity limit applies to the absolute value of the signed delta. Limits apply to the aggregate and to GELU and SiLU separately.

### Fixed model contract

The standard config uses vocab size 32, model width 16, two pre-LN causal self-attention blocks, two heads, feed-forward width 32, sequence length 8, and batch size 2. Each feed-forward network expands 16 to 32, applies the selected activation, and contracts 32 to 16. A final LayerNorm and linear head produce logits.

Weights use seed 11 with standard deviation 0.02. Biases are zero and LayerNorm scales are one. Tokens use seed 22 and the Torch seed is 33. Dropout is zero. The worker uses deterministic algorithms, one Torch thread, and eval mode. It performs no training.

Shifted inputs and targets have shape `[2,7]`. Final hidden states have shape `[2,7,16]`. Logits have shape `[2,7,32]`. There are 14 next-token targets. Each preactivation uses FP32 round-to-even and int16 saturation at scale 1024. The model indexes the RTL table by `code+32768` and dequantizes by dividing by 1024. All other math remains FP32.

### Export and streaming evidence

The profile generates a temporary `track_d_activation_top` wrapper around `--top`. The C++ exporter reads the ordered RTL source and writes two fresh artifacts in its temporary build directory:

1. The accuracy table has exactly 131,072 ordered `mode<TAB>input<TAB>output` records. Mode 0 covers every signed code from -32768 through 32767, followed by the same ordered coverage for mode 1.
2. The JSON stream report has 131,072 interleaved records. Each record contains `[accept_cycle,mode,input,output_cycle,output]`. `input_valid_cycles` and `valid_cycles` are contiguous. The profile compares every stream output and the latency against the separate accuracy pass.

The report must prove `II=1`, no idle input cycles, no valid gaps, and a synchronous active-low reset that clears in-flight `valid_out`. The parser rejects missing, duplicate, reordered, out-of-range, misaligned, gapped, reset-incomplete, and mode-invalid evidence. Research tables that ignore mode fail.

### Metrics evidence contract

Accept only exit 0 with a newly written `metrics.json`. Verify:

- `profile_name=track_d_activation` and `oracle_sha256` equals the profile file's SHA-256.
- `exporter_sha256`, `model_config_sha256`, `source_sha256`, and both table hashes match the files used by the run.
- `input.total_vectors=131072`, `input.exhaustive_per_mode=true`, and 65,536 records per mode.
- `verification.accuracy_stream_equal=true`, `ii=1`, `back_to_back=true`, `idle_input_cycles=0`, `valid_gaps=0`, and `reset_clears_valid_out=true`.
- `tables.{gelu,silu}.artifact` names two little-endian signed int16 sidecars. Each has 65,536 values and uses index `code+32768`.
- `reference.kind=builtin_fp32_activation_reference` and `research_use=true` for research. Identity fixtures use `identity_q610_self_test` and `research_use=false`.
- `sensitivity.per_activation.{gelu,silu}` and `sensitivity.aggregate` report final-hidden cosine, reference and quantized perplexity, signed perplexity delta, top-1 agreement, activation MSE, and activation MaxAE.
- Activation MSE and MaxAE cover all 65,536 codes per mode. The metrics also retain active-range MSE, active MaxAE, and Gaussian-PDF-weighted active DWMSE with sigma 1.5.
- Final-hidden cosine flattens the `[2,7,16]` tensors. Perplexity is `exp(mean(next-token cross-entropy))` over all 14 targets. Top-1 agreement compares all 14 positions.
- The aggregate averages the per-activation values except activation MaxAE, which takes the maximum. Each activation keeps its own matching FP32 reference perplexity.
- `weights_sha256`, `tokens_sha256`, output hashes, one-thread evidence, deterministic algorithms, eval mode, and zero dropout bind the inference run.

The identity tables must both hash to `697df5e3231fd569f25e5826e4aab08fe4526bb6730a7489aabeb4708e6efe5d`. Identity hidden states and logits must be bitwise equal to their references and equal across modes. Cosine is 1, perplexity delta is 0, top-1 agreement is 1, and activation MSE and MaxAE are 0.

A passing identity fixture proves export, quantization, substitution, reset, streaming, and metric plumbing. It provides no research accuracy evidence. The suite also applies `clip(code+1024,-32768,32767)` to every identity code. That control must change downstream metrics, fail every zero threshold, and publish no metrics or sidecars.

Every Verilator, simulator, and Torch subprocess has a hard 60-second timeout and process-group cleanup. The profile removes stale metrics and sidecars before validation. It publishes table sidecars and then atomically publishes metrics only after all checks pass. Any failure removes the public artifacts.

Run the focused suite and registered identity proof:

```bash
source tools/env.sh
PYTHONDONTWRITEBYTECODE=1 .tools/track-d-venv/bin/python \
  -m unittest discover -s tests -p 'test_track_d_activation*.py' -v
PYTHONDONTWRITEBYTECODE=1 bash tests/fixtures/track_d_activation_identity/run.sh
```

A research-mode smoke test reads the real `exp_023` source and writes only temporary metrics. Do not treat that test or the identity fixture as an `exp_024` sensitivity result. Record a research claim only after `exp_024` publishes fresh metrics with predeclared limits.

## Streaming attention-row Softmax profile

Use `streaming_softmax` for signed Q8.8 logits and unsigned Q8.8 probability codes. Research runs use the built-in stable FP64 Softmax reference. The `--fixture-reference` override accepts only the SHA-256-bound uniform self-test and marks metrics with `research_use=false`.

```bash
source tools/env.sh
python tools/profiles/streaming_softmax.py EXPERIMENT \
  --top TOP \
  --package CABGA381 \
  --freq 100.0 \
  --seeds 1 \
  --max-kl-divergence LIMIT \
  --max-probability-error LIMIT \
  --max-probability-mse LIMIT
```

The profile drives six rows in this order: 64-element normal, near-zero, and outlier rows, then the same three 256-element rows. Seeds are `6401,6402,6403,25601,25602,25603`. Normal rows use seeded Gaussian logits. Near-zero rows include explicit `0,±1,±2` Q8.8 codes. Outlier rows include explicit `±8,±16,±4` logits and a `+32` logit. The profile writes the exact 960-logit vector file and passes `+vectors=PATH` to the testbench.

The DUT contract uses `clk`, active-low `rst_n`, `in_valid`, signed `logit[15:0]`, `row_len[8:0]`, `valid_out`, and unsigned `probability[15:0]`. `row_len` is 64 or 256. Probability code 256 represents 1.0. Accept one logit every cycle across row boundaries with no idle input cycles. Emit each row's probabilities in element order after that row completes. Outputs must be contiguous within a row. Clock gaps between row bursts are allowed and reported as output duty cycle.

### Testbench evidence contract

The C++ testbench receives `+vectors=PATH` and `+stream_report=PATH`. It writes two fresh artifacts:

1. Stdout contains exactly 960 TSV records: `row_index<TAB>element<TAB>logit<TAB>probability<TAB>latency`. The accuracy pass drains and checks each row independently.
2. The JSON stream report contains `schema_version=1`, `input_count`, contiguous `first_accept_cycle` through `last_accept_cycle`, `input_interval_cycles=1`, `input_valid_cycles`, `row_lengths`, per-row summaries, `valid_cycles`, `records`, `probe_end_cycle`, and `reset`.
   - Each record is `[accept_cycle,row_index,element,logit,output_cycle,probability]`.
   - Each row summary proves its length, regime, seed, accept range, output range, latency, and output interval.
   - Latency is `first_output_cycle-last_accept_cycle`. Zero is valid for a registered row output.
   - `valid_cycles` equals the records' output cycles exactly. Missing, duplicate, stale, or misaligned probabilities fail.
   - `reset` proves `active_low`, `synchronous`, `valid_out_low_after_assertion`, `valid_out_low_after_release`, `cleared_inflight_valid`, and `valid_before_assertion`. The clearing cycle is the cycle after reset assertion, and release follows the clearing cycle.

The profile rejects wrong row lengths, dropped or duplicate elements, idle inputs, premature outputs, output gaps within a row, overlapping row bursts, invalid probability codes, incomplete reset evidence, and any stream output or latency that differs from the accuracy trace. The accuracy pass may drain between rows. The II=1 pass must accept all 960 logits contiguously across row boundaries.

### Metrics evidence contract

Accept only exit 0 with a newly written `metrics.json`. Verify:

- `profile_name=streaming_softmax` and `oracle_sha256` equals the profile file's SHA-256.
- `input.row_lengths=[64,256]`, the six-row length and regime sequences, all six seeds, 960 logits, and `vectors_sha256`.
- `reference.kind=builtin_fp64_stable_softmax` for research. Fixture overrides use `explicit_fixture_override` with `research_use=false`.
- `accuracy.per_row`, `accuracy.per_length.{64,256}`, and `accuracy.aggregate` report natural-log KL-divergence, max probability error, and probability MSE. KL uses epsilon `1e-12`; aggregate KL sums row KL, and aggregate MSE weights by probability count.
- `verification.ii=1`, `back_to_back=true`, `idle_input_cycles=0`, `valid_gaps=0`, reset cycle evidence, and measured input/output throughput. `valid_gaps=0` means no missing expected probability, not no clock gap between row bursts. `verification.rows` binds each row's accept/output cycles and latency, and `throughput` reports elements per cycle, output duty cycle, and million elements per second at the achieved Fmax.
- `LUT=LUT4+TRELLIS_COMB`, FF, DSP, achieved Fmax, and row latency from the same run. Top-level latency is the maximum row latency.
- Tool versions, target settings, commands, source hashes, and `eda_timeout_seconds=60`.

Accuracy limits apply to the aggregate and each row length separately. The frequency constraint defaults to `--freq 100.0`; a sub-constraint route remains reportable unless `--min-fmax MHZ` is explicit. Every Verilator, simulation, Yosys, nextpnr, and tool-version call has a hard 60-second timeout. One simulation and one netlist are reused across the requested route seeds.

A failed run removes stale metrics and writes no replacement. A passing run removes `obj_dir`, VCDs, and Python caches before atomically writing metrics. Run the focused suite and registered uniform proof:

```bash
python -m unittest discover -s tests -p 'test_streaming_softmax*.py' -v
tests/fixtures/streaming_softmax_uniform/run.sh
```

The integration suite includes gapped, misaligned, dropped, duplicate, reset, and row-length negative controls. The uniform fixture's zero-error metrics prove scaling, row handling, reset, II=1 evidence, and EDA plumbing only. They do not prove Softmax accuracy.

## Streaming 64-element RMSNorm profile

Use `streaming_rmsnorm` for signed Q8.8 RMSNorm inputs and outputs on fixed 64-element vectors. Research runs use the built-in stable FP64 reference `x / sqrt(mean(x^2) + 1e-6)`. The `--fixture-reference` override accepts only the SHA-256-bound identity self-test and marks metrics with `research_use=false`.

```bash
source tools/env.sh
python tools/profiles/streaming_rmsnorm.py EXPERIMENT \
  --top TOP \
  --package CABGA381 \
  --freq 100.0 \
  --seeds 1 \
  --max-vector-mse LIMIT \
  --max-vector-max-abs-error LIMIT \
  --min-cosine-similarity LIMIT
```

The profile drives four vectors in this order: normal, 10x outlier, near-zero, and low-variance. Seeds are `6401,6402,6403,6404`. Each Gaussian regime uses its own recorded seed; outlier channels `0,7,15,23,31,39,47,55` are exactly 10x their seeded base values. Near-zero inputs use explicit `0,±1,±2` Q8.8 codes, and low-variance inputs use a small seeded perturbation around code `2` so epsilon materially affects the reference. The profile writes the exact 256-input vector file and passes `+vectors=PATH` to the testbench.

The DUT contract uses `clk`, active-low `rst_n`, `in_valid`, signed `x[15:0]`, `vector_len[8:0]`, `valid_out`, and signed `y[15:0]`. `vector_len` must be 64. Accept one element every cycle across vector boundaries with no idle input cycles. Emit each vector's 64 outputs in element order; outputs must be contiguous within a vector and may not precede the corresponding input acceptance. Clock gaps between vector output bursts are allowed and reduce measured output duty cycle. This permits both a registered passthrough fixture and a buffered research datapath.

### Testbench evidence contract

The C++ testbench receives `+vectors=PATH` and `+stream_report=PATH`. It writes two fresh artifacts:

1. Stdout contains exactly 256 TSV records: `vector_index<TAB>element<TAB>input<TAB>output<TAB>latency`. The accuracy pass checks each vector independently.
2. The JSON stream report contains `schema_version=1`, `input_count`, contiguous `first_accept_cycle` through `last_accept_cycle`, `input_interval_cycles=1`, `input_valid_cycles`, `vector_lengths`, per-vector summaries, `valid_cycles`, `records`, `probe_end_cycle`, and `reset`.
   - Each record is `[accept_cycle,vector_index,element,input,output_cycle,output]`.
   - Each vector summary proves its length, regime, seed, accept range, output range, per-element latency range, and output interval.
   - Element latency is `output_cycle-accept_cycle`; top-level latency is the maximum observed element latency.
   - `valid_cycles` equals the records' output cycles exactly. Missing, duplicate, stale, premature, or misaligned outputs fail.
   - `reset` proves `active_low`, `synchronous`, `valid_out_low_after_assertion`, `valid_out_low_after_release`, `cleared_inflight_valid`, and `valid_before_assertion`. The clearing cycle is the cycle after reset assertion, and release follows the clearing cycle.

The profile rejects wrong vector lengths, dropped or duplicate elements, idle inputs, output gaps within a vector, overlapping or out-of-order vector bursts, invalid int16 codes, incomplete reset evidence, and any stream output or latency that differs from the accuracy trace. The accuracy pass may drain between vectors. The II=1 pass must accept all 256 inputs contiguously across vector boundaries.

### Metrics evidence contract

Accept only exit 0 with a newly written `metrics.json`. Verify:

- `profile_name=streaming_rmsnorm`, `oracle_sha256`, `epsilon=1e-6`, and `reference.kind=builtin_fp64_stable_rmsnorm` for research. Fixture overrides use `explicit_fixture_override` with `research_use=false`.
- `input.vector_lengths=[64]`, four-vector length/regime sequences, all four seeds, 256 elements, `outlier_scale=10.0`, outlier channels, and `vectors_sha256`.
- `accuracy.per_vector` reports vector MSE, vector max absolute error, and cosine similarity. `accuracy.aggregate` reports pooled MSE/max absolute error, mean vector MSE, minimum cosine similarity, worst-vector values, and worst-vector indices.
- `verification.ii=1`, `back_to_back=true`, `idle_input_cycles=0`, `valid_gaps=0`, reset cycle evidence, and measured input/output throughput. `valid_gaps=0` means no missing expected output within a vector; gaps between vector output bursts remain visible in output duty cycle. Burst throughput includes pipeline fill/drain.
- `LUT=LUT4+TRELLIS_COMB`, FF, DSP, achieved Fmax, and maximum element latency from the same run. Top-level `Fmax` is the median across requested route seeds.
- Tool versions, target settings, commands, source hashes, vector/report/netlist hashes, and `eda_timeout_seconds=60`.

Accuracy limits apply to the aggregate and every vector independently. The frequency constraint defaults to `--freq 100.0`; a sub-constraint route remains reportable unless `--min-fmax MHZ` is explicit. Every Verilator, simulation, Yosys, nextpnr, and tool-version call has a hard 60-second timeout. One simulation and one netlist are reused across the requested route seeds.

A failed run removes stale metrics and writes no replacement. A passing run removes `obj_dir`, VCDs, and Python caches before atomically writing metrics. Run the focused suite and registered identity proof:

```bash
python -m unittest discover -s tests -p 'test_streaming_rmsnorm*.py' -v
tests/fixtures/streaming_rmsnorm_passthrough/run.sh
```

The integration suite includes gapped, misaligned, dropped, duplicate, reset, and vector-length negative controls. The identity fixture's zero-error metrics prove scaling, vector handling, reset, II=1 evidence, metrics, and EDA plumbing only. They do not prove RMSNorm accuracy.

## Implement the experiment

1. Use signed Q8.8 for 16-bit single-input operations. Follow the Q8.8 streaming contract for reset/II=1 and multi-seed audits, the Q6.10 contract for Q6.10, the matching multi-mode contract for unified GELU/SiLU, and the streaming Softmax row contract for attention rows. Keep `mode` live through every pipeline stage.
2. For single-input operations, drive all 65,536 input codes and assert the expected output in the testbench. For streaming Softmax, consume all six profile rows and drain every probability. For streaming RMSNorm, consume all four 64-element vectors, verify the independent accuracy pass, and capture the contiguous 256-input II=1 burst.
3. Emit one TSV record per accepted input or probability with its domain identity and observed latency.
4. Measure latency at the pipeline stage where the output first becomes valid. Do not add idle clock edges before sampling.
5. Keep the output live in the netlist. Check that simulation produces input-dependent results for research datapaths.

## Measure

1. Call the selected immutable profile through the experiment `run.sh`: `tools/measure_hw.py` for legacy Q8.8, `tools/profiles/q88_single_stream.py` for Q8.8 reset/II=1 and multi-seed audits, `tools/profiles/q610_single.py` for Q6.10, `tools/profiles/multi_mode_16b.py` for mode-selected Q8.8 GELU/SiLU, `tools/profiles/multi_mode_q610.py` for mode-selected Q6.10 GELU/SiLU, `tools/profiles/multi_mode_q610_stream.py` for Q6.10 multi-mode multi-seed timing audits, `tools/profiles/streaming_softmax.py` for 64-element and 256-element attention rows, or `tools/profiles/streaming_rmsnorm.py` for 64-element RMSNorm vectors.
2. Pass the top module and the profile's explicit accuracy limits. Declare Softmax KL, max probability error, and probability MSE limits or RMSNorm vector MSE, vector max absolute error, and minimum cosine similarity limits before implementation.
3. Let the oracle enforce the 60-second timeout for every EDA call.
4. Treat a nonzero exit as a failed run. Do not reuse an older `metrics.json`.
5. After exit 0, read the fresh `metrics.json` and verify source hashes, vector coverage, tool versions, target settings, and the profile's error metrics.
6. Confirm that `obj_dir` and VCD files are absent.

## Record evidence

1. Copy hardware and error values verbatim from the same fresh `metrics.json`. Set `profile_name` from its top-level field. Copy `active_MSE` and `full_MSE` from the top level for legacy, Q6.10, and Q8.8 streaming profiles, or from `accuracy.aggregate` for multi-mode. For Softmax, copy `KL_divergence`, `max_probability_error`, and `probability_MSE` from `accuracy.aggregate`, and retain the per-length results. For RMSNorm, copy `MSE`, `max_abs_error`, and `minimum_cosine_similarity` from `accuracy.aggregate`, retain every `accuracy.per_vector` result, and record the worst-vector values and indices.
2. Copy `active_max_abs_error` and `active_DWMSE` from the top level for Q6.10 and Q8.8 streaming or from `accuracy.aggregate` for multi-mode. Existing legacy rows use `profile_name=legacy_measure_hw` and blank values for both fields because their evidence did not record them.
3. Report active and full MSE together for activation profiles. Report KL, max probability error, and probability MSE together for Softmax. Report aggregate and per-vector MSE, max absolute error, and cosine similarity together for RMSNorm. State the unit for latency and Fmax.
4. Treat Fmax as a single routed result unless repeated runs support a spread. For `q88_single_stream`, `multi_mode_q610_stream`, `streaming_softmax`, and `streaming_rmsnorm`, record the per-seed `timing.results` and median/min/max/spread; use the median as top-level `Fmax`.
5. Explain unexpected resource counts with simulation coverage and netlist evidence. Rule out removed logic and constant folding.
6. Append the result to `LEDGER.csv` and `decisions.tsv`. Add durable findings to `INSIGHTS.md` and rejected approaches to `DEAD_ENDS.md`.
7. Use `commit=none` only as a provisional ledger value, then commit the passing experiment with fresh metrics and verified cleanup.

## Stamp and commit evidence

A commit cannot contain its own hash. `tools/stamp_ledger.py` therefore edits the ledger only; the caller must create the focused follow-up ledger commit. Never amend the experiment commit to insert its own SHA.

1. After the experiment commit succeeds, run `python tools/stamp_ledger.py <exp_id>` from the repository root. For multiple or historical rows, run `python tools/stamp_ledger.py --backfill`.
2. Let the helper resolve the short SHA from committed Git history. It rejects a missing experiment, missing or uncommitted metrics, and preserves CSV column order plus every measured value.
3. Review `git diff -- LEDGER.csv`. Only the intended `commit` cells may differ. Repeat the same explicit command to confirm an already-stamped row is unchanged.
4. Stage and commit the ledger edit separately, for example `git add -- LEDGER.csv` followed by `git commit -m "ledger: stamp <exp_id> experiment commit"`. Use one focused backfill commit when stamping historical rows together.
5. Confirm every passing row has a real SHA before reporting completion:

```bash
python - <<'PY'
import csv

with open("LEDGER.csv", encoding="utf-8", newline="") as stream:
    missing = [
        row["exp_id"]
        for row in csv.DictReader(stream)
        if row["status"] == "pass" and row["commit"].strip().lower() in {"", "none"}
    ]
assert not missing, missing
PY
```

## Protect the oracle

`tools/measure_hw.py` is frozen after the baseline. Change experiment code, references, thresholds, and testbenches instead. A proven oracle bug needs a dedicated `tools:` commit followed by a baseline rerun. Never weaken a test, reduce vector coverage, or alter parsing to force a pass.

Each `tools/profiles/<name>.py` contract is independently immutable. Add a new versioned profile for a new format or streaming contract; changes to an existing profile require a dedicated `tools:` commit, focused regression tests, and a rerun of its verified baseline. Record `profile_name` and `oracle_sha256` from the fresh metrics in `LEDGER.csv`. Keep plumbing-reference overrides explicit and out of research runs.
