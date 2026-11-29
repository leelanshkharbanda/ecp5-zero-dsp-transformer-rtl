---
name: hw-eval
description: Run or review ECP5 25k hardware experiments with immutable measurement profiles. Use for Q8.8 or Q6.10 activations, mode-selected GELU/SiLU, streaming attention-row Softmax, 64-element RMSNorm vectors, II=1 and reset audits, multi-seed Fmax, DP16KD evidence, pre-RTL integer model gates, trained or pretrained Track D sensitivity, ledger evidence, or commit-SHA stamping.
---

# Evaluate hardware experiments

## Before the run

1. Read `AGENTS.md`, `AGENDA.md`, `RESEARCH_BRIEF.md`, and the latest handoff.
2. Source `tools/env.sh`. Use the local CAD suite and Python environment.
3. Choose a fresh experiment directory with separate `rtl/`, `tb/`, `reference.py`, and `run.sh`.
4. Declare falsifiable accuracy, resource, latency, and timing predicates before RTL.
5. Prove every accuracy predicate against exact FP64 ground truth rounded to the target output format under Rule A.
6. Add the independent reference and testbench checks first.
7. Select an immutable profile by contract. Existing profiles remain frozen.

## Anti-trap gate discipline

- **Rule A, Quantization-Floor Feasibility Check:** Before declaring any accuracy threshold for a quantized output format, run exact FP64 ground truth rounded to the target output format through the oracle and verify it passes every gate with comfortable headroom. A gate that rejects exact FP64 rounded to the declared output format is a proven oracle math bug, not a candidate rejection.
- **Rule B, Separate Hard Safety Gates from Stretch Targets:** Bit-exactness/accuracy, `rst_n`, II=1, 0 DSPs, and resource ceilings are hard gates. Never use an arbitrary ungrounded stretch target such as >=95 MHz as a hard deletion cliff when a candidate passes every hard gate and strictly dominates the committed finalist on area and/or speed. Preserve and commit such Pareto winners with the stretch target reported as unmet.

Record hard-gate results separately from stretch-target results. A missed stretch target alone must not delete a Pareto winner or suppress its fresh metrics and diagnostics.

| Contract | Profile |
| --- | --- |
| Legacy signed Q8.8 single input | `tools/measure_hw.py` |
| Q8.8 reset, II=1, multi-seed timing | `tools/profiles/q88_single_stream.py` |
| Signed Q6.10 single input | `tools/profiles/q610_single.py` |
| Mode-selected Q8.8 GELU/SiLU | `tools/profiles/multi_mode_16b.py` |
| Mode-selected Q6.10 GELU/SiLU | `tools/profiles/multi_mode_q610.py` |
| Q6.10 multi-mode multi-seed timing | `tools/profiles/multi_mode_q610_stream.py` |
| Softmax rows with EBR, diagnostics, model gate | `tools/profiles/streaming_softmax_v2.py` |
| RMSNorm vectors with EBR, diagnostics, model gate | `tools/profiles/streaming_rmsnorm_v2.py` |
| Trained or pretrained activation sensitivity | `tools/profiles/track_d_activation_v2.py` |
| Frozen v1 Softmax, RMSNorm, Track D contracts | `streaming_softmax.py`, `streaming_rmsnorm.py`, `track_d_activation.py` |

## Suite budget

LUT means `LUT4 + TRELLIS_COMB`. EBR means the final Yosys `DP16KD` cell count.

| Track | LUT allocation | DSP allocation | EBR allocation | Throughput |
| --- | ---: | ---: | ---: | --- |
| A, unified Q6.10 | <=245 | 0 | 0 | II=1 |
| B, E2Softmax | <=320 | 0 | <=1 | II=1 |
| C, RMSNorm | <=340 | 0 | <=1 | II=1 |
| Integrated A+B+C | <900 | 0 | <=2 | II=1 |

The measured Track A finalist is 231 LUTs. Thus `231 + 320 + 340 = 891`, leaving 8 LUTs under `<900`. If Track A regrows to 245, shared control must remove at least 6 LUTs from the nominal 905-LUT sum. These are allocations, not measured integrated totals. The historical 502-LUT dual-unit Softmax shape is rejected by the 320-LUT Track B allocation, not by the retired total cap.

## Common v2 evidence contract

Every pipelined RTL module has synchronous active-low `rst_n` clearing `valid_out`. Every testbench runs accuracy verification and a back-to-back II=1 pass with no idle input cycles.

Every EDA, simulation, model-worker, and Torch subprocess has a hard 60-second timeout and process-group cleanup. The default nextpnr constraint is `--freq 100.0` with `--timing-allow-fail`. Lower achieved Fmax remains reportable unless `--min-fmax` is explicitly predeclared. Finalist speed claims require seeds 1, 2, and 3 with median and spread.

The B/C v2 profiles preserve their v1 vectors and accuracy metrics. They defer accuracy predicates until after measurement and record `LUT`, `FF`, `DSP`, `EBR`, `Fmax`, and latency from the same run. `EBR` is exactly `cell_counts["DP16KD"]`; zero means no final DP16KD cell, not missing evidence.

A clean run with failed accuracy, resource, latency, or explicitly declared timing gates writes `diagnostics.json` with `status="fail"`, exact measured values, and `failed_gates`. It publishes no `metrics.json` and no ledger row. A passing run atomically publishes fresh `metrics.json` with EBR and may also publish passing diagnostics. Stale metrics and diagnostics are removed before validation. An ungrounded stretch target is reported separately and is not a hard deletion gate under Rule B.

### diagnostics.json schema

All fields below are required for measured B/C runs and Track D research runs. Execution failures retain the same envelope with `failed_gates=["execution"]` and an error string.

```json
{
  "schema_version": 2,
  "profile_name": "PROFILE_NAME",
  "oracle_sha256": "PROFILE_SHA256",
  "status": "pass|fail",
  "stage": "model|rtl",
  "failed_gates": ["accuracy.aggregate.metric", "resources.EBR"],
  "metrics_published": false,
  "accuracy": {},
  "LUT": 0,
  "FF": 0,
  "DSP": 0,
  "EBR": 0,
  "Fmax": 0.0,
  "latency": 0,
  "tables": {},
  "checkpoint": {},
  "model_config": {},
  "model_config_sha256": "CONFIG_SHA256",
  "seeds": {},
  "evidence": {}
}
```

B/C `gate_results` records each gate name, measured value, comparison, limit, and pass boolean. Track D evidence binds checkpoint, table, config, seed, exporter, output, and repeated-inference hashes. Copy measured values verbatim from the fresh artifact.

## Mandatory pre-RTL B/C model gate

Track B and C subagents must run the model gate before writing SystemVerilog. The model script defines `softmax_row(logits, row_len)` or `rmsnorm_vector(x)` and returns deterministic integer Q8.8 codes. The profile generates the exact v2 vectors, invokes the script in a timed subprocess, evaluates the same independent FP64 accuracy metrics and predeclared limits, writes exact per-row or per-vector inputs and outputs to `model_check.json`, and exits before any RTL build. A perturbed model must fail the intended gate. `--top` and `--rtl` are optional in model-only mode.

### Track B model-only invocation

```bash
source tools/env.sh
PYTHONDONTWRITEBYTECODE=1 python3 tools/profiles/streaming_softmax_v2.py \
  experiments/exp_NNN_softmax \
  --model-check path/to/softmax_model.py \
  --model-output experiments/exp_NNN_softmax/model_check.json \
  --max-js-divergence 0.08 \
  --max-probability-error 0.05 \
  --max-probability-mse 5e-5
```

The standard Track B rescue gates are JSD <= 0.08, MaxProbErr <= 0.05, and probability MSE <= 5e-5 on aggregate and each length. Add `--max-tv-distance LIMIT` only for an optional, predeclared TV gate with its own Rule A floor proof. The removed `--max-kl-divergence` flag must not be used.

The contract remains six rows ordered as 64-element normal, near-zero, and outlier, then the same three 256-element regimes. Seeds are `6401,6402,6403,25601,25602,25603`. Input is signed Q8.8. Probability code 256 represents 1.0 at the DUT boundary. Accuracy metrics treat each row as a distribution and divide its codes by the integer row code sum. The reference remains the stable FP64 Softmax distribution. JSD uses natural logs with `m=(p+q)/2` and zero-safe terms `0.5*p*ln(p/m)` and `0.5*q*ln(q/m)`, omitting a term when its probability is zero. TV is `0.5*sum(abs(p-q))`. MaxProbErr and probability MSE compare the reference against normalized probabilities. KL uses natural logs and epsilon `1e-12` only as a diagnostic. Aggregate and per-length JSD, TV, and KL sum row values, probability MSE is weighted by element count, and maximum errors stay row maxima.

Every row metric records `JSD`, `TV_distance`, `KL_divergence`, `kl_role="diagnostic_only"`, `raw_code_sum`, `raw_probability_mass=raw_code_sum/256`, `max_abs_raw_probability_mass_error`, `normalization_factor=1/raw_probability_mass`, `normalized=true`, and the normalized `probability_sum`. Per-length and aggregate metrics retain the same distribution diagnostics plus raw mass, maximum raw mass error, normalized probability sums, and zero counts. Zero total code mass is an execution error. Negative or out-of-range codes still fail validation before normalization. Normalized JSD and TV must be finite and nonnegative, and diagnostic KL must be finite and nonnegative within `1e-12` floating tolerance.

### Track B RTL invocation

```bash
source tools/env.sh
PYTHONDONTWRITEBYTECODE=1 python3 tools/profiles/streaming_softmax_v2.py \
  experiments/exp_NNN_softmax \
  --top TOP \
  --package CABGA381 --freq 100.0 --seeds 1,2,3 \
  --max-js-divergence 0.08 \
  --max-probability-error 0.05 \
  --max-probability-mse 5e-5 \
  --max-lut 320 --max-ff LIMIT_OR_OMIT \
  --max-ebr 1 --max-dsp 0 --max-latency LIMIT_OR_OMIT
```

Omit optional FF and latency flags when no predicate was declared. Add `--min-fmax MHZ` only for an explicit speed predicate. The DUT accepts one logit every cycle across row boundaries, then emits each row contiguously in element order. The stream report must prove input II=1, per-row output II=1, reset clearing, and accuracy/stream equality.

### Quantization-floor commands

Run both floor proofs before declaring Track B or C accuracy limits. The Softmax test generates the exact six FP64 rows, applies round-to-nearest-even with saturation to unsigned Q8.8, and exercises the production metric and gate functions. The RMSNorm test does the same for the exact four FP64 vectors and signed Q8.8.

```bash
source tools/env.sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest \
  tests.test_streaming_softmax_v2.QuantizationFloorTests -v
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest \
  tests.test_streaming_rmsnorm_v2.QuantizationFloorTests -v
```

The exact Softmax floor has per-length JSD `0.006578232203149939` and `0.046205679082065014`, normal-row zero counts 15 and 157, and diagnostic KL `0.32232039274535385` and `2.342214845989374`. Aggregate JSD is `0.05278391128521495`, MaxProbErr is `0.007964806111684333`, probability MSE is `5.67517180578096e-07`, and TV is `0.16520695736612256`. Rescue headroom is `0.02721608871478505`, `0.04203519388831567`, and `4.9432482819421905e-05`. The legacy KL <= 0.05 gate rejects this exact floor and is therefore impossible. The perturbed-distribution and zero-mass controls must fail.

The exact RMSNorm floor has aggregate MSE `8.810841547207584e-07`, MaxAE `0.00191900458906491`, and minimum cosine `0.9999993502724691`. It passes the declared vector gates MSE <= 0.02, MaxAE <= 0.1, and cosine >= 0.99 with worst-case headroom `0.01999870017719961`, `0.09808099541093509`, and `0.0099993502724691`. Signed RMSNorm outputs are not probability distributions, so JSD and TV are not meaningful and are not invented. Rule A uses the profile's actual vector MSE, MaxAE, and cosine gates.

### Track C model-only invocation

```bash
source tools/env.sh
PYTHONDONTWRITEBYTECODE=1 python3 tools/profiles/streaming_rmsnorm_v2.py \
  experiments/exp_NNN_rmsnorm \
  --model-check path/to/rmsnorm_model.py \
  --model-output experiments/exp_NNN_rmsnorm/model_check.json \
  --max-vector-mse 0.02 \
  --max-vector-max-abs-error 0.1 \
  --min-cosine-similarity 0.99
```

The contract remains four 64-element vectors ordered normal, 10x outlier, near-zero, and low-variance. Seeds are `6401,6402,6403,6404`. Outlier channels are `0,7,15,23,31,39,47,55`. Input and output are signed Q8.8. Reference epsilon is `1e-6`. Gates apply to aggregate and every vector independently.

### Track C RTL invocation

```bash
source tools/env.sh
PYTHONDONTWRITEBYTECODE=1 python3 tools/profiles/streaming_rmsnorm_v2.py \
  experiments/exp_NNN_rmsnorm \
  --top TOP \
  --package CABGA381 --freq 100.0 --seeds 1,2,3 \
  --max-vector-mse 0.02 \
  --max-vector-max-abs-error 0.1 \
  --min-cosine-similarity 0.99 \
  --max-lut 340 --max-ff LIMIT_OR_OMIT \
  --max-ebr 1 --max-dsp 0 --max-latency LIMIT_OR_OMIT
```

The DUT accepts one element every cycle across vector boundaries and emits 64 contiguous outputs per vector. Outputs may not precede their inputs. Clock gaps between vector bursts are allowed and remain visible in output duty cycle.

## Track D v2 trained or pretrained contract

Use `track_d_activation_v2` for exhaustive signed Q6.10 GELU/SiLU table export and deterministic CPU sensitivity. It preserves 65,536 ordered codes per mode, a separate 131,072-record interleaved II=1 pass, synchronous reset evidence, and exact table substitution.

Research runs remove the untrained random-weight premise. Without `--checkpoint`, the profile trains a deterministic compact Transformer for 400 Adam steps by default on a fixed seeded synthetic next-token task. Research training must be 300 to 500 steps. Dropout is zero. The worker uses eval mode, deterministic algorithms, one CPU thread, and no retraining during quantized evaluation. It repeats quantized inference and requires bitwise-identical hidden states and logits.

`--checkpoint PATH` accepts an already-local Torch state dict compatible with the declared compact config, a `track_d_activation_v2` serialized checkpoint, or a local HuggingFace GPT-2 directory when the local Transformers runtime is available. Checkpoint runs require `--training-steps 0`. All loading uses `local_files_only=True` or local Torch files. The profile downloads and installs nothing.

### Fixed research gates

| Gate | Limit | Scope |
| --- | ---: | --- |
| `abs(perplexity_delta)` | <=0.15 | aggregate, GELU, SiLU |
| `top1_agreement` | >=0.98 | aggregate, GELU, SiLU |
| `final_hidden_state_cosine_similarity` | >=0.995 | aggregate, GELU, SiLU |

Activation MSE and MaxAE over all 65,536 codes per mode, active-range MSE/MaxAE, and Gaussian-PDF-weighted active DWMSE with sigma 1.5 are diagnostics. The CLI exposes no weaker research thresholds.

### Trained research invocation

```bash
source tools/env.sh
PYTHONDONTWRITEBYTECODE=1 .tools/track-d-venv/bin/python \
  tools/profiles/track_d_activation_v2.py \
  --rtl experiments/FINALIST/rtl/TOP.sv --top TOP \
  --output-metrics experiments/exp_NNN_track_d/metrics.json \
  --model-config '{"vocab_size":32,"d_model":16,"n_layers":2,"n_heads":2,"d_ff":32,"seq_len":8,"batch_size":2}' \
  --seeds 11,22,33 --training-steps 400
```

### Offline pretrained invocation

```bash
source tools/env.sh
PYTHONDONTWRITEBYTECODE=1 .tools/track-d-venv/bin/python \
  tools/profiles/track_d_activation_v2.py \
  --rtl experiments/FINALIST/rtl/TOP.sv --top TOP \
  --output-metrics experiments/exp_NNN_track_d/metrics.json \
  --checkpoint /absolute/local/checkpoint.pt \
  --training-steps 0 --seeds 11,22,33
```

Use a local GPT-2 directory as `--checkpoint` when available. The default compact config is ignored for that backend and the recorded GPT-2-derived config is authoritative.

Every run writes `diagnostics.json`. A passing run publishes `metrics.json`, two little-endian int16 table sidecars, and `metrics.checkpoint.pt`. A measured failure keeps diagnostics and the checkpoint, removes metrics and table sidecars, and creates no failed RTL or ledger row. Artifacts bind `checkpoint_sha256`, both table hashes, source and exporter hashes, config hash, seeds, training evidence, output hashes, and repeated-inference evidence.

### Identity plumbing control

```bash
source tools/env.sh
PYTHONDONTWRITEBYTECODE=1 .tools/track-d-venv/bin/python \
  tools/profiles/track_d_activation_v2.py \
  --rtl tests/fixtures/track_d_activation_identity/rtl/track_d_identity_q610.sv \
  --top track_d_identity_q610 \
  --output-metrics /tmp/track_d_v2_identity/metrics.json \
  --identity-self-test --test-only --training-steps 0
```

Identity tables must hash to `697df5e3231fd569f25e5826e4aab08fe4526bb6730a7489aabeb4708e6efe5d`. Identity metrics require bitwise equality, zero activation error, zero perplexity delta, cosine 1, and top-1 agreement 1. The registered perturbation control must fail every identity gate without publishing metrics or sidecars. Identity and tiny-training artifacts are `research_use=false` and cannot support research claims.

## Legacy profile invocation patterns

Legacy and v1 profiles retain their original CLIs. Pass every predeclared accuracy limit explicitly.

```bash
source tools/env.sh
python3 tools/profiles/q610_single.py EXPERIMENT --top TOP \
  --package CABGA381 --freq 100.0 --seed 1 \
  --max-active-mse LIMIT --max-full-mse LIMIT \
  --max-active-max-abs-error LIMIT

python3 tools/profiles/multi_mode_q610.py EXPERIMENT --top TOP \
  --package CABGA381 --freq 100.0 --seed 1 \
  --max-active-mse LIMIT --max-full-mse LIMIT \
  --max-active-max-abs-error LIMIT

python3 tools/profiles/multi_mode_q610_stream.py EXPERIMENT --top TOP \
  --package CABGA381 --freq 100.0 --seeds 1,2,3 \
  --max-active-mse LIMIT --max-full-mse LIMIT \
  --max-active-max-abs-error LIMIT
```

Q6.10 scale is 1024.0. Q8.8 scale is 256.0. Single-input research runs cover all 65,536 signed codes. Multi-mode research runs cover all codes independently per mode plus an alternating-mode II=1 burst. Active ranges are inclusive `[-8,+8]`. Active DWMSE uses normalized Gaussian input-PDF weights with sigma 1.5.

The v1 Softmax and RMSNorm fixture overrides are SHA-256-bound and marked `research_use=false`. They prove scaling, row/vector handling, reset, II=1, timing, and publication plumbing only.

## Verify the harness

```bash
source tools/env.sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -p 'test_streaming_softmax_v2*.py' -v
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -p 'test_streaming_rmsnorm_v2*.py' -v
PYTHONDONTWRITEBYTECODE=1 .tools/track-d-venv/bin/python -m unittest discover -s tests -p 'test_track_d_activation_v2*.py' -v
```

The default `.tools/venv` may not expose Torch to existing Track D tests. If the full command reports `ModuleNotFoundError: torch`, use the installed local runtime without downloading packages:

```bash
source tools/env.sh
export PYTHONPATH="/opt/homebrew/lib/python3.14/site-packages:$PWD/.tools/track-d-venv/lib/python3.14/site-packages"
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v
```

Run registered baseline and negative-control fixtures. Confirm fresh metrics, source/profile hashes, exact vector coverage, tool versions, target settings, reset and II=1 evidence, no `obj_dir`, no VCD, and no Python cache. A nonzero exit is a failed run. Never reuse stale metrics.

## Record and commit evidence

1. Copy hardware and error values verbatim from the same fresh `metrics.json`.
2. Record profile name, oracle SHA-256, EBR, timing, accuracy, vector/table coverage, and all failed gates from diagnostics.
3. Append only passing research rows to `LEDGER.csv` and `decisions.tsv`. Keep fixture-only results out of research claims.
4. Commit the passing experiment with fresh metrics and verified cleanup. Never commit failed RTL or failed metrics.
5. Run `python3 tools/stamp_ledger.py <exp_id>`. Review `git diff -- LEDGER.csv` and commit only the intended SHA cells. Never amend an experiment commit to insert its own hash.

## Protect the oracle

`tools/measure_hw.py` and every existing profile are frozen. Add a new versioned profile for a new contract. A proven oracle change needs a dedicated `tools:` commit, focused regressions, negative controls, and a baseline rerun. Never reduce vector coverage, alter parsing, or weaken thresholds to force a pass.
