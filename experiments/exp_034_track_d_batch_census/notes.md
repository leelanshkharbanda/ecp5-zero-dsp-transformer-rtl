# exp_034 no-stop Track D batch census

## Question and evidence boundary

Measure token seeds 83 and 109 on the fixed `exp_030` RTL and `exp_031` checkpoint. Run both batches exactly once even if batch 83 fails a sensitivity gate. This census replaces the `exp_033` stop rule for these two unmeasured batches. It does not rerun batch 47 or change any earlier experiment.

The branch is `research` at HEAD `645e4b3f61150874c65ac04d7e115b4d480b081d`. The profile, checkpoint, RTL, model config, gates, and seeds are frozen. No network access or retraining is allowed.

This is two token batches from one checkpoint on one compact synthetic next-token task. Each scope scores 14 target tokens. Batch 47 remains prior failure context from `exp_033`. The three batches are not independent training runs and do not measure production-model robustness.

No pass summary, ledger row, failed RTL, or production claim may be produced. A measured sensitivity failure preserves its diagnostics and output checkpoint and does not stop the second command.

## Fixed inputs

| Artifact | Path | SHA-256 |
| --- | --- | --- |
| Track D v2 profile | `tools/profiles/track_d_activation_v2.py` | `861c9180f33ae86c9e2ff124729e0cb37062b4360be4c39b3b9f06d6f6edfd2c` |
| Fixed source checkpoint | `experiments/exp_031_track_d_unified_q610_trained/metrics.checkpoint.pt` | `b940489c8c85cea3c5d7fb07520d4b5186a4c53e0396573d79e2d1bc121481c0` |
| Track A RTL | `experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv` | `2f6831c903f3e9de9a9a0e617b3787cccf5ab44693a06d237153baa17af227f7` |
| GELU table | `experiments/exp_031_track_d_unified_q610_trained/metrics.gelu.i2` | `335520fda2ab2e1ef36ee42e19cb119d91a17e846fdd7b52a01fb1697bc66b18` |
| SiLU table | `experiments/exp_031_track_d_unified_q610_trained/metrics.silu.i2` | `2307235e87d12b0bf291299273ba1f8eb344e36374799dfefbac098b660e98ab` |

The normalized model config has vocab size 32, model width 16, two layers, two heads, feed-forward width 32, sequence length 8, and batch size 2. Dropout is 0.0 and initialization standard deviation is 0.02. Its canonical SHA-256 is `db8b313d862c54ac40a4d5ba1b37cf244b5549c7c1e70921d07ec70f5e08d857`.

Seed order is weights, tokens, Torch. Weights seed 11 and Torch seed 33 stay fixed. Token seed 83 runs before token seed 109. Every command uses `--training-steps 0`.

## Predeclared hard evidence gates

Each batch must retain fresh diagnostics and an output checkpoint. The audit must prove all of the following.

- The profile, behavioral contract, exporter, checkpoint, RTL, config, and table hashes match the fixed inputs.
- The output checkpoint has the current seeds, zero optimizer steps, and tensors identical to the source checkpoint.
- The exporter records exactly 65,536 codes per mode and 131,072 interleaved back-to-back II=1 records.
- The stream has zero idle input cycles, zero valid gaps, and latency 2.
- All six synchronous active-low reset checks pass.
- Both table hashes match `exp_030` and `exp_031` exactly.
- Repeated quantized inference produces identical hidden states and logits.
- The profile uses the CPU, deterministic algorithms, one Torch thread, eval mode, and no network.

An execution failure before complete diagnostics is blocked evidence. The runner still attempts the second command. The audit must not invent missing sensitivity values.

## Fixed sensitivity gates

Each gate applies independently to aggregate, GELU, and SiLU in each batch.

| Gate | Limit |
| --- | ---: |
| `abs(perplexity_delta)` | <= 0.15 |
| `top1_agreement` | >= 0.98 |
| `final_hidden_state_cosine_similarity` | >= 0.995 |

The audit records every failed gate and every measured sensitivity value. Sensitivity failure changes the batch verdict but not the census completion predicate. No robustness pass exists unless all nine gates pass in all three batches, including the preserved batch-47 failure.

## Fixed commands

Run each command once in this order from the repository root. Do not stop after a nonzero sensitivity exit. Do not retry either command.

```bash
source tools/env.sh && PYTHONDONTWRITEBYTECODE=1 .tools/track-d-venv/bin/python tools/profiles/track_d_activation_v2.py --rtl experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv --top unified_gelu_silu_q610 --output-metrics experiments/exp_034_track_d_batch_census/batch_83/metrics.json --checkpoint experiments/exp_031_track_d_unified_q610_trained/metrics.checkpoint.pt --model-config '{"vocab_size":32,"d_model":16,"n_layers":2,"n_heads":2,"d_ff":32,"seq_len":8,"batch_size":2}' --seeds 11,83,33 --training-steps 0
source tools/env.sh && PYTHONDONTWRITEBYTECODE=1 .tools/track-d-venv/bin/python tools/profiles/track_d_activation_v2.py --rtl experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv --top unified_gelu_silu_q610 --output-metrics experiments/exp_034_track_d_batch_census/batch_109/metrics.json --checkpoint experiments/exp_031_track_d_unified_q610_trained/metrics.checkpoint.pt --model-config '{"vocab_size":32,"d_model":16,"n_layers":2,"n_heads":2,"d_ff":32,"seq_len":8,"batch_size":2}' --seeds 11,109,33 --training-steps 0
```

## Verification plan

Build the Lever makes `run.sh` and `audit.py` the rerunnable evidence path. `run.sh` freezes source hashes, refuses stale artifacts, records one attempt and one exit status per command, preserves both raw logs, and invokes the audit only after both commands finish.

Prove It Works requires the audit to read the real diagnostics, checkpoints, metrics when published, logs, tables, and source files. It also checks the frozen v1 hashes, all 19 ledger rows, unchanged `DEAD_ENDS.md`, protected experiment paths, and cleanup.

Sequence Work into Verifiable Units keeps preflight, both fixed commands, the audit, documentation, and the commit in that order. The audit runs after both batches so a sensitivity failure cannot become a stop condition.

`audit.py` writes `audit.json` and `census.json`. The census contains measured values, exact failed gates, worst per-mode values, and batch-47 context. It does not write `summary.json`, a pass summary, or a ledger row.

## Measured result

Both fixed commands ran once. Batch 83 finished at `2026-11-29T19:39:06Z` and batch 109 at `2026-11-29T19:39:12Z`. Each exited 1. The independent audit passed with `census_complete=true` and two verified batches.

| Batch | Scope | Perplexity delta | Top-1 agreement | Final hidden cosine |
| --- | --- | ---: | ---: | ---: |
| 83 | Aggregate | 3.9746761932809704 | 1.0 | 0.9999665915966034 |
| 83 | GELU | 2.3421877249847967 | 1.0 | 0.9999836683273315 |
| 83 | SiLU | 5.607164661577144 | 1.0 | 0.9999495148658752 |
| 109 | Aggregate | -10.735566770344121 | 1.0 | 0.9999667108058929 |
| 109 | GELU | 0.40143758180511213 | 1.0 | 0.9999794363975525 |
| 109 | SiLU | -21.872571122493355 | 1.0 | 0.9999539852142334 |

Each batch failed exactly `aggregate.perplexity_delta`, `gelu.perplexity_delta`, and `silu.perplexity_delta`. All top-1 and cosine gates passed in both batches. Neither batch published `metrics.json` or table sidecars.

Across batches 83 and 109, worst GELU absolute perplexity delta is `2.3421877249847967` on batch 83. Worst GELU top-1 agreement is `1.0`. Worst GELU cosine is `0.9999794363975525` on batch 109. Worst SiLU absolute perplexity delta is `21.872571122493355` on batch 109. Worst SiLU top-1 agreement is `1.0`. Worst SiLU cosine is `0.9999495148658752` on batch 83.

Batch 47 remains prior `exp_033` failure context with five failed gates. Across batches 47, 83, and 109, 11 of 27 fixed sensitivity gates fail. All nine perplexity gates fail, two top-1 gates fail, and all nine cosine gates pass. No three-batch robustness pass exists.

Both exporters verified 65,536 records per mode and 131,072 interleaved II=1 records with zero idle input cycles, zero valid gaps, latency 2, and all six synchronous reset checks. Table hashes match `exp_030` and `exp_031`. Repeated quantized inference is bitwise identical within each batch. Each output checkpoint has 29 tensors identical to the source and zero optimizer steps.

Batch 83 diagnostics SHA-256 is `dbdf47e325b1e69fda3d7c9e66ac2cf9f14e6f4d783e029dce7912a592faa27f`. Its output checkpoint SHA-256 is `c705047f2117f67497d75d0794642f0ab364484f9895971bc9233f3361e30f78`. Batch 109 diagnostics SHA-256 is `073d60ece0a77dc956f88a6caa67b73814a35880ca2b3d098f21276a11dc302b`. Its output checkpoint SHA-256 is `7e5af7dd1ef7fb2d272cf3977e03cf5051db58fe0426c97c4ce1955deb6af0e1`.

## Explain the Number

The only varied input is the token seed. The checkpoint, weights seed, Torch seed, RTL, tables, config, and gates stay fixed. A failure shows that this checkpoint and these exact tables miss a fixed gate on that token batch. It does not isolate a causal activation mode, estimate initialization variance, or establish production behavior.

Reference perplexity is `1401.6521691487046` on batch 83 and `6279.901914507013` on batch 109. Batch 47 reference perplexity is `1082.7172157683`, while the original `exp_031` batch is `1.0071659550768004`. The token seed changes the full sequence and its difficulty. The absolute deltas are not normalized estimates of production robustness.

The next resume point is the fresh synthesizer review of the committed `exp_032` full-logit resource miss. Track B and Track C remain unresolved.
