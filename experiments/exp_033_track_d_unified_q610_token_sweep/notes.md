# exp_033 fixed-checkpoint Track D token-batch robustness

## Question and evidence boundary

Measure whether the committed `exp_030` unified Q6.10 GELU/SiLU tables preserve the fixed Track D v2 sensitivity gates across three token batches from the single trained `exp_031` checkpoint. The branch is `research` at HEAD `c58818331ecfdcfd523c7f9f0a611a3b696390cf`. No RTL, table, profile, checkpoint, gate, config, or seed may change after this declaration.

This is three token batches from one checkpoint on one compact synthetic next-token task. It is not three independent training runs. The fixed weights seed and Torch seed do not vary. Only the token seed varies. Each scope scores 14 target tokens. The sweep does not measure initialization variance, dataset variance, production-model accuracy, or production-model zero-retraining viability.

The source checkpoint was trained for exactly 400 Adam steps in `exp_031`. Every `exp_033` command uses `--training-steps 0`. Fresh output checkpoints record that source and the current token batch. They are provenance artifacts, not newly trained checkpoints.

## Fixed inputs

| Artifact | Path | SHA-256 |
| --- | --- | --- |
| Track D v2 profile | `tools/profiles/track_d_activation_v2.py` | `861c9180f33ae86c9e2ff124729e0cb37062b4360be4c39b3b9f06d6f6edfd2c` |
| Fixed source checkpoint | `experiments/exp_031_track_d_unified_q610_trained/metrics.checkpoint.pt` | `b940489c8c85cea3c5d7fb07520d4b5186a4c53e0396573d79e2d1bc121481c0` |
| Track A RTL | `experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv` | `2f6831c903f3e9de9a9a0e617b3787cccf5ab44693a06d237153baa17af227f7` |
| GELU table | `experiments/exp_031_track_d_unified_q610_trained/metrics.gelu.i2` | `335520fda2ab2e1ef36ee42e19cb119d91a17e846fdd7b52a01fb1697bc66b18` |
| SiLU table | `experiments/exp_031_track_d_unified_q610_trained/metrics.silu.i2` | `2307235e87d12b0bf291299273ba1f8eb344e36374799dfefbac098b660e98ab` |

The normalized model config is vocab size 32, model width 16, two layers, two heads, feed-forward width 32, sequence length 8, and batch size 2. Dropout is 0.0 and initialization standard deviation is 0.02. Its canonical SHA-256 is `db8b313d862c54ac40a4d5ba1b37cf244b5549c7c1e70921d07ec70f5e08d857`.

Seed order is weights, tokens, Torch. Weights seed 11 and Torch seed 33 are fixed for every batch. Token seeds are 47, 83, and 109 in that order.

## Predeclared hard gates

Each gate applies independently to aggregate, GELU, and SiLU in each batch. All nine gates must pass in all three batches for a sweep pass.

| Gate | Limit |
| --- | ---: |
| `abs(perplexity_delta)` | <= 0.15 |
| `top1_agreement` | >= 0.98 |
| `final_hidden_state_cosine_similarity` | >= 0.995 |

Each batch must export exactly 65,536 records per mode and 131,072 interleaved back-to-back II=1 records. The export must prove synchronous active-low reset, zero idle input cycles, zero valid gaps, latency 2, and exact table equality to both `exp_031` and `exp_030`.

## Predeclared stretch summary

Across the three passing batches, report the median aggregate absolute perplexity delta and median aggregate final hidden cosine. The stretch target is median aggregate absolute perplexity delta <= 0.01 and median aggregate cosine >= 0.9999. A stretch miss does not erase hard-gate-passing batch evidence and does not turn a sweep pass into a failure.

## Fixed commands

Run each command once in this order from the repository root. Stop on the first measured hard-gate failure. Do not run later batches after a miss. Do not retry with different tokens, weaker gates, another checkpoint, or training.

```bash
source tools/env.sh && PYTHONDONTWRITEBYTECODE=1 .tools/track-d-venv/bin/python tools/profiles/track_d_activation_v2.py --rtl experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv --top unified_gelu_silu_q610 --output-metrics experiments/exp_033_track_d_unified_q610_token_sweep/batch_47/metrics.json --checkpoint experiments/exp_031_track_d_unified_q610_trained/metrics.checkpoint.pt --model-config '{"vocab_size":32,"d_model":16,"n_layers":2,"n_heads":2,"d_ff":32,"seq_len":8,"batch_size":2}' --seeds 11,47,33 --training-steps 0
source tools/env.sh && PYTHONDONTWRITEBYTECODE=1 .tools/track-d-venv/bin/python tools/profiles/track_d_activation_v2.py --rtl experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv --top unified_gelu_silu_q610 --output-metrics experiments/exp_033_track_d_unified_q610_token_sweep/batch_83/metrics.json --checkpoint experiments/exp_031_track_d_unified_q610_trained/metrics.checkpoint.pt --model-config '{"vocab_size":32,"d_model":16,"n_layers":2,"n_heads":2,"d_ff":32,"seq_len":8,"batch_size":2}' --seeds 11,83,33 --training-steps 0
source tools/env.sh && PYTHONDONTWRITEBYTECODE=1 .tools/track-d-venv/bin/python tools/profiles/track_d_activation_v2.py --rtl experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv --top unified_gelu_silu_q610 --output-metrics experiments/exp_033_track_d_unified_q610_token_sweep/batch_109/metrics.json --checkpoint experiments/exp_031_track_d_unified_q610_trained/metrics.checkpoint.pt --model-config '{"vocab_size":32,"d_model":16,"n_layers":2,"n_heads":2,"d_ff":32,"seq_len":8,"batch_size":2}' --seeds 11,109,33 --training-steps 0
```

## Verification plan

`run.sh` verifies the fixed profile, checkpoint, RTL, behavioral contract, and exporter hashes. It refuses stale or repeated generated artifacts. It records a fresh start time for each command, captures the exact exit status, and invokes `audit.py` after each batch. Temporary raw logs are removed and never committed.

`audit.py` verifies the frozen v1 hashes, unchanged `exp_030` and `exp_031` artifacts, the 19 historical ledger rows, append-only `DEAD_ENDS.md` history, fixed commands, config, seeds, artifact freshness, checkpoint provenance and tensor identity, zero retraining, independent token and task hashes, repeated-inference identity, exact table metadata and bytes, exhaustive counts, II=1, reset, all nine gates, publication policy, and cleanup. It does not train or run inference.

The audit writes `summary.json` only after all three batches pass. The summary includes every batch, worst per-mode values, and three-batch minimum, median, and maximum for aggregate absolute perplexity delta and cosine. It records the stretch verdict separately from the hard-gate verdict.

A measured failure preserves the failing batch diagnostics and checkpoint, publishes no pass summary or ledger row, and appends exact failed gates and values to `DEAD_ENDS.md`. An execution failure is blocked evidence rather than a model verdict. No failed RTL exists.

## Measured result

The first fixed command ran once at `2026-11-29T18:46:33Z` and exited 1. The independent audit passed with `experiment_status="fail"`, `complete=false`, and one verified batch. The stop rule prevented commands for token seeds 83 and 109. Their artifact directories are empty. No pass summary or ledger row exists.

An audit-only recheck first assumed that every prior batch must pass and replaced the root audit metadata before preserving it. No profile command reran. The audit now preserves prior batch evidence on audit errors and accepts measured-failure rechecks. The recovered batch record uses the pre-run `run.sh` modification time as a conservative freshness floor and labels its finish time as reaudit time. All artifact hashes, checkpoint tensors, table evidence, gates, and stop behavior were revalidated from the preserved files.

| Scope | Reference perplexity | Quantized perplexity | Perplexity delta | Top-1 agreement | Final hidden cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aggregate | 1082.7172157683 | 1077.0362842255731 | -5.68093154272708 | 0.9642857015132904 | 0.9999340176582336 |
| GELU | 1084.5435538296979 | 1085.1441319801822 | 0.6005781504843526 | 1.0 | 0.9999640583992004 |
| SiLU | 1080.8908777069023 | 1068.9284364709638 | -11.962441235938513 | 0.9285714030265808 | 0.9999039769172668 |

Exact failed gates are `aggregate.perplexity_delta`, `aggregate.top1_agreement`, `gelu.perplexity_delta`, `silu.perplexity_delta`, and `silu.top1_agreement`. All three cosine gates pass. Five of nine fixed sensitivity gates fail, so the batch is a valid negative.

The exporter verified 65,536 records per mode and 131,072 interleaved back-to-back II=1 records with zero idle input cycles, zero valid gaps, latency 2, and all six synchronous active-low reset checks. GELU and SiLU table hashes match `exp_031` and `exp_030` exactly. The export-report SHA-256 is `a598736fcb826663a18fb46d37ed60cee962012b13a3dd938eac22cf1261d690`.

The source checkpoint SHA-256 remains `b940489c8c85cea3c5d7fb07520d4b5186a4c53e0396573d79e2d1bc121481c0`. The fresh output checkpoint SHA-256 is `538b2e0ad7295160d0be3b2124fd59f08a89e8ac4f157d85b300dee34ff2b097`. Its 29 tensors are identical to the fixed source and reproduce weights SHA-256 `687a8b91e8e6ad23ede297462ebe5ea8842ae17029b4d8bddb9917901e466d42`. Training evidence records `source_kind="pretrained_torch_checkpoint"`, `optimizer_steps=0`, and no retraining during quantized evaluation. Tokens SHA-256 is `7e049995fd4ee87949a5132d7db07ad4f3117943f100be4865ad28b967d52aef`. Task SHA-256 is `bbdc00f9dd54fd0acb45bfb67fb3251400ebeaf9d576907d40e368e7a1684ac5`.

Fresh diagnostics SHA-256 is `6cffc09a7b16635ae04e9aa1af08974441c5688f058b6cb4991c818a65b01b77`. The profile published no `metrics.json` or table sidecars. Diagnostics and the output checkpoint are preserved. No failed RTL exists.

### Explain the Number

This is one token batch from one checkpoint on one synthetic task. Token seed 47 changes the full two-by-eight sequence, not just one sampled target. Its reference perplexity is 1082.7172157683, while the original `exp_031` token batch had reference perplexity 1.0071659550768004. The measured miss therefore shows that the fixed checkpoint and exact `exp_030` tables do not pass every predeclared gate on batch 47. It does not estimate a three-batch median, initialization variance, dataset variance, or production-model robustness.

The stretch summary is not evaluated because the sweep stopped on the first hard-gate miss. Token seeds 83 and 109 remain unrun. Any new robustness question needs a new predeclared bounded unit and must not rerun or weaken this experiment. The campaign resumes at the fresh synthesizer review with `exp_031` retained as the single-batch trained compact pass and `exp_033` retained as the batch-47 negative.
