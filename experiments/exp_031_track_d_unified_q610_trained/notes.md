# exp_031 trained Track D v2 sensitivity

## Question and evidence boundary

Measure the downstream effect of the committed `exp_030` unified Q6.10 GELU/SiLU tables on one deterministic trained compact Transformer. The accepted RTL is `experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv` at HEAD `b291110`. This experiment does not change RTL, tables, model gates, profile code, or training settings.

The profile trains the model, exports the exact RTL tables, repeats quantized inference bitwise, and writes `diagnostics.json` on every outcome. Only a passing fresh `metrics.json` supports a research pass. A measured gate failure retains `diagnostics.json` and `metrics.checkpoint.pt` but publishes no metrics, table sidecars, failed RTL, or ledger row. A 60-second worker timeout is a blocked harness result, not a model verdict.

This is a compact synthetic next-token task, not a production benchmark. One deterministic trained run provides no repeat-run spread. Seeds `11,22,33` initialize weights, tokens, and Torch. They are not three independent trials.

## Fixed command

Run this command once from the repository root.

```bash
source tools/env.sh && PYTHONDONTWRITEBYTECODE=1 .tools/track-d-venv/bin/python tools/profiles/track_d_activation_v2.py --rtl experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv --top unified_gelu_silu_q610 --output-metrics experiments/exp_031_track_d_unified_q610_trained/metrics.json --model-config '{"vocab_size":32,"d_model":16,"n_layers":2,"n_heads":2,"d_ff":32,"seq_len":8,"batch_size":2}' --seeds 11,22,33 --training-steps 400
```

No network, pretrained checkpoint, threshold override, reduced training, or changed rerun is allowed.

## Fixed model and training contract

The normalized config is vocab size 32, model width 16, two layers, two heads, feed-forward width 32, sequence length 8, and batch size 2. Dropout is 0.0 and initialization standard deviation is 0.02. Its canonical SHA-256 is `db8b313d862c54ac40a4d5ba1b37cf244b5549c7c1e70921d07ec70f5e08d857`.

The profile trains for exactly 400 Adam steps at learning rate `3e-3` on a fixed seeded next-token task. It then uses eval mode, deterministic algorithms, one CPU thread, and no retraining during quantized evaluation. The input prefix has shape `[2,7]`, so each activation scope scores 14 target tokens. GELU and SiLU are evaluated separately. Aggregate sensitivity is the mean of the two scopes except activation MaxAE, which is their maximum.

The immutable profile SHA-256 is `861c9180f33ae86c9e2ff124729e0cb37062b4360be4c39b3b9f06d6f6edfd2c`, verified in `24da9a8`. The behavioral contract SHA-256 is `14ee5f1dc46bc774ed9bfd290ebea69a338fba42c5eaf7b49ee2777277bbd9f6`. The exporter SHA-256 is `4c66082124a79d1f035ae0d754c73e1fa1ce6e052d7e5c54101e429282254abe`. The `exp_030` RTL SHA-256 is `2f6831c903f3e9de9a9a0e617b3787cccf5ab44693a06d237153baa17af227f7`.

The exact expected little-endian int16 table hashes are GELU `335520fda2ab2e1ef36ee42e19cb119d91a17e846fdd7b52a01fb1697bc66b18` and SiLU `2307235e87d12b0bf291299273ba1f8eb344e36374799dfefbac098b660e98ab`. Each table has 65,536 records. The exporter interleaves both modes for 131,072 back-to-back II=1 records and proves synchronous active-low reset behavior.

## Fixed gates

All three gates apply to aggregate, GELU, and SiLU.

| Gate | Limit |
| --- | ---: |
| `abs(perplexity_delta)` | <= 0.15 |
| `top1_agreement` | >= 0.98 |
| `final_hidden_state_cosine_similarity` | >= 0.995 |

Activation MSE, activation MaxAE, active-range MSE, active MaxAE, and active DWMSE are diagnostics, not weaker substitutes for the fixed sensitivity gates.

## Verification plan

`run.sh` verifies the profile, behavioral contract, exporter, and `exp_030` RTL hashes. It removes stale metrics, checkpoint, diagnostics, table sidecars, temporary files, caches, and raw logs. It records `RUN_STARTED_NS`, invokes the fixed command once, records its exact exit status, and runs `audit.py` on both measured pass and measured failure.

`audit.py` checks freshness, source/profile/exporter/config/checkpoint/table hashes, 65,536 records per mode, 131,072 interleaved II=1 and reset evidence, `research_use=true`, exactly 400 Adam steps, fixed config and seeds, checkpoint contents and weights, deterministic repeated inference, every sensitivity field, aggregate arithmetic, exact failed-gate ordering, publication policy, and cleanup. On pass it also verifies `metrics.json`, both table sidecars, and the metrics hash. It does not train or run model inference.

A measured failure is valid negative evidence when the audit confirms the complete diagnostics and checkpoint. An execution failure with `failed_gates=["execution"]` is blocked unless it is the expected hard 60-second timeout. No second measurement is allowed.

## Measured result

The single fixed profile command exited 0 at `2026-11-29T10:44:07Z`. `audit.json` has `status="pass"` and `experiment_status="pass"`. All nine fixed sensitivity gates pass. No training or inference rerun occurred.

| Scope | Reference perplexity | Quantized perplexity | Perplexity delta | Top-1 agreement | Final hidden cosine | Activation MSE | Activation MaxAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggregate | 1.0071659550768004 | 1.0071619282030668 | -4.026873733575798e-06 | 1.0 | 0.999979168176651 | 2.775746636984877e-07 | 0.004425108432769775 |
| GELU | 1.0071512409619252 | 1.0071524922316066 | 1.25126968142375e-06 | 1.0 | 0.9999892115592957 | 1.344042601658657e-07 | 0.004028962925076485 |
| SiLU | 1.0071806691916756 | 1.007171364174527 | -9.305017148575345e-06 | 1.0 | 0.9999691247940063 | 4.207450672311097e-07 | 0.004425108432769775 |

GELU active MSE is `5.375842420107801e-07`, active MaxAE is `0.004028962925076485`, and active DWMSE is `1.3795657878290513e-06`. SiLU active MSE is `1.173644477603375e-06`, active MaxAE is `0.004425108432769775`, and active DWMSE is `2.031681560765719e-06`. Both use DWMSE sigma 1.5 and 65,536 activation vectors.

Training used exactly 400 Adam steps. Initial loss was `3.48294997215271` and final loss was `0.00715869665145874`. The task SHA-256 is `00e7f4fa6dfc974f29b834376e243afcd9cc4e980e7059df7b2e7f99a026a69b`. Training and checkpoint evidence have `research_use=true`. Quantized evaluation did not retrain the model.

The checkpoint SHA-256 is `b940489c8c85cea3c5d7fb07520d4b5186a4c53e0396573d79e2d1bc121481c0`. Its 29 state-dict tensors reproduce weights SHA-256 `687a8b91e8e6ad23ede297462ebe5ea8842ae17029b4d8bddb9917901e466d42`. Tokens SHA-256 is `9f72f3eca3e3bc6e946a297aa97c6ce4358601416b3185ccd655c5da29a8f107`. Each scope scores 14 next-token targets with hidden shape `[2,7,16]` and logits shape `[2,7,32]`.

GELU hidden, logits, repeat-hidden, and repeat-logits hashes are `b58e9db829d5be006694297026ac5b66bb49e903f599bd0ba3f9bc781fadbddc`, `ed0899adc9ffcfac5e46a405074bc94cb356991973ef6d13cd732801f8a7996f`, `b58e9db829d5be006694297026ac5b66bb49e903f599bd0ba3f9bc781fadbddc`, and `ed0899adc9ffcfac5e46a405074bc94cb356991973ef6d13cd732801f8a7996f`. Reference hidden and logits hashes are `0351960960313108445468e07c7ea2543735701d018f9c575f2baec9d216b658` and `eedb6b4a66262c7c0689147742b06db64b39d701751049474137267ffaf2dfa2`.

SiLU hidden, logits, repeat-hidden, and repeat-logits hashes are `dc9b16dbcd9ecfffca2600b06fba8ca6f3d9b76b79904d342e012d37bf0489f5`, `487ec6523dae5d48d3761457e673f179db3626b3ea4aa5b17362d317b7b0b987`, `dc9b16dbcd9ecfffca2600b06fba8ca6f3d9b76b79904d342e012d37bf0489f5`, and `487ec6523dae5d48d3761457e673f179db3626b3ea4aa5b17362d317b7b0b987`. Reference hidden and logits hashes are `9643d299c6967df345b7fbbc3ac5c78233f99e8273b9ea8ae80eae3e6d6a258e` and `de6b796c484f7c81e1e37bc3bda2a14c5f3c19c833701ea7f137d7493db8a18f`. Repeated inference is bitwise identical in both scopes. Quantized and reference outputs are not bitwise identical.

The exporter verified 65,536 records per mode and 131,072 interleaved back-to-back II=1 records with zero idle input cycles and zero valid gaps. Both modes have latency 2. All six synchronous active-low reset checks pass. The export-report SHA-256 is `a598736fcb826663a18fb46d37ed60cee962012b13a3dd938eac22cf1261d690`.

`metrics.json` SHA-256 is `318c43983d25d600782fcbbf095016bacc561938b89e4e88a9524baf9fd86b5a`. `diagnostics.json` SHA-256 is `f68867691ac48a35af43822772a9372c9ea5de307e666c42f8d5e81cd7b51aa0`. The published table sidecars match the committed `exp_030` records byte-for-byte. Generated directories, VCD files, raw logs, temporary files, and Python caches are absent.

### Explain the Number

This is one deterministic trained run with no spread. The fixed seeds select one initialization, one token batch, and one Torch seed. The measured deltas describe exact `exp_030` table substitution on a two-layer, 16-wide Transformer trained for 400 steps on one synthetic next-token batch. They do not estimate variance across initializations or datasets. The compact task has 14 scored targets per scope and is not a production language-model benchmark.

Prove It Works required the fresh metrics, diagnostics, checkpoint payload, sidecars, and audit. Build the Lever produced the rerunnable `run.sh` and `audit.py`. The first audit rejected an invalid cross-range MSE comparison. The second rejected a checkpoint/report field-set mismatch. The third found an incorrect delimiter count in the new ledger row. The stamp helper then exposed one remaining extra trailing field before it could write a SHA. All were audit or recording defects corrected without another profile invocation. The audit now rejects extra CSV fields, and the final audit and ledger schema tests pass on the preserved artifacts.

## Verbatim sensitivity and training evidence

```json
{
  "schema_version": 2,
  "torch_version": "2.15.0",
  "python_version": "3.14.6",
  "numpy_version": "2.5.4",
  "num_threads": 1,
  "deterministic_algorithms": true,
  "device": "cpu",
  "model_training": false,
  "dropout": 0.0,
  "repeat_inference_identical": true,
  "model_config": {
    "vocab_size": 32,
    "d_model": 16,
    "n_layers": 2,
    "n_heads": 2,
    "d_ff": 32,
    "seq_len": 8,
    "batch_size": 2,
    "dropout": 0.0,
    "init_std": 0.02
  },
  "model_config_sha256": "db8b313d862c54ac40a4d5ba1b37cf244b5549c7c1e70921d07ec70f5e08d857",
  "weights_sha256": "687a8b91e8e6ad23ede297462ebe5ea8842ae17029b4d8bddb9917901e466d42",
  "tokens_sha256": "9f72f3eca3e3bc6e946a297aa97c6ce4358601416b3185ccd655c5da29a8f107",
  "token_count": 14,
  "training": {
    "source_kind": "trained_compact_transformer",
    "optimizer": "Adam",
    "optimizer_steps": 400,
    "initial_loss": 3.48294997215271,
    "final_loss": 0.00715869665145874,
    "retraining_during_quantized_evaluation": false,
    "research_use": true,
    "task_sha256": "00e7f4fa6dfc974f29b834376e243afcd9cc4e980e7059df7b2e7f99a026a69b",
    "source_sha256": null
  },
  "checkpoint": {
    "artifact": "metrics.checkpoint.pt",
    "sha256": "b940489c8c85cea3c5d7fb07520d4b5186a4c53e0396573d79e2d1bc121481c0",
    "research_use": true,
    "weights_sha256": "687a8b91e8e6ad23ede297462ebe5ea8842ae17029b4d8bddb9917901e466d42",
    "backend": "compact"
  },
  "aggregate": {
    "final_hidden_state_cosine_similarity": 0.999979168176651,
    "reference_perplexity": 1.0071659550768004,
    "quantized_perplexity": 1.0071619282030668,
    "perplexity_delta": -4.026873733575798e-06,
    "top1_agreement": 1.0,
    "activation_MSE": 2.775746636984877e-07,
    "activation_MaxAE": 0.004425108432769775,
    "token_count": 14
  },
  "per_activation": {
    "gelu": {
      "final_hidden_state_cosine_similarity": 0.9999892115592957,
      "reference_perplexity": 1.0071512409619252,
      "quantized_perplexity": 1.0071524922316066,
      "perplexity_delta": 1.25126968142375e-06,
      "top1_agreement": 1.0,
      "activation_MSE": 1.344042601658657e-07,
      "activation_MaxAE": 0.004028962925076485,
      "token_count": 14,
      "final_hidden_state_sha256": "b58e9db829d5be006694297026ac5b66bb49e903f599bd0ba3f9bc781fadbddc",
      "reference_final_hidden_state_sha256": "0351960960313108445468e07c7ea2543735701d018f9c575f2baec9d216b658",
      "logits_sha256": "ed0899adc9ffcfac5e46a405074bc94cb356991973ef6d13cd732801f8a7996f",
      "reference_logits_sha256": "eedb6b4a66262c7c0689147742b06db64b39d701751049474137267ffaf2dfa2",
      "repeat_hidden_state_sha256": "b58e9db829d5be006694297026ac5b66bb49e903f599bd0ba3f9bc781fadbddc",
      "repeat_logits_sha256": "ed0899adc9ffcfac5e46a405074bc94cb356991973ef6d13cd732801f8a7996f",
      "repeat_inference_identical": true,
      "bitwise_identical": false,
      "final_hidden_state_shape": [
        2,
        7,
        16
      ],
      "logits_shape": [
        2,
        7,
        32
      ],
      "active_MSE": 5.375842420107801e-07,
      "active_max_abs_error": 0.004028962925076485,
      "active_DWMSE": 1.3795657878290513e-06,
      "dwmse_sigma": 1.5,
      "activation_vectors": 65536
    },
    "silu": {
      "final_hidden_state_cosine_similarity": 0.9999691247940063,
      "reference_perplexity": 1.0071806691916756,
      "quantized_perplexity": 1.007171364174527,
      "perplexity_delta": -9.305017148575345e-06,
      "top1_agreement": 1.0,
      "activation_MSE": 4.207450672311097e-07,
      "activation_MaxAE": 0.004425108432769775,
      "token_count": 14,
      "final_hidden_state_sha256": "dc9b16dbcd9ecfffca2600b06fba8ca6f3d9b76b79904d342e012d37bf0489f5",
      "reference_final_hidden_state_sha256": "9643d299c6967df345b7fbbc3ac5c78233f99e8273b9ea8ae80eae3e6d6a258e",
      "logits_sha256": "487ec6523dae5d48d3761457e673f179db3626b3ea4aa5b17362d317b7b0b987",
      "reference_logits_sha256": "de6b796c484f7c81e1e37bc3bda2a14c5f3c19c833701ea7f137d7493db8a18f",
      "repeat_hidden_state_sha256": "dc9b16dbcd9ecfffca2600b06fba8ca6f3d9b76b79904d342e012d37bf0489f5",
      "repeat_logits_sha256": "487ec6523dae5d48d3761457e673f179db3626b3ea4aa5b17362d317b7b0b987",
      "repeat_inference_identical": true,
      "bitwise_identical": false,
      "final_hidden_state_shape": [
        2,
        7,
        16
      ],
      "logits_shape": [
        2,
        7,
        32
      ],
      "active_MSE": 1.173644477603375e-06,
      "active_max_abs_error": 0.004425108432769775,
      "active_DWMSE": 2.031681560765719e-06,
      "dwmse_sigma": 1.5,
      "activation_vectors": 65536
    }
  }
}
```
