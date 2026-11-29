# exp_032 two-bit E2Softmax JSD model gate

## Done predicate

Run the fixed base model command exactly once and require exit 0. Require JSD <= 0.08, MaxProbErr <= 0.05, and probability MSE <= 5e-5 on the aggregate and on each row length independently. Run the perturbed model through the same profile with separate output and log, and require a JSD gate failure. Inspect both JSON artifacts for all six rows and 960 logits. Author no SystemVerilog and publish no hardware metrics or ledger row.

## Fixed model contract

`softmax_model.py` reuses the exact `exp_028` source arithmetic. Its pre-run SHA-256 must equal `216ea00eaf5f4bae501b57f66b92d8f6b10811d97e2ef2db92823d53862270cf`. The fixed coefficients are `(256, 205, 171, 146)`. No coefficient, number format, rounding rule, row rule, or representation may change after measurement.

For each signed Q8.8 logit, the model uses the row maximum and computes the 4-bit code as follows.

```text
delta = row_max - logit
approximate = delta + (delta >> 1) - (delta >> 4)
k_y = min(15, (approximate + 128) >> 8)
S15 = sum(1 << (15 - k_y))
lead = S15.bit_length() - 1
k_s = lead - 15
q_index = (S15 >> (lead - 2)) & 3
C[q_index] = (256, 205, 171, 146)[q_index]
ALDivision = round(C[q_index] / 2^(k_y + k_s))
output = min(256, ALDivision)
```

The implementation performs the division as an integer rounded right shift and retains the original floor cross-check. It validates signed 16-bit logits and row lengths 64 or 256. It emits raw unsigned Q8.8 probability codes in `[0,256]`. The immutable oracle normalizes each nonzero row by its integer code sum before computing distribution metrics. The model does not retune or rescale those codes.

## Data shapes

The profile supplies six rows in this order.

| Rows | Regimes | Length per row | Total logits | Seeds |
| --- | --- | ---: | ---: | --- |
| 0, 1, 2 | normal, near-zero, outlier | 64 | 192 | 6401, 6402, 6403 |
| 3, 4, 5 | normal, near-zero, outlier | 256 | 768 | 25601, 25602, 25603 |

Input shape is six signed Q8.8 integer rows. Output shape is one unsigned integer code per logit, 960 codes total. Probability code 256 represents 1.0 at the DUT boundary. The exact vector SHA-256 must remain `bb8669cba59f7631d0543b456fd181350d32e24dca0155d1664fe9252a15db8c`.

## Fixed gates

| Metric | Limit | Required scopes | Role |
| --- | ---: | --- | --- |
| JSD | <= 0.08 | aggregate, length 64, length 256 | hard gate |
| MaxProbErr | <= 0.05 | aggregate, length 64, length 256 | hard gate |
| Probability MSE | <= 5e-5 | aggregate, length 64, length 256 | hard gate |
| TV | none | recorded per row, length, and aggregate | diagnostic only |
| KL | none | recorded per row, length, and aggregate | diagnostic only |

JSD is natural-log zero-safe Jensen-Shannon divergence. TV and KL cannot reject this rescue because no limits are declared. The exact-rounded Q8.8 floor already passes the fixed JSD, MaxProbErr, and MSE gates.

## Commands and negative control

The base command is fixed before execution.

```bash
source tools/env.sh && PYTHONDONTWRITEBYTECODE=1 python3 tools/profiles/streaming_softmax_v2.py experiments/exp_032_e2softmax_2bit_jsd_rescue --model-check experiments/exp_032_e2softmax_2bit_jsd_rescue/softmax_model.py --model-output experiments/exp_032_e2softmax_2bit_jsd_rescue/model_check.json --max-js-divergence 0.08 --max-probability-error 0.05 --max-probability-mse 5e-5
```

The perturbed command uses `perturbed_model.py` and `perturbed_model_check.json` with the same profile and limits. `perturbed_model.py` imports the unchanged base function, adds 64 to output position zero in each row, and saturates at 256. This changes one output code per row and no coefficient. It must fail at least one JSD gate.

The direct import smoke uses a literal sparse row `[0, 256, -256, 1024] + [0] * 60`. The fixed model accepts only 64 or 256 elements, so the smoke does not weaken row validation to accept a shorter row. Its literal input, output, length, and raw code sum are captured in `smoke.log` before the fixed profile run.

## Evidence boundary

This unit is a model-only pre-RTL gate on the immutable six-row v2 corpus. It provides no LUT, FF, DSP, EBR, Fmax, latency, II=1, reset, synthesis, or production-model evidence. Passing permits RTL to start under the existing Track B contract. It does not establish a hardware finalist or downstream zero-retraining viability.

`model_check.json` is the base result. `perturbed_model_check.json` and final `diagnostics.json` are the intentional perturbed failure. `model.log`, `perturbed.log`, and `smoke.log` preserve execution evidence. No raw EDA log is produced.

## Measured base result

The fixed command exited 0. The aggregate and both length gates passed. The base model SHA-256 is `216ea00eaf5f4bae501b57f66b92d8f6b10811d97e2ef2db92823d53862270cf`, which exactly matches the historical `exp_028` model. `model_check.json` SHA-256 is `4003c8099b3a8ec4072aaece579ad46798ac8e4410a288f2e73b1b8a03b6b78a`.

| Scope | JSD | TV | KL diagnostic | MaxProbErr | Probability MSE | Raw code sum | Raw mass | Zero codes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggregate | 0.042075521603270286 | 0.22837560837919535 | 1.5430070644943803 | 0.019769354474365897 | 2.168294437469054e-06 | 1603 | 6.26171875 | 453 |
| Length 64 | 0.010408587470232811 | 0.09637615864038064 | 0.2687133582626759 | 0.019769354474365897 | 8.175584106776151e-06 | 781 | 3.05078125 | 76 |
| Length 256 | 0.03166693413303748 | 0.13199944973881472 | 1.2742937062317043 | 0.008081811628209697 | 6.664720201422801e-07 | 822 | 3.2109375 | 377 |

| Row | Regime | Length | JSD | TV | MaxProbErr | Probability MSE | Raw mass | Zero codes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | normal | 64 | 0.010406583822645414 | 0.09494744145194473 | 0.019769354474365897 | 2.452291600928352e-05 | 1.05078125 | 13 |
| 1 | near-zero | 64 | 1.96463071033216e-06 | 0.0014286046095301954 | 0.0001243470424275063 | 3.836310649022467e-09 | 1.0 | 0 |
| 2 | outlier | 64 | 3.9016877065766346e-08 | 1.1257890572486178e-07 | 1.1257890575322449e-07 | 3.9590897109836836e-16 | 1.0 | 63 |
| 3 | normal | 256 | 0.03166501809486849 | 0.13055816631167738 | 0.008081811628209697 | 1.9991869801633114e-06 | 1.2109375 | 122 |
| 4 | near-zero | 256 | 1.8770187622453813e-06 | 0.001441170840932539 | 3.054605980790147e-05 | 2.2908016454508536e-10 | 1.0 | 0 |
| 5 | outlier | 256 | 3.901940673867459e-08 | 1.1258620479625176e-07 | 1.1258620480347759e-07 | 9.898366265435396e-17 | 1.0 | 255 |

The direct smoke returned 64 integer codes with raw code sum `259`. Its first four outputs were `[2, 8, 1, 128]`. The complete literal input and output are in `smoke.log`.

## Measured perturbed result

The perturbed command exited 1 as required. `perturbed_model.py` SHA-256 is `e24e6e489d104981d7003211a3c2dbfa59207346a3390d034f8fe2c3b7528f81`. `perturbed_model_check.json` SHA-256 is `317a67423c605a57c7f6dca83f081ad1a2510f6890f05df3fa3046082b2e1819`. Final `diagnostics.json` is byte-identical to that perturbed result.

| Scope | JSD | TV | KL diagnostic | MaxProbErr | Probability MSE | Raw code sum | Raw mass | Zero codes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggregate | 0.418024173212581 | 1.224175698655349 | 2.689566931038132 | 0.19999999996224868 | 0.0003188546214229254 | 1987 | 7.76171875 | 450 |
| Length 64 | 0.18501111489866737 | 0.601238389488822 | 0.8147980888317135 | 0.19999999996224868 | 0.0008120343242134462 | 973 | 3.80078125 | 75 |
| Length 256 | 0.23301305831391367 | 0.6229373091665269 | 1.8747688422064184 | 0.19999999996224868 | 0.00019555969572529518 | 1014 | 3.9609375 | 375 |

The perturbed model failed all nine declared gates, including `accuracy.aggregate.JSD`, `accuracy.length_64.JSD`, and `accuracy.length_256.JSD`. The intended JSD negative control is therefore decisive.

## JSON inspection boundary

Both JSON artifacts contain exactly six rows and 960 input, output, and reference codes. They record per-row, per-length, and aggregate JSD, TV, MaxProbErr, probability MSE, raw code sums, raw mass, normalization evidence, hashes, and zero-code counts. `inspection.log` preserves the direct assertions and values.

The v2 model JSON schema records `status` and `failed_gates` but does not embed numeric CLI threshold fields. The exact fixed command above and `inspection.log` bind the numeric limits. The generated JSON artifacts were not edited. TV and KL have null limits because neither is gated.

## Preservation checks

The run starts at branch `research` HEAD `9544d0d57aae204817d39890e526772aa5c443e2`. The Softmax v2 oracle SHA-256 is `5c98f6688fce44d2dac42895face6b121b523b20b49b8ba2eef5a6e0a5fae70f`. The frozen v1 hashes, 19 ledger data rows, and all historical `DEAD_ENDS.md` content are checked again before commit.
