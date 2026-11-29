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

## Attack the Premise full-logit pivot

The clipped 4-bit `ref=x0` nibble-rebase premise is superseded. It loses raw logits and cannot reproduce the non-additive floor rounding of successive online-max rebases. Exact equality with the old `exp_032` model is therefore neither required nor a gate.

`full_logit_model.py` stores each signed Q8.8 logit without clipping in a conceptual 512x16 memory split into two 256-entry banks. Its input pass keeps signed `row_max` and unsigned 24-bit `S15`. A new maximum floor-shifts the old sum by `Log2Exp(new_max-row_max)` before the new term is added. Its output pass rereads each raw logit, derives `k_y`, `k_s`, and the two-bit `q_index`, then applies fixed coefficients `(256,205,171,146)` with round-to-nearest-even division and saturates only the final probability code at 256. The model runtime uses integer arithmetic only.

The schedule checker assigns the lowest free address after completed reads, records every write and read pointer and bank, and rejects unread overwrites. On the fixed six-row corpus it accepts cycles 0 through 959 without gaps. Each row starts output two cycles after its last accept and emits one code per cycle. The 512x16 memory peaks at 258 live entries, records 702 safe address-reuse events after prior reads, and has zero output overlaps, same-address collisions, or unread overwrites. This is fixed-corpus schedule evidence only. It does not prove arbitrary-length safety, DP16KD inference, reset behavior, timing, or hardware area.

The direct 64-element smoke passed with raw code sum 259 and first four outputs `[2,8,1,128]`. The fixed base profile command then passed all nine aggregate and per-length gates on six rows and 960 logits.

| Scope | JSD | TV | MaxProbErr | Probability MSE | Raw mass | Zero codes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggregate | 0.06493209894815062 | 0.2549426262108862 | 0.019769354474365897 | 2.75276067468609e-06 | 6.0859375 | 498 |
| Length 64 | 0.010408587470232811 | 0.09637615864038064 | 0.019769354474365897 | 8.175584106776151e-06 | 3.05078125 | 76 |
| Length 256 | 0.054523511477917806 | 0.15856646757050555 | 0.01431274343179946 | 1.3970548166635744e-06 | 3.03515625 | 422 |

The fixed gates remain JSD <= 0.08, MaxProbErr <= 0.05, and probability MSE <= 5e-5. TV and KL remain diagnostics. The normal length-256 row now has raw mass 1.03515625 and 167 zero codes. No coefficient, threshold, corpus row, or number format changed.

`full_logit_perturbed.py` adds 64 to output position zero in each row and saturates at 256. The negative control failed JSD in all three scopes. Aggregate JSD was 0.44613982655634693, length-64 JSD was 0.18501111489866737, and length-256 JSD was 0.2611287116576796. It also failed MaxProbErr and probability MSE in all three scopes.

The base model SHA-256 is `477c5e79616a085bb55154df96732e85e7fd68a8bc465d36bcf28dad6c4201c5`. The perturbed model SHA-256 is `70be57e480cc0c8b5384c37879d68f39be2014f4ca805d545a930b12038cfd64`. The base check SHA-256 is `58bd00b9899ad668bc8814850aa3a2c7ab00977fc0a42236abc6a8f599a3fe45`. The perturbed check SHA-256 is `5d147d1f441ba6656d95b6e069c2a0a31d42f34d26e2476e44644d82d95c8612`. The schedule check SHA-256 is `0ffadee54be744c9c41363bca15a5ec8a2abe8148cfc7a7fe2d4c121940017f3`.

`full_logit_preflight.log`, `full_logit_schedule.log`, `full_logit_schedule_inspection.log`, `full_logit_smoke.log`, `full_logit_model.log`, `full_logit_perturbed.log`, and `full_logit_inspection.log` preserve the checks. The old model artifacts and `diagnostics.json` remain byte-identical. The profile writes `diagnostics.json` during model runs, so each invocation temporarily moved the old file aside and restored its exact bytes afterward. No RTL, hardware metrics, ledger row, or old-model equality gate was created. Full-logit RTL may start from this verified arithmetic and fixed-corpus schedule.

## Full-logit RTL local verification

The local Verilator build passed. The base simulation exited 0 and matched `full_logit_model.py` for 960 of 960 records in both the drained accuracy pass and the independent contiguous II=1 pass. The C++ integer model also matched the Python-generated expected TSV before RTL comparison. All six rows had exactly 2 cycles from last accept to first output. Inputs occupied cycles 0 through 959 without gaps. Each row emitted one probability per cycle, and every first output was last accept plus 2.

The testbench asserted active-low reset during the input phase after 17 accepted logits and during the output phase while `valid_out` was high. Reset acted synchronously. The next edge cleared `valid_out`, metadata valid, input and read counters, row index, and write and read pointers. Reset release produced no stale output.

Five negative controls were rejected. These were an altered coefficient, an altered output code, a missing valid-cycle record, false reset evidence, and a forced row-1 write pointer of 0 at cycle 64. The forced pointer collides with the row-0 synchronous read request at the same edge and also violates the committed pointer schedule. The base report had zero same-address collisions, unread overwrites, invalid reads, and unsafe address reuse for both physical read-issue cycles and logical output cycles.

The RAM idiom is one 512 by 16 synchronous simple-dual-port memory. A write enable controls the write port. A registered read data assignment controls the read port. The memory has no reset and no asynchronous read. Pointer bit 8 selects the two logical 256-entry banks. Pointer bits 7 down to 0 select the bank entry. No second memory, LUTRAM, distributed row buffer, nibble store, rebase, or logit clipping is present.

`full_logit_rtl_controls.json` and `full_logit_rtl_local.log` retain the concise local verdicts and source hashes. Local `obj_dir`, VCD, Python cache, and bytecode artifacts were removed. No full research profile, Yosys, nextpnr, or commit ran.

The source and harness are ready for a fresh measurement agent. The main remaining risk is synthesis inference and area. Exactly one DP16KD, the 320-LUT ceiling, the 256-FF ceiling, and timing remain unmeasured. The RTL has one `log2_exp_code` function definition but evaluates it in concurrent input and output combinational logic. Yosys may inline both call sites, so the later mapped LUT result must confirm that this remains within the fixed budget.

## Full-logit RTL measurement failure

The fixed command ran once at `2026-11-29T17:43:04Z`. Local controls passed. The research profile then published `diagnostics.json` with `status="fail"`, `stage="rtl"`, `failed_gates=["resources.LUT"]`, and `metrics_published=false`. Final mapped area was 916 LUT4 plus 0 TRELLIS_COMB, 192 FFs, 0 DSPs, and exactly 1 DP16KD. The fixed LUT limit was 320, so the candidate missed by 596 LUTs. FF, DSP, EBR, latency, accuracy, reset, II=1, schedule, and collision gates passed.

Aggregate JSD was `0.06493209894815062`, TV was `0.2549426262108862`, MaxProbErr was `0.019769354474365897`, and probability MSE was `2.75276067468609e-06`. Length 64 measured JSD `0.010408587470232811`, TV `0.09637615864038064`, MaxProbErr `0.019769354474365897`, and MSE `8.175584106776151e-06`. Length 256 measured JSD `0.054523511477917806`, TV `0.15856646757050555`, MaxProbErr `0.01431274343179946`, and MSE `1.3970548166635744e-06`. All six rows and 960 logits were present. The stream proved input II=1, per-row output II=1, latency 2, synchronous active-low reset, no output overlap, and zero physical or logical collisions.

Seeds 1, 2, and 3 achieved `33.46832275390625`, `34.06806564331055`, and `33.52104949951172` MHz. The median was `33.52104949951172` MHz and the spread was `0.5997428894042969` MHz. No minimum Fmax gate applied. One simulation, one synthesis, and three routes were used with 60-second EDA timeouts.

The independent audit helper exposed a parser defect before writing `audit.json`. It counted `$memrd` and `$memwr_v2` as two memories. An independent exact-profile Yosys map reproduced 916 LUT4s, 192 FFs, 0 DSPs, and one DP16KD. It found no `$mul`, `$div`, LUTRAM, or FF row-buffer fallback. The measured resource miss is final. No threshold, coefficient, resource limit, or seed changed. No changed-limit rerun occurred.

The failed RTL, testbench, runner, audit helper, schedule helper, controls, and build directory were removed from the working tree after the direct deletion request was blocked. They are preserved outside the repository at `/tmp/exp_032_full_logit_failed_rtl_20261129T174304Z`. The committed model artifacts and fresh `diagnostics.json` remain in place. The exact failure record is Q-B6 in `DEAD_ENDS.md`. No ledger row or experiment commit was created.
