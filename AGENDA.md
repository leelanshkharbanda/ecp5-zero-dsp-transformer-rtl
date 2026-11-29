# Research agenda

Read `RESEARCH_BRIEF.md` and `AGENTS.md` first. This agenda covers the committed activation evidence through `exp_030`, the trained compact Track D result in `exp_031`, the historical `exp_026` negative stretch-target result, and the `exp_027` and `exp_028` pre-RTL Softmax results under the legacy epsilon-KL gate. `exp_030` is the verified Track A finalist. `exp_031` passes all fixed trained compact sensitivity gates and retains the exact tables, checkpoint, and diagnostics. `exp_033` stopped on token batch 47 after five of nine fixed sensitivity gates failed. `exp_034` then ran token batches 83 and 109 once each under a no-stop census. Both failed three perplexity gates, while all top-1 and cosine gates passed. No three-batch robustness pass exists. `exp_023` remains the committed one-cycle baseline and `exp_025` its unchanged timing audit. Tools fix `4a64b44` corrected probability-mass normalization but retained the impossible KL gate. The anti-trap harness unit replaces that gate with zero-safe JSD, optional TV, MaxProbErr, and probability MSE after proving the exact Q8.8 floor. Rule B preserves the `exp_030` Pareto winner while reporting its unmet 95.0 MHz stretch target. `exp_029` is closed as a pre-RTL accuracy failure after its third and final bounded model attempt.

`exp_032` passed the fixed two-bit JSD model gate, then replaced the clipped nibble-rebase model with a verified full-logit online-sum model. Its full-logit RTL passed accuracy, II=1, reset, latency, EBR, and DSP gates but failed the fixed LUT gate at 916 versus 320. Track B and Track C have no committed finalist. The next action is a fresh synthesizer review. Do not retune or restore the failed RTL. No historical measurement or `DEAD_ENDS.md` record is rewritten.

## Verified evidence

LUT means `LUT4 + TRELLIS_COMB`. All rows have 0 DSPs and verified II=1. `exp_030` has 2-cycle latency. The other rows have 1-cycle profile latency. All routes used a 100.0 MHz constraint. Fmax values marked seed 1 have no spread.

| Experiment | LUT | FF | Fmax MHz | Active MSE | Full MSE | MaxAE | DWMSE | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [`exp_010`](experiments/exp_010_gelu_q88_timing_audit/metrics.json) GELU Q8.8 audit | 80 | 34 | 50.976192474365234 median, 1.2273292541503906 spread, seeds 1 to 3 | 4.6883068405997194e-05 | 2.9309071542262345e-06 | 0.024675350701685 | 0.00012650115821159766 | Committed pass |
| [`exp_011`](experiments/exp_011_silu_q88_timing_audit/metrics.json) SiLU Q8.8 audit | 112 | 34 | 49.62779235839844 median, 1.38580322265625 spread, seeds 1 to 3 | 8.594727284559059e-05 | 5.404762947379886e-06 | 0.02754041421009347 | 9.616062486562985e-05 | Committed pass |
| [`exp_013`](experiments/exp_013_unified_gelu_silu_q88/metrics.json) unified Q8.8 aggregate | 162 | 35 | 49.72650146484375, seed 1 | 6.340566563947754e-05 | 3.979695067756521e-06 | 0.02754041421009347 | 0.00010153815827352733 | Committed resource result, above ML-safe MaxAE |
| [`exp_021`](experiments/exp_021_silu_q610_rom_interp/metrics.json) SiLU Q6.10 | 151 | 34 | 57.09392166137695, seed 1 | 1.173643018944515e-06 | 4.207454387702731e-07 | 0.0044251087806624345 | 2.031681253174662e-06 | Committed pass |
| [`exp_022`](experiments/exp_022_gelu_q610_rom_interp/metrics.json) GELU Q6.10 | 123 | 34 | 60.7459602355957, seed 1 | 5.643250445141283e-07 | 1.41089872045349e-07 | 0.004028964062792 | 1.4614000705802626e-06 | Committed pass |
| [`exp_023`](experiments/exp_023_unified_gelu_silu_q610/metrics.json) unified Q6.10 aggregate | 231 | 35 | 55.7196159362793, seed 1 | 8.555946819951857e-07 | 2.7757011366901384e-07 | 0.0044251087806624345 | 1.7056024889937295e-06 | Committed one-cycle baseline |
| [`exp_025`](experiments/exp_025_unified_gelu_silu_q610_timing_audit/metrics.json) unchanged unified Q6.10 timing audit | 231 | 35 | 55.533958435058594 median, 0.5228424072265625 spread, seeds 1 to 3 | 8.555946819951857e-07 | 2.7757011366901384e-07 | 0.0044251087806624345 | 1.7056024889937295e-06 | Committed pass |
| [`exp_030`](experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/metrics.json) registered-ROM unified Q6.10 rescue | 203 | 66 | 80.50233459472656 median, 4.219169616699219 spread, seeds 1 to 3 | 8.555946819951857e-07 | 2.7757011366901384e-07 | 0.0044251087806624345 | 1.7056024889937295e-06 | Committed Track A finalist |

`exp_013` and `exp_023` report aggregate accuracy in this table. `exp_030` is bit-exact to `exp_023`, so it reports the same aggregate and per-mode values. Their per-mode values are in `INSIGHTS.md` and the linked metrics. Q8.8 and Q6.10 use different scales and oracle contracts. Do not rank their error values as a direct format comparison.

The ROM-interpolation premise has three measured wins. `exp_021` uses 151 LUTs versus the rejected 318-LUT `exp_020` candidate under the same Q6.10 oracle. `exp_023` uses 231 LUTs versus the 274-LUT standalone sum and the 292-LUT hierarchy-preserved mux control. `exp_030` preserves the arithmetic and reduces the mapped result to 203 LUTs with one interior post-ROM register stage.

## Negative timing result

`exp_026` tested one extra ROM-output register and failed its fixed median >=95.0 MHz stretch target on the single three-seed run. It was bit-exact to `exp_023` for 131072/131072 mode/input records with latency 2 and passed reset, II=1, accuracy, and resource checks. It measured 203 LUTs, 66 FFs, 0 DSPs, 0 EBRs, and no pre-mapping `$mul` or `$div`. Seed Fmax values were 79.9488296508789, 80.50233459472656, and 84.16799926757812 MHz. The median was 80.50233459472656 MHz, the spread was 4.219169616699219 MHz, and the miss was 14.497665405273438 MHz. Worst MaxAE was 0.0044251087806624345 and aggregate DWMSE was 1.7056024889937295e-06. The immutable profile recorded no critical path, so no limiter is claimed. No threshold was weakened, no changed-limit rerun occurred, and no failed RTL or metrics were committed. `exp_023` and `exp_025` remain the committed Track A baseline. The full measured record is in `DEAD_ENDS.md`.

Rule B changes the disposition, not the measurement. The >=95 MHz target was an ungrounded stretch target. `exp_026` passed every hard gate and strictly dominated the committed finalist on both LUT count and median Fmax. `exp_030` reproduced that architecture with fresh verified artifacts and preserves it as the Track A finalist. It does not silently replace `exp_023` or rewrite the `exp_026` history.

## Track A finalist rescue

`exp_030` recovered the deleted `exp_026` RTL byte-for-byte and added only the independent exhaustive record artifact to the testbench. The fresh run is bit-exact to `exp_023` for 131072/131072 records. It measured 203 LUT4 plus 0 TRELLIS_COMB, 66 FFs, 0 DSPs, 0 DP16KD EBRs, and exactly 2 cycles of latency. Seed Fmax values were 79.9488296508789, 80.50233459472656, and 84.16799926757812 MHz. The median was 80.50233459472656 MHz and the spread was 4.219169616699219 MHz. Every hard gate passed. The 95.0 MHz stretch target remains unmet and does not block promotion under Rule B.

Against `exp_023` and `exp_025`, `exp_030` uses 28 fewer LUTs, 31 more FFs, and one additional latency cycle. Its median Fmax is 24.968376159667966 MHz higher. Accuracy is unchanged. The candidate dominates on area and median speed while trading higher FF count and latency. The fresh independent seed-1 audit records a 12.508000127971172 ns path from `magnitude_stage2_TRELLIS_FF_Q_8` to `y_TRELLIS_FF_Q_14`. This is seed-1 evidence only and does not establish a cross-seed limiter.

## Softmax model gate and oracle correction

`exp_027` failed the fixed one-bit `E2Softmax` model gate before RTL. The legacy MaxProbErr and MSE values remain historical evidence of the pre-RTL failure. The legacy KL values are invalid because v2 computed KL with overnormalized `q`. The length 256 KL `-0.08425042612852403` must not be used as a valid KL result. No corrected `exp_027` KL verdict is claimed.

Tools fix `4a64b44` normalizes candidate probability mass before KL, MaxProbErr, and MSE, and records raw mass. The profile SHA-256 is `3d943b71e7ff8659b5611c0950bd10d02345bf5645c49cbba5b52d61ef5e860e`. Independent verification passed 21 focused and 360 full tests. At that point the thresholds remained KL <= 0.05, MaxErr <= 0.125, and MSE <= 5e-5. No RTL was authored and the failed `exp_027` directory was removed.

`exp_028` failed the corrected two-bit model gate before RTL with fixed coefficients `(256, 205, 171, 146)`. Aggregate KL was `1.5430070644943803`, MaxErr `0.019769354474365897`, and MSE `2.168294437469054e-06`. Length 64 measured KL `0.2687133582626759`, MaxErr `0.019769354474365897`, and MSE `8.175584106776151e-06`. Length 256 measured KL `1.2742937062317043`, MaxErr `0.008081811628209697`, and MSE `6.664720201422851e-07`. All three KL gates failed while MaxErr and MSE stayed within their fixed limits. Normal rows had 13 and 122 zero codes. Attack the Premise rejected coefficient retuning because the fixed 4-bit log2-code and Q8.8 output shape cannot restore the missing probability mass. No threshold or coefficient moved. No RTL, metrics, ledger row, experiment commit, or `exp_028` directory was created. The full record is in `DEAD_ENDS.md`.

### Quantization-floor proof and KL impossibility

Rule A rounds the exact six FP64 v2 Softmax rows to unsigned Q8.8 with round-to-nearest-even and saturation, then runs the same oracle metrics. The normal length-64 and length-256 rows contain 15 and 157 zero codes. Their epsilon-clamped forward KL values are approximately `0.32231133836335857` and `2.342206142020639`. The per-length KL sums are `0.32232039274535385` and `2.342214845989374`. Exact rounded ground truth therefore cannot pass the legacy KL <= 0.05 gate. This is an oracle-math impossibility, not a candidate rejection.

The v2 research gate now uses natural-log zero-safe JSD, optional TV, MaxProbErr, and probability MSE. For `m=(p+q)/2`, JSD is `0.5*sum(p*ln(p/m)) + 0.5*sum(q*ln(q/m))` with zero terms omitted. TV is `0.5*sum(abs(p-q))`. KL remains an epsilon-clamped diagnostic with `kl_role="diagnostic_only"` and has no CLI or pass/fail gate. The standard rescue limits are JSD <= 0.08, MaxProbErr <= 0.05, and probability MSE <= 5e-5 on aggregate and each length. TV is optional and needs its own floor proof before declaration.

| Exact rounded Q8.8 scope | JSD | TV | KL diagnostic | MaxProbErr | Probability MSE | Zero codes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Length 64, three rows | 0.006578232203149939 | 0.03352699212740241 | 0.32232039274535385 | 0.0021364407674482645 | 4.5775292025393374e-07 | 78 |
| Length 256, three rows | 0.046205679082065014 | 0.13167996523872016 | 2.342214845989374 | 0.007964806111684333 | 5.949582456591366e-07 | 412 |
| Aggregate, six rows | 0.05278391128521495 | 0.16520695736612256 | 2.6645352387347274 | 0.007964806111684333 | 5.67517180578096e-07 | 490 |

Aggregate rescue headroom is `0.02721608871478505` JSD, `0.04203519388831567` MaxProbErr, and `4.9432482819421905e-05` probability MSE. Raw code mass, raw mass error, normalization factor, normalized probability sum, zero counts, JSD, TV, and diagnostic KL are recorded per row, per length, in aggregate metrics, and in diagnostics.

## Track C final model verdict

`exp_029` closed before RTL on the third and final bounded model attempt. The fixed 64-element smoke passed. The pure-integer leading-one model failed the aggregate MSE and MaxAE gates and all four vector MSE and MaxAE gates. Aggregate MSE was `0.9196355071538281`, MaxAE was `3.649162323437132`, and minimum cosine was `0.999270830734553`. Worst-vector MSE was `0.9368679889957694` and MaxAE was `3.649162323437132`.

The near-zero vector produced 38 nonzero outputs. Its first eight outputs were `[0, 8, -8, 15, -15, 0, 8, -8]` versus reference `[0, 236, -236, 472, -472, 0, 236, -236]`. The outputs preserve direction but not absolute scale. This discrepancy is consistent with an inverse-root scale error, but the measured result does not isolate the exact cause.

No threshold, LUT, formula, vector regime, or seed changed. No perturbed control ran after the base failure. No RTL, hardware metrics, ledger row, or experiment commit was created. The failed directory was removed. `exp_029` has no fourth attempt. The exact record is Q-C4 in `DEAD_ENDS.md`.

## exp_032 full-logit model pass and RTL resource miss

`exp_032` first passed the fixed two-bit model gate with coefficients `(256, 205, 171, 146)` under JSD <= 0.08, MaxProbErr <= 0.05, and probability MSE <= 5e-5 on aggregate and both lengths. The full-logit pivot then replaced lossy `ref=x0` nibble rebasing with exact signed Q8.8 logit storage and online integer summation. The full-logit model and fixed-corpus schedule passed, and the perturbed model failed the intended JSD gates. No coefficient, threshold, corpus row, number format, or seed changed.

The full-logit RTL ran once at `2026-11-29T17:43:04Z`. Fresh `diagnostics.json` has SHA-256 `57a977e2dbc671c28505bb3765e14fee5510861523f0c03b803f3571a833d4f8`, `status="fail"`, `stage="rtl"`, `failed_gates=["resources.LUT"]`, and `metrics_published=false`. The candidate measured 916 LUT4 plus 0 TRELLIS_COMB against the fixed 320-LUT limit, an excess of 596 LUTs. It measured 192 FFs, 0 DSPs, exactly 1 DP16KD, and latency 2. Accuracy, reset, II=1, schedule, collision, FF, DSP, EBR, and latency gates passed.

Seeds 1, 2, and 3 achieved `33.46832275390625`, `34.06806564331055`, and `33.52104949951172` MHz. The median was `33.52104949951172` MHz and the spread was `0.5997428894042969` MHz. No minimum Fmax gate applied. One simulation, one synthesis, and three routes ran with 60-second EDA timeouts.

The audit helper stopped on a parser defect that counted `$memrd` and `$memwr_v2` as two memories. An independent exact-profile synthesis reproduced 916 LUT4s, 192 FFs, 0 DSPs, one DP16KD, and netlist SHA-256 `c3f4d729849916b4afdcfad274720143c3eb9573b73531c49b7da35e991f5b76`. It found no `$mul`, `$div`, LUTRAM, or FF row-buffer fallback. One DP16KD solved row buffering, but the concurrent full-logit arithmetic still cost 916 LUTs. The evidence does not isolate the exact LUT limiter, so no cell-level cause is claimed.

The failed RTL, testbench, runner, audit helper, schedule helper, controls, and build directory were removed. The committed model artifacts, fresh diagnostics, and measured notes remain. No failed-RTL metrics, audit, ledger row, finalist, or experiment commit was created. Q-B6 in `DEAD_ENDS.md` is the exact failure record. `exp_032` is closed as a resource miss without retuning. The next action is a fresh synthesizer review.

## Track D trained compact verdict

`exp_031` ran the fixed Track D v2 command once on the exact `exp_030` Q6.10 tables. The profile trained the declared compact Transformer for exactly 400 Adam steps, exported 65,536 records per mode, verified 131,072 interleaved II=1 records and synchronous reset, and repeated quantized inference bitwise. The command exited 0 and the focused audit passed.

| Scope | Perplexity delta | Top-1 agreement | Final hidden cosine | Activation MaxAE |
| --- | ---: | ---: | ---: | ---: |
| Aggregate | -4.026873733575798e-06 | 1.0 | 0.999979168176651 | 0.004425108432769775 |
| GELU | 1.25126968142375e-06 | 1.0 | 0.9999892115592957 | 0.004028962925076485 |
| SiLU | -9.305017148575345e-06 | 1.0 | 0.9999691247940063 | 0.004425108432769775 |

All nine fixed gates pass. Training loss moved from `3.48294997215271` to `0.00715869665145874`. The checkpoint SHA-256 is `b940489c8c85cea3c5d7fb07520d4b5186a4c53e0396573d79e2d1bc121481c0`. The metrics SHA-256 is `318c43983d25d600782fcbbf095016bacc561938b89e4e88a9524baf9fd86b5a`. Full evidence is in `experiments/exp_031_track_d_unified_q610_trained/`.

This is one deterministic trained run on a compact synthetic next-token task with 14 targets per scope. It has no spread and is not a production benchmark. It closes the trained compact question for `exp_030`, not production-model zero-retraining viability. The ledger cosine cell stays blank because the existing schema test reserves that column for RMSNorm. Full sensitivity remains in metrics and notes.

## exp_033 fixed-checkpoint token-batch stop

`exp_033` tested the exact `exp_030` tables with the fixed `exp_031` checkpoint and no retraining. Weights seed 11 and Torch seed 33 stayed fixed. Token seed 47 ran once at `2026-11-29T18:46:33Z` and failed five of nine gates. The runner stopped before token seeds 83 and 109.

| Scope | Perplexity delta | Top-1 agreement | Final hidden cosine |
| --- | ---: | ---: | ---: |
| Aggregate | -5.68093154272708 | 0.9642857015132904 | 0.9999340176582336 |
| GELU | 0.6005781504843526 | 1.0 | 0.9999640583992004 |
| SiLU | -11.962441235938513 | 0.9285714030265808 | 0.9999039769172668 |

Exact failed gates are `aggregate.perplexity_delta`, `aggregate.top1_agreement`, `gelu.perplexity_delta`, `silu.perplexity_delta`, and `silu.top1_agreement`. All cosine gates pass. The exporter verified 65,536 records per mode, 131,072 interleaved II=1 records, synchronous reset, latency 2, and exact table equality to `exp_031` and `exp_030`.

The source checkpoint SHA-256 is `b940489c8c85cea3c5d7fb07520d4b5186a4c53e0396573d79e2d1bc121481c0`. The preserved output checkpoint SHA-256 is `538b2e0ad7295160d0be3b2124fd59f08a89e8ac4f157d85b300dee34ff2b097`. Its tensors match the source exactly and training evidence records zero optimizer steps. Diagnostics SHA-256 is `6cffc09a7b16635ae04e9aa1af08974441c5688f058b6cb4991c818a65b01b77`. No metrics, table sidecars, pass summary, ledger row, or failed RTL was published. Q-D2 in `DEAD_ENDS.md` retains the exact record.

This is one token batch from one checkpoint on one synthetic task. The batch-47 reference perplexity is 1082.7172157683, compared with 1.0071659550768004 for the original `exp_031` batch. The negative does not estimate a three-batch median or production robustness. The stretch summary is not evaluated. `exp_031` remains the single-batch trained compact pass. Any new robustness question needs a new predeclared unit and must not rerun or weaken `exp_033`.

## exp_034 no-stop token-batch census

`exp_034` kept the `exp_030` RTL, `exp_031` checkpoint, weights seed 11, and Torch seed 33 fixed. It ran token seeds 83 and 109 once each with zero training. Batch 83 failed three gates and the runner still attempted batch 109. Batch 109 failed the same three gates. The independent audit passed with two verified batches and complete census evidence.

| Batch | Scope | Perplexity delta | Top-1 agreement | Final hidden cosine |
| --- | --- | ---: | ---: | ---: |
| 83 | Aggregate | 3.9746761932809704 | 1.0 | 0.9999665915966034 |
| 83 | GELU | 2.3421877249847967 | 1.0 | 0.9999836683273315 |
| 83 | SiLU | 5.607164661577144 | 1.0 | 0.9999495148658752 |
| 109 | Aggregate | -10.735566770344121 | 1.0 | 0.9999667108058929 |
| 109 | GELU | 0.40143758180511213 | 1.0 | 0.9999794363975525 |
| 109 | SiLU | -21.872571122493355 | 1.0 | 0.9999539852142334 |

Exact failed gates in both batches are `aggregate.perplexity_delta`, `gelu.perplexity_delta`, and `silu.perplexity_delta`. All top-1 and cosine gates pass. Neither batch published metrics or table sidecars. Diagnostics and output checkpoints remain preserved.

Both batches verified 65,536 records per mode, 131,072 interleaved II=1 records, synchronous reset, latency 2, exact table hashes, zero optimizer steps, and repeated-inference identity. Batch 83 diagnostics SHA-256 is `dbdf47e325b1e69fda3d7c9e66ac2cf9f14e6f4d783e029dce7912a592faa27f`. Batch 109 diagnostics SHA-256 is `073d60ece0a77dc956f88a6caa67b73814a35880ca2b3d098f21276a11dc302b`.

Across batches 47, 83, and 109, 11 of 27 fixed sensitivity gates fail. All nine perplexity gates fail, two top-1 gates fail, and all nine cosine gates pass. No robustness pass, pass summary, ledger row, or production claim exists. The census does not estimate initialization variance or production behavior. The next action remains the fresh synthesizer review of `exp_032`.

## Budget and open gates

The v2 suite budget is `<900` total LUT4 + TRELLIS_COMB, 0 DSPs, `<=2` DP16KD EBRs, and II=1. Track A allocates `<=245` LUTs, 0 DSPs, and 0 EBRs. Track B allocates `<=320` LUTs, 0 DSPs, and `<=1` EBR. Track C allocates `<=340` LUTs, 0 DSPs, and `<=1` EBR. This is budget arithmetic, not a measured integrated total.

The measured Track A finalist is `exp_030` at 203 LUTs. Therefore `203 + 320 + 340 = 863`, leaving 37 LUTs under `<900`. If Track A regrows to its 245-LUT allocation, shared control must remove at least 6 LUTs from the nominal 905-LUT sum. EBR evidence is the final Yosys `DP16KD` count. `exp_030` has 0 EBRs.

Track B has no committed finalist. Its one-bit and two-bit model premises failed before RTL under the legacy KL gate and remain historical evidence. `exp_027` has invalid legacy KL values under the corrected normalization contract and no corrected KL verdict. `exp_028` failed aggregate and both per-length KL gates under the corrected contract, but Rule A now proves that exact Q8.8 rounding also fails those KL gates. The old KL verdicts therefore cannot justify deletion or coefficient retuning. `exp_032` passed the fixed two-bit JSD model gate and the full-logit model gate, then failed the fixed 320-LUT RTL gate at 916 LUTs. The failed RTL has no finalist, ledger row, metrics, audit, or experiment commit. A fresh synthesizer review is the next action, with no failed-RTL retuning. `exp_017` is an uncommitted near-miss at 502 LUTs, 199 FFs, 0 DSPs, II=1, and `39.37628173828125` MHz on seed 1. No candidate RTL or metrics were committed. Its dual-unit shape is not a finalist under the new 320-LUT Track B allocation. The retired `<500` total-suite cap is not the reason for rejection.

Track C has no committed finalist. `exp_016` and `exp_018` failed accuracy. `exp_019` passed vector accuracy and II=1 but used 8191 LUTs and 11 DSPs. Exact products and unrolled division and root remain rejected premises. `exp_029` closed its model-first LOD rescue before RTL after aggregate and all four vector MSE/MaxAE gates failed. Its preserved cosine did not establish absolute accuracy, and no fourth attempt is allowed.

Track D has one committed trained compact pass in `exp_031`. The single untrained random-weight probe in `exp_024` failed its predeclared cosine gate in aggregate, GELU, and SiLU scopes. Its negative result remains closed and is not a trained-model sensitivity verdict. The `exp_033` fixed-checkpoint sweep stopped on token batch 47 after aggregate, GELU, and SiLU perplexity gates plus aggregate and SiLU top-1 gates failed. All cosine gates passed. `exp_034` then measured token batches 83 and 109 once each without stopping. Both failed all three perplexity gates and passed all top-1 and cosine gates. No three-batch robustness pass exists. The v2 path uses a deterministic compact Transformer trained for 400 Adam steps by default, or an already-local pretrained Torch/HuggingFace GPT-2 checkpoint with `--training-steps 0`. Research gates are fixed at `abs(perplexity_delta) <= 0.15`, `top1_agreement >= 0.98`, and `final_hidden_state_cosine_similarity >= 0.995` for aggregate, GELU, and SiLU scopes. Failures retain diagnostics and the checkpoint but publish no metrics, table sidecars, failed RTL, or ledger row.

The complete suite has no measured LUT total, no suite-wide 0-DSP proof, and no suite-wide timing sweep. The 0-DSP, 0-EBR, and II=1 evidence for `exp_030` applies to Track A only.

## Ranked next questions

The untrained fixed-probe question is answered negative. `exp_024` missed its predeclared cosine gate in all three scopes without publishing metrics or sidecars. It does not answer the trained or pretrained Track D v2 question. The trained compact question for `exp_030` is answered positive by `exp_031` on one deterministic synthetic run. The fixed-checkpoint token-batch question is answered negative across all three measured batches by `exp_033` and `exp_034`. No robustness pass exists. Production-model sensitivity remains open. The unchanged unified Q6.10 timing question is answered by `exp_025`. The registered ROM-output Pareto question is answered positive by `exp_030`, which passes every hard gate and becomes the Track A finalist under Rule B. The one-bit model-first Softmax question is answered negative by `exp_027` before RTL under an invalid legacy KL diagnostic. The two-bit model-first Softmax question is answered negative by `exp_028` before RTL only under the now-discredited epsilon-KL gate. The fixed two-bit JSD model question is answered positive by `exp_032`, but its full-logit RTL resource question is answered negative at 916 LUTs against 320. The model-first LOD RMSNorm question is answered negative by `exp_029` before RTL on absolute MSE/MaxAE despite preserved cosine. Track B needs a fresh synthesizer review before any new RTL premise. Track C remains unresolved. The remaining rotation starts at that review.

1. What does a fresh synthesizer review show about the full-logit `exp_032` resource miss, and what new premise should be predeclared before any future RTL? Start with the committed full-logit model, schedule evidence, and Q-B6 diagnostics. Require cell-level or hierarchy-level evidence before naming a LUT limiter. Do not restore or retune the failed RTL, rerun the failed measurement, or move the 320-LUT limit.

2. Does the integrated A, B, and C suite fit below 900 LUTs with shared control and I/O? Synthesize the real top level only after Tracks B and C have passing candidates. Report total `LUT4 + TRELLIS_COMB`, total DP16KD, total DSPs, reset behavior, II=1, and a three-seed timing sweep. The current 203-LUT Track A allocation is not a suite total.

3. Can winning Track A/B/C tables meet the fixed Track D v2 sensitivity gates on a trained or already-local pretrained model? `exp_031` passes for Track A on the deterministic compact model. `exp_033` and `exp_034` show that the same checkpoint and tables fail perplexity gates on all three measured token batches, so no token-batch robustness pass exists. Keep that boundary. Use `track_d_activation_v2.py` for later tracks, retain its checkpoint and diagnostics on every measured failure, and make a research claim only from a fresh passing `metrics.json`. Identity fixtures and tiny training overrides marked `research_use=false` remain plumbing controls.

## Closed timing question

`exp_025` routed the byte-identical `exp_023` RTL and testbench at 100.0 MHz with seeds 1, 2, and 3. Seed 1 achieved `55.7196159362793` MHz, seed 2 achieved `55.533958435058594` MHz, and seed 3 achieved `55.196773529052734` MHz. The median is `55.533958435058594` MHz and the spread is `0.5228424072265625` MHz. One simulation and one netlist served all three routes. No `--min-fmax` predicate was declared. The fresh profile records no critical path, so the audit does not name the ROM/interpolation datapath as the timing limiter.

`exp_030` closes the registered-ROM finalist timing question. Seeds 1, 2, and 3 achieved `79.9488296508789`, `80.50233459472656`, and `84.16799926757812` MHz. The median is `80.50233459472656` MHz and the spread is `4.219169616699219` MHz. One simulation and one netlist served all three routes. No `--min-fmax` predicate was declared. The independent seed-1 audit supplies fresh path evidence, but no cross-seed limiter is claimed. The 95.0 MHz stretch target remains unmet under Rule B.
