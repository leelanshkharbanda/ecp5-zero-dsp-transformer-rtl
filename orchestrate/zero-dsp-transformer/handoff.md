# Research handoff

Date: 2026-11-30
Branch: `research`
HEAD at checkpoint: `<closeout SHA placeholder>`
Track A finalist commit: `98f2d47`
Track D trained compact commit: `3a5c7c4`

## Verified frontier

- `exp_030_unified_gelu_silu_q610_pipelined_rescue` is the Track A finalist under Rule B.
- Measured result: 203 LUT4 plus 0 TRELLIS_COMB, 66 FFs, 0 DSPs, 0 DP16KD EBRs, 2-cycle profile latency, II=1, synchronous active-low reset, and bit-exact 131072/131072 comparison with `exp_023`.
- Seed 1 achieves 79.9488296508789 MHz, seed 2 achieves 80.50233459472656 MHz, and seed 3 achieves 84.16799926757812 MHz. The median is 80.50233459472656 MHz and the spread is 4.219169616699219 MHz.
- Every hard gate passes. The 95.0 MHz target is a stretch target and remains unmet. Rule B preserves the candidate because it dominates `exp_023` and `exp_025` on LUT count and median Fmax while trading 31 more FFs and one more latency cycle.
- Worst active MaxAE is 0.0044251087806624345. Aggregate active DWMSE is 1.7056024889937295e-06. Accuracy is unchanged from `exp_023`.
- The recovered `exp_026` RTL is byte-identical to the deleted candidate and has SHA-256 `2f6831c903f3e9de9a9a0e617b3787cccf5ab44693a06d237153baa17af227f7`. The independent record artifact proves zero mismatches against the `exp_023` packed-output SHA-256 `79a5e0782e7628e4f286b301acee6ec428417798ed0faf22e10923850b155f8c`.
- The immutable profile SHA-256 is `3dee8669336ba3f8b96544f1d90f7583511a9962927cfe9f8d34efb78c772f49`. One simulation and one synthesis served all three routes. The independent audit reproduces seed 1 and finds no pre-mapping `$mul` or `$div`, no `MULT18X18D`, and no `DP16KD`.
- The independent seed-1 audit records a 12.508000127971172 ns path from `magnitude_stage2_TRELLIS_FF_Q_8` to `y_TRELLIS_FF_Q_14`. This is seed-1 evidence only. No cross-seed limiter is claimed.
- `exp_023_unified_gelu_silu_q610` remains the committed one-cycle baseline at 231 LUTs and 35 FFs. `exp_025_unified_gelu_silu_q610_timing_audit` remains its unchanged three-seed audit at 55.533958435058594 MHz median and 0.5228424072265625 MHz spread.
- `exp_026` remains a historical negative stretch-target record in `DEAD_ENDS.md`. `exp_030` changes its disposition under Rule B without rewriting that history.
- `exp_027` failed the fixed one-bit `E2Softmax` model gate before RTL. The legacy MaxProbErr and MSE values remain historical evidence of the pre-RTL failure. The legacy KL values are invalid because v2 computed KL with overnormalized `q`. The length 256 KL `-0.08425042612852403` must not be used as a valid KL result. No corrected `exp_027` KL verdict is claimed.
- Tools fix `4a64b44` normalizes candidate probability mass before KL, MaxProbErr, and MSE, and records raw mass. The corrected profile SHA-256 is `3d943b71e7ff8659b5611c0950bd10d02345bf5645c49cbba5b52d61ef5e860e`. Independent verification passed 21 focused and 360 full tests. At that point the thresholds remained KL <= 0.05, MaxErr <= 0.125, and MSE <= 5e-5. No RTL was authored and the failed `exp_027` directory was removed.
- The later quantization-floor proof rejects the epsilon-KL gate because exact rounded Q8.8 ground truth also fails it. The current rescue contract uses zero-safe JSD <= 0.08, MaxProbErr <= 0.05, and probability MSE <= 5e-5 on aggregate and both lengths. KL is diagnostic only. TV needs its own exact-floor proof before declaration.
- `exp_028` failed the corrected two-bit `E2Softmax` model gate before RTL with fixed coefficients `(256, 205, 171, 146)`. Aggregate KL was `1.5430070644943803`, MaxErr `0.019769354474365897`, and MSE `2.168294437469054e-06`. Length 64 measured KL `0.2687133582626759`, MaxErr `0.019769354474365897`, and MSE `8.175584106776151e-06`. Length 256 measured KL `1.2742937062317043`, MaxErr `0.008081811628209697`, and MSE `6.664720201422851e-07`. Normal rows had 13 and 122 zero codes. Attack the Premise rejects coefficient retuning because the fixed 4-bit log2-code and Q8.8 output shape cannot restore the missing probability mass. No threshold or coefficient moved. No RTL, metrics, ledger row, experiment commit, or `exp_028` directory was created.
- The separate Q6.10 cores are `exp_022` GELU at 123 LUTs and `exp_021` SiLU at 151 LUTs.
- The unified core beats their 274-LUT sum and the 292-LUT hierarchy-preserved mux control.
- The legacy Track D oracle is verified in tools commit `593a816`. It proves table export, deterministic compact-probe inference, threshold evaluation, and negative controls, not a downstream pass. The trained Track D v2 oracle is verified in `24da9a8`.
- `exp_024` ran once on the fixed compact probe. Aggregate, GELU, and SiLU each missed the predeclared `cosine >= 0.9999` gate. The profile exited 1 and published no metrics or table sidecars. No threshold was weakened, no measurement was rerun, and no failed RTL or metrics were committed. That untrained negative result remains closed.
- `exp_031_track_d_unified_q610_trained` passes the trained Track D v2 gates on the exact `exp_030` tables. One deterministic compact Transformer trained for exactly 400 Adam steps. Aggregate perplexity delta is `-4.026873733575798e-06`, top-1 agreement is `1.0`, and final hidden cosine is `0.999979168176651`. GELU values are `1.25126968142375e-06`, `1.0`, and `0.9999892115592957`. SiLU values are `-9.305017148575345e-06`, `1.0`, and `0.9999691247940063`. All nine gates pass.
- The `exp_031` profile exited 0 and the focused audit passed. It verified 65,536 records per mode, 131,072 interleaved II=1 records, reset, fixed config and seeds, deterministic repeated inference, checkpoint contents, table/source/profile hashes, and cleanup. Checkpoint SHA-256 is `b940489c8c85cea3c5d7fb07520d4b5186a4c53e0396573d79e2d1bc121481c0`. Metrics SHA-256 is `318c43983d25d600782fcbbf095016bacc561938b89e4e88a9524baf9fd86b5a`.
- The `exp_031` claim is limited to one deterministic compact synthetic task with 14 targets per scope. It has no spread and is not a production benchmark. Production-model sensitivity remains open.
- `exp_033_track_d_unified_q610_token_sweep` kept the `exp_031` checkpoint, weights seed 11, and Torch seed 33 fixed, then ran token seed 47 once with zero training. Aggregate perplexity delta is `-5.68093154272708`, top-1 agreement is `0.9642857015132904`, and cosine is `0.9999340176582336`. GELU values are `0.6005781504843526`, `1.0`, and `0.9999640583992004`. SiLU values are `-11.962441235938513`, `0.9285714030265808`, and `0.9999039769172668`. Five of nine gates fail. All cosine gates pass.
- The `exp_033` stop rule prevented token seeds 83 and 109. No three-batch median, stretch verdict, metrics, table sidecars, ledger row, or failed RTL exists. Diagnostics SHA-256 is `6cffc09a7b16635ae04e9aa1af08974441c5688f058b6cb4991c818a65b01b77`. The preserved output checkpoint SHA-256 is `538b2e0ad7295160d0be3b2124fd59f08a89e8ac4f157d85b300dee34ff2b097`, with tensors identical to the fixed source. Q-D2 in `DEAD_ENDS.md` is the exact record.
- `exp_034_track_d_batch_census` ran token seeds 83 and 109 once each on the fixed `exp_030` RTL and `exp_031` checkpoint with zero training. Batch 83 aggregate perplexity delta is `3.9746761932809704`, top-1 agreement is `1.0`, and cosine is `0.9999665915966034`. Batch 109 values are `-10.735566770344121`, `1.0`, and `0.9999667108058929`. Each batch failed exactly the aggregate, GELU, and SiLU perplexity gates. All top-1 and cosine gates passed.
- The `exp_034` audit passed with two verified batches and complete census evidence. Both batches retained 65,536 records per mode, 131,072 interleaved II=1 records, synchronous reset, latency 2, exact table hashes, zero optimizer steps, and repeated-inference identity. Batch 83 diagnostics SHA-256 is `dbdf47e325b1e69fda3d7c9e66ac2cf9f14e6f4d783e029dce7912a592faa27f`. Batch 109 diagnostics SHA-256 is `073d60ece0a77dc956f88a6caa67b73814a35880ca2b3d098f21276a11dc302b`. No metrics, pass summary, ledger row, or production claim exists.
- Across batches 47, 83, and 109, 11 of 27 fixed sensitivity gates fail. All nine perplexity gates fail, two top-1 gates fail, and all nine cosine gates pass. No three-batch robustness pass exists. Do not rerun any of these batches.
- `exp_032_e2softmax_2bit_jsd_rescue` passed the fixed two-bit JSD model gate with coefficients `(256, 205, 171, 146)`. The full-logit pivot replaced clipped nibble rebasing with exact signed Q8.8 logit storage and online integer summation. The full-logit model and fixed-corpus schedule passed, and the perturbed model failed the intended JSD gates. The model artifacts remain committed at `3f3958b` and `10a976a`.
- The full-logit RTL ran once at `2026-11-29T17:43:04Z` and failed only `resources.LUT`. Fresh `diagnostics.json` has SHA-256 `57a977e2dbc671c28505bb3765e14fee5510861523f0c03b803f3571a833d4f8`, `status="fail"`, `stage="rtl"`, and `metrics_published=false`.
- The failed RTL measured 916 LUT4 plus 0 TRELLIS_COMB against the fixed 320-LUT limit, an excess of 596 LUTs. It measured 192 FFs, 0 DSPs, exactly 1 DP16KD, and latency 2. Accuracy, reset, II=1, schedule, collision, FF, DSP, EBR, and latency gates passed.
- Seeds 1, 2, and 3 achieved `33.46832275390625`, `34.06806564331055`, and `33.52104949951172` MHz. The median was `33.52104949951172` MHz and the spread was `0.5997428894042969` MHz. No minimum Fmax gate applied. One simulation, one synthesis, and three routes ran with 60-second EDA timeouts.
- The audit helper stopped on a parser defect that counted `$memrd` and `$memwr_v2` as two memories. An independent exact-profile synthesis reproduced 916 LUT4s, 192 FFs, 0 DSPs, one DP16KD, and netlist SHA-256 `c3f4d729849916b4afdcfad274720143c3eb9573b73531c49b7da35e991f5b76`. It found no `$mul`, `$div`, LUTRAM, or FF row-buffer fallback.
- One DP16KD solved row buffering, but the concurrent full-logit arithmetic still cost 916 LUTs. The evidence does not isolate the exact LUT limiter, so no cell-level cause is claimed.
- The failed RTL, testbench, runner, audit helper, schedule helper, controls, and build directory were removed. The committed model artifacts, fresh diagnostics, and measured notes remain. No failed-RTL metrics, audit, ledger row, finalist, or experiment commit was created. Q-B6 in `DEAD_ENDS.md` is the exact record. `exp_032` is closed without retuning.
- Track B has no committed finalist. The one-bit `exp_027` and two-bit `exp_028` model premises failed before RTL under the legacy KL gate and remain historical evidence. The exact-floor proof now rules out that KL gate. `exp_032` passed the JSD model gates but its full-logit RTL missed the LUT allocation. The dual-unit Softmax near-miss was 502 LUTs and remains uncommitted. Do not retune Softmax coefficients or restore the failed RTL.
- `exp_013` remains a committed unified Q8.8 resource result, not an ML-safe finalist. Its worst MaxAE is `0.02754041421009347`.
- Track C has no committed finalist. `exp_016` and `exp_018` failed accuracy. Exact-bit `exp_019` reached 8191 LUTs and 11 DSPs and is rejected. `exp_029` closed its model-first LOD rescue before RTL on the third and final bounded attempt.
- The fixed `exp_029` 64-element smoke passed. The pure-integer leading-one model failed aggregate and all four vector MSE/MaxAE gates. Aggregate MSE was `0.9196355071538281`, MaxAE was `3.649162323437132`, and minimum cosine was `0.999270830734553`. Worst-vector MSE was `0.9368679889957694` and MaxAE was `3.649162323437132`.
- The `exp_029` near-zero vector produced 38 nonzero outputs. Its first eight outputs were `[0, 8, -8, 15, -15, 0, 8, -8]` versus reference `[0, 236, -236, 472, -472, 0, 236, -236]`. The discrepancy is consistent with an inverse-root scale error, but the measured outputs do not isolate the exact cause.
- No `exp_029` threshold, LUT, formula, vector regime, or seed changed. No perturbed control ran after the base failure. No RTL, hardware metrics, ledger row, or experiment commit was created. The failed directory was removed. Q-C4 in `DEAD_ENDS.md` is the exact record. No fourth attempt is allowed.

## Available harness

- Legacy oracle: `tools/measure_hw.py`, SHA-256 `28d81d5b3c3fc6d38bcd7b995fadb3659b4643544d7df9b80c4308a10409e812`.
- Q6.10 single-input profile: `tools/profiles/q610_single.py`.
- Q6.10 unified profile: `tools/profiles/multi_mode_q610.py`.
- Q6.10 unified multi-seed profile: `tools/profiles/multi_mode_q610_stream.py`, SHA-256 `3dee8669336ba3f8b96544f1d90f7583511a9962927cfe9f8d34efb78c772f49`, verified in `a44cb5a` and used by `exp_030`.
- Track A finalist artifacts: `experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/metrics.json`, `audit.json`, `bit_exact.json`, `model_control.json`, and `controls/negative_controls.json`.
- EBR-aware streaming v2 profiles: `tools/profiles/streaming_softmax_v2.py` and `tools/profiles/streaming_rmsnorm_v2.py`, verified in `664022f`. The Softmax v2 normalization correction is in `4a64b44`, with profile SHA-256 `3d943b71e7ff8659b5611c0950bd10d02345bf5645c49cbba5b52d61ef5e860e` and 21 focused plus 360 full tests passing. The current model gate uses zero-safe JSD, optional TV, MaxProbErr, and probability MSE after the exact-floor proof.
- Legacy Track D sensitivity profile: `tools/profiles/track_d_activation.py`, verified in `593a816`.
- Trained Track D v2 sensitivity profile: `tools/profiles/track_d_activation_v2.py`, SHA-256 `861c9180f33ae86c9e2ff124729e0cb37062b4360be4c39b3b9f06d6f6edfd2c`, verified in `24da9a8` and used by `exp_031`.
- Track D trained compact evidence: `experiments/exp_031_track_d_unified_q610_trained/metrics.json`, `diagnostics.json`, `metrics.checkpoint.pt`, `metrics.gelu.i2`, `metrics.silu.i2`, `audit.json`, `notes.md`, `run.sh`, and `audit.py`.
- Track D token-batch failure evidence: `experiments/exp_033_track_d_unified_q610_token_sweep/batch_47/diagnostics.json`, `metrics.checkpoint.pt`, and the experiment `audit.json`, `notes.md`, `run.sh`, and `audit.py`. No pass summary or later-batch artifact exists.
- Track D no-stop census evidence: `experiments/exp_034_track_d_batch_census/batch_83/diagnostics.json`, `batch_83/metrics.checkpoint.pt`, `batch_83/run.log`, `batch_109/diagnostics.json`, `batch_109/metrics.checkpoint.pt`, `batch_109/run.log`, `execution.json`, `audit.json`, `census.json`, `notes.md`, `run.sh`, and `audit.py`. No metrics, pass summary, or ledger row exists.
- Track B model evidence: `experiments/exp_032_e2softmax_2bit_jsd_rescue/full_logit_model.py`, `full_logit_model_check.json`, `full_logit_perturbed.py`, `full_logit_perturbed_check.json`, and `full_logit_schedule_check.json`.
- Track B failure evidence: `experiments/exp_032_e2softmax_2bit_jsd_rescue/diagnostics.json` and `notes.md`, plus Q-B6 in `DEAD_ENDS.md`. No failed RTL, testbench, runner, audit helper, metrics, or controls remain in the repository.
- Q8.8 streaming and multi-mode profiles: `tools/profiles/q88_single_stream.py`, `tools/profiles/multi_mode_16b.py`.
- Streaming profiles: `tools/profiles/streaming_softmax.py`, `tools/profiles/streaming_rmsnorm.py`.
- Ledger SHA stamper: `tools/stamp_ledger.py`.
- Local CPU PyTorch environment: `.tools/track-d-venv`.
- Verified environment: Python 3.14.6, Torch 2.15.0, NumPy 2.5.4, SciPy 1.18.1, CUDA unavailable.

## Next run

Campaign status is stopped at the verified frontier. The fresh synthesizer review found no remaining non-repetitive premise. This is a campaign stop, not a production rejection. The checkpoint commit replaces the HEAD placeholder above with the real closeout SHA.

The measured Track A frontier is [`exp_030` metrics](../../experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/metrics.json). It has 203 LUT4 plus 0 TRELLIS_COMB, 66 FFs, 0 DSPs, 0 DP16KD EBRs, latency 2, II=1, synchronous active-low reset, and a three-seed median of 80.50233459472656 MHz with 4.219169616699219 MHz spread. [`exp_031` metrics](../../experiments/exp_031_track_d_unified_q610_trained/metrics.json) preserves one deterministic trained compact pass. The [`three-batch census`](../../experiments/exp_034_track_d_batch_census/census.json) records 11 failed gates out of 27. All nine perplexity gates fail, two top-1 gates fail, and all nine cosine gates pass. No robustness pass exists.

Track B has no finalist. [`exp_032` diagnostics](../../experiments/exp_032_e2softmax_2bit_jsd_rescue/diagnostics.json) records passing accuracy, II=1, reset, and latency evidence with 0 DSPs and one inferred DP16KD, but 916 LUTs fail the fixed 320-LUT limit. Track C has no finalist. `exp_029` closed after three model attempts. No integrated A/B/C suite exists.

Reopen Track D only when a human supplies a local pretrained GPT-2 checkpoint plus a fixed evaluation corpus and authorizes a new predeclared Track D unit. Do not rerun token seeds 47, 83, or 109. Do not retune Softmax coefficients, restore failed RTL, or start a fourth RMSNorm attempt. Integration still requires passing Track B and Track C finalists.

Resolving evidence:

- [Track A measured frontier and independent audit](../../experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/metrics.json) and [`audit.json`](../../experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/audit.json).
- [Trained compact Track D pass](../../experiments/exp_031_track_d_unified_q610_trained/metrics.json) and [`audit.json`](../../experiments/exp_031_track_d_unified_q610_trained/audit.json).
- [Batch 47 sensitivity failure](../../experiments/exp_033_track_d_unified_q610_token_sweep/batch_47/diagnostics.json) and [`exp_033` audit](../../experiments/exp_033_track_d_unified_q610_token_sweep/audit.json).
- [Complete three-batch census](../../experiments/exp_034_track_d_batch_census/census.json), [`audit.json`](../../experiments/exp_034_track_d_batch_census/audit.json), [batch 83 diagnostics](../../experiments/exp_034_track_d_batch_census/batch_83/diagnostics.json), and [batch 109 diagnostics](../../experiments/exp_034_track_d_batch_census/batch_109/diagnostics.json).
- [Track B resource failure](../../experiments/exp_032_e2softmax_2bit_jsd_rescue/diagnostics.json), [full-logit model check](../../experiments/exp_032_e2softmax_2bit_jsd_rescue/full_logit_model_check.json), and [fixed-corpus schedule check](../../experiments/exp_032_e2softmax_2bit_jsd_rescue/full_logit_schedule_check.json).
- [Track B Q-B6 record](../../DEAD_ENDS.md#q-b6-exp_032-full-logit-two-bit-e2softmax-rtl-resource-failure), [Track C Q-C4 record](../../DEAD_ENDS.md#q-c4-exp_029-final-pure-integer-leading-one-model-accuracy-failure), and [Track D Q-D2 record](../../DEAD_ENDS.md#q-d2-exp_033-fixed-checkpoint-token-batch-47-sensitivity-failure).

## Standing constraints

- Main context stays thin. No main-thread Verilog authoring or raw EDA log reading.
- Every subagent returns only its requested five-line or three-line summary.
- Use synchronous active-low `rst_n` clearing `valid_out` and back-to-back II=1 evidence.
- Every measured number comes from a fresh verified oracle artifact.
- Use at most three debugging attempts per experiment. Attack the premise after shared failures.
- Keep the max-3 operator/format rotation.
- The user requires poteto-mode on every run. The Skill tool cannot activate it, so read `/Users/leelanshkharbanda/.qoder/skills/poteto-mode/SKILL.md` directly.
