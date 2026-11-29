# Insights

## Evidence boundary

This synthesis covers the nine committed experiments since the prior review. They are `exp_010`, `exp_011`, `exp_013`, `exp_021`, `exp_022`, `exp_023`, `exp_025`, `exp_030`, and `exp_031`. After `exp_031`, the ledger contains 19 passing experiments. Every passing-experiment number below comes from the linked `metrics.json` or `audit.json`. Rejected-candidate numbers come from `DEAD_ENDS.md` or preserved failure diagnostics and are labeled uncommitted. The later `exp_033` and `exp_034` Track D failures remain preserved diagnostics and have no ledger rows.

LUT means final mapped `LUT4 + TRELLIS_COMB`. Active MSE and DWMSE use the inclusive `[-8, +8]` range. DWMSE uses Gaussian sigma 1.5. Q8.8 and Q6.10 results use different scales and oracle contracts, so their error values do not form a direct format ranking.

## Verified activation evidence

| Experiment | Operation | LUT | FF | DSP | II | Latency cycles | Fmax MHz |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [`exp_010`](experiments/exp_010_gelu_q88_timing_audit/metrics.json) | GELU Q8.8 audit | 80 | 34 | 0 | 1 | 1 | 50.976192474365234 median, 1.2273292541503906 spread, seeds 1, 2, and 3 |
| [`exp_011`](experiments/exp_011_silu_q88_timing_audit/metrics.json) | SiLU Q8.8 audit | 112 | 34 | 0 | 1 | 1 | 49.62779235839844 median, 1.38580322265625 spread, seeds 1, 2, and 3 |
| [`exp_013`](experiments/exp_013_unified_gelu_silu_q88/metrics.json) | Unified GELU and SiLU Q8.8 | 162 | 35 | 0 | 1 | 1 | 49.72650146484375, seed 1 only |
| [`exp_021`](experiments/exp_021_silu_q610_rom_interp/metrics.json) | SiLU Q6.10 | 151 | 34 | 0 | 1 | 1 | 57.09392166137695, seed 1 only |
| [`exp_022`](experiments/exp_022_gelu_q610_rom_interp/metrics.json) | GELU Q6.10 | 123 | 34 | 0 | 1 | 1 | 60.7459602355957, seed 1 only |
| [`exp_023`](experiments/exp_023_unified_gelu_silu_q610/metrics.json) | Unified GELU and SiLU Q6.10 | 231 | 35 | 0 | 1 | 1 | 55.7196159362793, seed 1 only |
| [`exp_025`](experiments/exp_025_unified_gelu_silu_q610_timing_audit/metrics.json) | Unchanged unified GELU and SiLU Q6.10 timing audit | 231 | 35 | 0 | 1 | 1 | 55.533958435058594 median, 0.5228424072265625 spread, seeds 1, 2, and 3 |
| [`exp_030`](experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/metrics.json) | Registered-ROM unified GELU and SiLU Q6.10 rescue | 203 | 66 | 0 | 1 | 2 | 80.50233459472656 median, 4.219169616699219 spread, seeds 1, 2, and 3 |

All eight runs used a 100.0 MHz nextpnr constraint. A constraint is not an achieved frequency. `exp_010`, `exp_011`, `exp_025`, and `exp_030` have three-seed timing evidence. The other four values have no spread and do not support a finalist speed claim.

| Experiment | Scope | Active MSE | Full MSE | Active MaxAE | Active DWMSE |
| --- | --- | --- | --- | --- | --- |
| `exp_010` | GELU Q8.8 | 4.6883068405997194e-05 | 2.9309071542262345e-06 | 0.024675350701685 | 0.00012650115821159766 |
| `exp_011` | SiLU Q8.8 | 8.594727284559059e-05 | 5.404762947379886e-06 | 0.02754041421009347 | 9.616062486562985e-05 |
| `exp_013` | Aggregate | 6.340566563947754e-05 | 3.979695067756521e-06 | 0.02754041421009347 | 0.00010153815827352733 |
| `exp_021` | SiLU Q6.10 | 1.173643018944515e-06 | 4.207454387702731e-07 | 0.0044251087806624345 | 2.031681253174662e-06 |
| `exp_022` | GELU Q6.10 | 5.643250445141283e-07 | 1.41089872045349e-07 | 0.004028964062792 | 1.4614000705802626e-06 |
| `exp_023` | Aggregate | 8.555946819951857e-07 | 2.7757011366901384e-07 | 0.0044251087806624345 | 1.7056024889937295e-06 |
| `exp_025` | Aggregate, unchanged RTL | 8.555946819951857e-07 | 2.7757011366901384e-07 | 0.0044251087806624345 | 1.7056024889937295e-06 |
| `exp_030` | Aggregate, bit-exact registered-ROM rescue | 8.555946819951857e-07 | 2.7757011366901384e-07 | 0.0044251087806624345 | 1.7056024889937295e-06 |

The unified Q8.8 core reports GELU active MSE `4.126178364111407e-05`, full MSE `2.579491082422552e-06`, MaxAE `0.021581331778909973`, and DWMSE `0.00010715101511810245`. It reports SiLU active MSE `8.554954763784106e-05`, full MSE `5.37989905309049e-06`, MaxAE `0.02754041421009347`, and DWMSE `9.592530142895222e-05`.

The unified Q6.10 core reports the following per-mode results.

| Mode | Active MSE | Full MSE | Active MaxAE | Active DWMSE |
| --- | --- | --- | --- | --- |
| GELU | 5.375463450458566e-07 | 1.3439478856775452e-07 | 0.004028964062792 | 1.3795237248127967e-06 |
| SiLU | 1.173643018944515e-06 | 4.207454387702731e-07 | 0.0044251087806624345 | 2.031681253174662e-06 |

## What the nine experiments establish

The Q8.8 audits prove synchronous reset and back-to-back II=1 behavior for the existing GELU and SiLU datapaths. `exp_010` verifies all 65,536 inputs in accuracy and streaming phases. `exp_011` does the same. Their MaxAE values remain above 0.005, so reset and streaming compliance do not close the ML-safe accuracy gap. The one-LUT changes relative to `exp_008` and `exp_009` are not attributed to reset because the runs do not isolate mapped block contributions.

`exp_013` closes the Q8.8 sharing question. One mode-selected core uses 162 LUTs and 35 FFs. The hierarchy-preserved mux of separate audited cores uses 212 LUTs and 70 FFs. The shared core is smaller on both counted resources. Its worst MaxAE remains `0.02754041421009347`, so it is a resource result rather than an ML-safe finalist.

The uniform-grid ROM premise replaces the rejected nonuniform correction decode. Under the same Q6.10 oracle, `exp_021` uses 151 LUTs versus the rejected `exp_020` result of 318 LUTs. That is a measured 167-LUT reduction. `exp_022` ports the premise to GELU and uses 123 LUTs with exact ReLU tails from magnitude 4. Both standalone cores pass exhaustive accuracy, synchronous reset, and contiguous II=1 checks with 0 DSPs.

`exp_023` is the verified one-cycle Track A baseline. It shares sign folding, grid decode, ROM reads, interpolation, rounding, sign reconstruction, tail selection, and output registers. Runtime mode selects ROM contents and the tail threshold. The core uses 231 LUTs, which is 43 LUTs below the 274-LUT standalone sum and 61 LUTs below the hierarchy-preserved 292-LUT mux control. It verifies 65,536 inputs per mode and a 131,072-record interleaved II=1 stream. Worst MaxAE is `0.0044251087806624345`.

`exp_030` is the verified Track A finalist under Rule B. It preserves the deleted `exp_026` RTL byte-for-byte and is bit-exact to `exp_023` for 131072/131072 records. The core uses 203 LUTs, 66 FFs, 0 DSPs, 0 EBRs, and exactly 2 cycles of latency. Seed Fmax values are `79.9488296508789`, `80.50233459472656`, and `84.16799926757812` MHz. The median is `80.50233459472656` MHz and the spread is `4.219169616699219` MHz. Worst MaxAE remains `0.0044251087806624345`. The 95.0 MHz stretch target is unmet and does not block promotion.

Against `exp_023` and `exp_025`, `exp_030` uses 28 fewer LUTs, 31 more FFs, and one additional latency cycle. Its median Fmax is `24.968376159667966` MHz higher. Accuracy is unchanged. The candidate dominates on area and median speed while trading higher FF count and latency. The independent seed-1 audit records a `12.508000127971172` ns path from `magnitude_stage2_TRELLIS_FF_Q_8` to `y_TRELLIS_FF_Q_14`. That is fresh seed-1 evidence, not a cross-seed limiter claim.

`exp_025` closes the three-seed timing question without changing the `exp_023` baseline. The RTL and testbench are byte-identical to `exp_023`. One simulation and one Yosys netlist serve three nextpnr routes. Seed 1 achieves `55.7196159362793` MHz, seed 2 achieves `55.533958435058594` MHz, and seed 3 achieves `55.196773529052734` MHz. The median is `55.533958435058594` MHz and the spread is `0.5228424072265625` MHz. Each seed has `run_count=1`. The spread is route-seed variation, not repeat-run variance. All values remain below the 100.0 MHz constraint and are reportable because no `--min-fmax` predicate was declared. The fresh profile records no critical path, so this audit does not infer that the registered ROM/interpolation datapath limits timing.

The Q6.10 GELU tables changed between the standalone and unified experiments. `exp_022` used an experiment-local `erfc` reference, while the multi-mode oracle uses built-in `erf`. All GELU output codes matched, but the reference change caused a tiny MSE increase. Two one-code node changes removed that regression. GELU MSE and DWMSE improve in `exp_023`, MaxAE stays unchanged, and SiLU matches `exp_021` exactly.

## Trained Track D compact result

`exp_031` answers the trained compact sensitivity question for `exp_030`. The fixed profile trained one two-layer, 16-wide Transformer for exactly 400 Adam steps on a seeded synthetic next-token batch. It exported the exact committed Q6.10 tables, verified 65,536 records per mode and 131,072 interleaved II=1 records, and repeated quantized inference bitwise. All nine fixed gates pass.

| Scope | Perplexity delta | Top-1 agreement | Final hidden cosine | Activation MaxAE |
| --- | ---: | ---: | ---: | ---: |
| Aggregate | -4.026873733575798e-06 | 1.0 | 0.999979168176651 | 0.004425108432769775 |
| GELU | 1.25126968142375e-06 | 1.0 | 0.9999892115592957 | 0.004028962925076485 |
| SiLU | -9.305017148575345e-06 | 1.0 | 0.9999691247940063 | 0.004425108432769775 |

Training loss moved from `3.48294997215271` to `0.00715869665145874`. The verified checkpoint SHA-256 is `b940489c8c85cea3c5d7fb07520d4b5186a4c53e0396573d79e2d1bc121481c0`. The metrics SHA-256 is `318c43983d25d600782fcbbf095016bacc561938b89e4e88a9524baf9fd86b5a`. The profile exited 0 and the focused audit passed.

Explain the Number limits this result to one deterministic run with 14 scored targets per scope. There is no spread, no dataset variation, and no production-model evidence. The result supports exact `exp_030` table substitution on this compact trained task. It does not establish production benchmark zero-retraining viability.

## Fixed-checkpoint token-batch negative

`exp_033` kept the `exp_031` checkpoint, weights seed 11, and Torch seed 33 fixed, then changed only token seed 47. It ran once with zero training steps and stopped after five of nine fixed sensitivity gates failed. The exact `exp_030` tables still passed exhaustive export, 131,072-record interleaved II=1, synchronous reset, latency, and table-hash checks.

| Scope | Perplexity delta | Top-1 agreement | Final hidden cosine |
| --- | ---: | ---: | ---: |
| Aggregate | -5.68093154272708 | 0.9642857015132904 | 0.9999340176582336 |
| GELU | 0.6005781504843526 | 1.0 | 0.9999640583992004 |
| SiLU | -11.962441235938513 | 0.9285714030265808 | 0.9999039769172668 |

Failed gates are `aggregate.perplexity_delta`, `aggregate.top1_agreement`, `gelu.perplexity_delta`, `silu.perplexity_delta`, and `silu.top1_agreement`. All three cosine gates pass. The preserved output checkpoint has SHA-256 `538b2e0ad7295160d0be3b2124fd59f08a89e8ac4f157d85b300dee34ff2b097`. Its 29 tensors match the fixed source exactly, and weights SHA-256 remains `687a8b91e8e6ad23ede297462ebe5ea8842ae17029b4d8bddb9917901e466d42`. Diagnostics SHA-256 is `6cffc09a7b16635ae04e9aa1af08974441c5688f058b6cb4991c818a65b01b77`. No metrics, table sidecars, pass summary, ledger row, or failed RTL was published.

Explain the Number treats this as one token batch from one checkpoint on one synthetic task. Token seed 47 changes the full sequence and has reference perplexity 1082.7172157683, versus 1.0071659550768004 for the original `exp_031` batch. The negative limits the single-batch `exp_031` claim. It does not estimate three-batch median robustness or production behavior. Token seeds 83 and 109 remain unrun under the stop rule, so no stretch verdict exists. Q-D2 in `DEAD_ENDS.md` retains the exact evidence.

## No-stop Track D three-batch census

`exp_034` ran token seeds 83 and 109 once each on the fixed `exp_030` RTL and `exp_031` checkpoint. It used zero training steps and did not stop after batch 83 failed. Both batches failed all three perplexity gates. All top-1 and cosine gates passed.

| Batch | Scope | Perplexity delta | Top-1 agreement | Final hidden cosine |
| --- | --- | ---: | ---: | ---: |
| 83 | Aggregate | 3.9746761932809704 | 1.0 | 0.9999665915966034 |
| 83 | GELU | 2.3421877249847967 | 1.0 | 0.9999836683273315 |
| 83 | SiLU | 5.607164661577144 | 1.0 | 0.9999495148658752 |
| 109 | Aggregate | -10.735566770344121 | 1.0 | 0.9999667108058929 |
| 109 | GELU | 0.40143758180511213 | 1.0 | 0.9999794363975525 |
| 109 | SiLU | -21.872571122493355 | 1.0 | 0.9999539852142334 |

Each batch failed exactly `aggregate.perplexity_delta`, `gelu.perplexity_delta`, and `silu.perplexity_delta`. Across batches 47, 83, and 109, 11 of 27 fixed sensitivity gates fail. All nine perplexity gates fail, two top-1 gates fail, and all nine cosine gates pass. No robustness pass exists.

Across batches 83 and 109, worst GELU absolute perplexity delta is `2.3421877249847967` on batch 83. Worst GELU cosine is `0.9999794363975525` on batch 109. Worst SiLU absolute perplexity delta is `21.872571122493355` on batch 109. Worst SiLU cosine is `0.9999495148658752` on batch 83. Both modes have worst top-1 agreement `1.0` across these two batches.

Both batches verified 65,536 records per mode, 131,072 interleaved II=1 records, synchronous reset, latency 2, exact table hashes, zero optimizer steps, and repeated-inference identity. Batch 83 diagnostics SHA-256 is `dbdf47e325b1e69fda3d7c9e66ac2cf9f14e6f4d783e029dce7912a592faa27f`. Its output checkpoint SHA-256 is `c705047f2117f67497d75d0794642f0ab364484f9895971bc9233f3361e30f78`. Batch 109 diagnostics SHA-256 is `073d60ece0a77dc956f88a6caa67b73814a35880ca2b3d098f21276a11dc302b`. Its output checkpoint SHA-256 is `7e5af7dd1ef7fb2d272cf3977e03cf5051db58fe0426c97c4ce1955deb6af0e1`. No metrics, table sidecars, pass summary, ledger row, or failed RTL was published.

Explain the Number keeps the result at three token batches from one checkpoint on one synthetic task. Reference perplexity is `1401.6521691487046` on batch 83 and `6279.901914507013` on batch 109. The token seed changes sequence difficulty, so the absolute deltas do not estimate production robustness. The post-census synthesizer review found no remaining non-repetitive premise, so the campaign stopped.

## Rejected timing attempt

The uncommitted `exp_026` candidate added one ROM-output register and reduced measured area to 203 LUTs from the 231-LUT `exp_023` baseline, but its single attempt missed the fixed 95.0 MHz median gate at 80.50233459472656 MHz. This measured case does not establish a general area or timing rule. The immutable profile recorded no critical path, so no limiter is claimed. Rule B reclassifies the 95.0 MHz target as a stretch target. `exp_030` reproduced the architecture with fresh evidence and is now the Track A finalist. The historical `DEAD_ENDS.md` entry remains unchanged.

## Softmax normalization boundary

The legacy `exp_027` KL values are invalid under the corrected probability contract. The old v2 model computed KL with overnormalized `q`, so the length 256 value `-0.08425042612852403` is not a valid KL result. KL requires candidate and reference distributions with unit mass. Tools fix `4a64b44` normalizes candidate mass before KL, MaxProbErr, and MSE, and records raw mass separately. The corrected profile SHA-256 is `3d943b71e7ff8659b5611c0950bd10d02345bf5645c49cbba5b52d61ef5e860e`, and independent verification passed 21 focused and 360 full tests. The legacy MaxProbErr and MSE values remain historical evidence of the pre-RTL failure. No threshold moved and no RTL was authored.

## Softmax zero-probability mass

`exp_028` had low pointwise error but failed distributional accuracy. Aggregate MaxErr was `0.019769354474365897` and MSE was `2.168294437469054e-06`, both within their fixed limits, while aggregate KL was `1.5430070644943803`. Normal rows had 13 and 122 zero codes. Under the corrected KL contract's epsilon `1e-12`, those zeros discard reference probability mass that MaxErr and MSE do not fully expose. Retuning coefficients cannot restore mass erased by the fixed 4-bit log2-code and Q8.8 output shape. No threshold or coefficient moved. No RTL or metrics artifact was created. The pre-RTL diagnostics are retained in `DEAD_ENDS.md`; no metrics artifact exists.

## exp_032 buffering win and arithmetic resource miss

The full-logit `exp_032` design used one DP16KD for row buffering and inferred no LUTRAM or FF row-buffer fallback. Buffering was solved, but the concurrent full-logit arithmetic still measured 916 LUT4s against the fixed 320-LUT limit. Accuracy, reset, II=1, latency 2, one EBR, and 0 DSPs passed. The preserved diagnostics do not isolate the exact LUT limiter, so no cell-level cause is claimed. Q-B6 in `DEAD_ENDS.md` and the fresh `diagnostics.json` retain the failure. The post-measurement synthesizer review found no new premise, so the campaign stopped without retuning the failed RTL.

## RMSNorm model scale miss

The uncommitted `exp_029` pure-integer leading-one LOD model preserved cosine but failed absolute accuracy before RTL. Aggregate MSE was `0.9196355071538281`, MaxAE was `3.649162323437132`, and minimum cosine was `0.999270830734553`. Worst-vector MSE was `0.9368679889957694` and MaxAE was `3.649162323437132`. The near-zero outputs `[0, 8, -8, 15, -15, 0, 8, -8]` differed from reference `[0, 236, -236, 472, -472, 0, 236, -236]`. This discrepancy is consistent with an inverse-root scale error, but the measured outputs do not isolate the exact cause. The third and final bounded attempt is closed with no RTL or metrics artifact. Q-C4 in `DEAD_ENDS.md` retains the exact record.

## Progress toward the complete suite

| Track | Verified position | Remaining gap |
| --- | --- | --- |
| A | `exp_030` is committed at 203 LUTs, 66 FFs, 0 DSPs, 0 EBRs, II=1, and 2-cycle latency. Its three-seed median is 80.50233459472656 MHz with 4.219169616699219 MHz spread | Production-model zero-retraining viability remains unproven |
| B | No committed finalist. `exp_032` passed the fixed two-bit and full-logit model gates, then its full-logit RTL measured 916 LUTs against 320 | Campaign stopped. Do not retune the failed RTL |
| C | No committed finalist | `exp_029` failed aggregate and all four vector MSE/MaxAE gates before RTL and is closed |
| D | `exp_031` passes all nine trained compact gates for `exp_030` at 400 Adam steps. `exp_033` and `exp_034` fail perplexity gates on all three measured token batches | Production-model and multi-run sensitivity remain open. No three-batch robustness pass exists |

The `<900` LUT suite budget leaves 37 integer LUTs for Tracks B and C after allocating the measured 203 LUTs to Track A and the declared 320 and 340 LUTs to Tracks B and C. This is budget arithmetic, not a measured integrated total. No complete suite LUT count exists yet. The 0-DSP, 0-EBR, and II=1 claims apply to the verified Track A finalist, not to the full suite.

`exp_017` verified 960 logits, reset, II=1, 199 FFs, 0 DSPs, and `39.37628173828125` MHz on one seed. It recorded KL `0.10016993224497585`, MaxProbErr `0.17968738742109425`, and probability MSE `7.667322791331943e-05`. Independent accounting reproduced 502 LUTs, missing the fixed `<500` gate by 2. No candidate RTL or metrics were committed. Adding 502 LUTs to the current 203-LUT Track A finalist would allocate 705 LUTs before RMSNorm, so this shape cannot meet the current 320-LUT Track B allocation.

RMSNorm remains unresolved. `exp_016` and `exp_018` failed normal-vector accuracy and committed no passing metrics. `exp_019` passed its vector oracle but used 8191 LUTs and 11 DSPs, with 201 FFs, `3.5665245056152344` MHz, and 71-cycle maximum latency. Its vector MSE was `8.810841547207584e-07`, MaxAE was `0.00191900458906491`, and cosine similarity was `0.9999993502724691`. The exact products and unrolled division and root failed the fixed resource gates. No failed RTL or metrics were committed. `exp_029` then closed the model-first LOD rescue before RTL after its aggregate and all four vector MSE/MaxAE gates failed. No fourth attempt is allowed.

The legacy Track D oracle is verified at `593a816`. Its untrained `exp_024` probe failed all three cosine scopes and published no metrics. The trained v2 oracle is verified at `24da9a8`. `exp_031` passes all nine fixed gates for `exp_030` on one deterministic compact trained model. `exp_033` and `exp_034` keep that checkpoint fixed and fail perplexity gates on all three measured token batches, so no token-batch robustness pass exists. Production-model zero-retraining viability remains unproven.

## Campaign closeout

The campaign stopped at the verified frontier after the fresh synthesizer found no remaining non-repetitive premise. This is a campaign stop, not a production rejection.

The measured Track A frontier is [`exp_030`](experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/metrics.json) at 203 LUTs, 66 FFs, 0 DSPs, 0 EBRs, latency 2, and an 80.50233459472656 MHz three-seed median with 4.219169616699219 MHz spread. The measured Track D record is one deterministic trained compact pass in [`exp_031`](experiments/exp_031_track_d_unified_q610_trained/metrics.json), followed by 11 failed sensitivity gates out of 27 across batches 47, 83, and 109 in the [`census`](experiments/exp_034_track_d_batch_census/census.json). All nine perplexity gates fail and all nine cosine gates pass. No robustness pass exists.

The one DP16KD and 0 DSP counts for [`exp_032`](experiments/exp_032_e2softmax_2bit_jsd_rescue/diagnostics.json) are mapped synthesis inferences, not production evidence. Its 916-LUT result is measured and misses the 320-LUT limit by 596 LUTs. The diagnostics do not isolate the exact LUT limiter. The 863-LUT suite figure is budget arithmetic, not a measured integrated total. Track C has no finalist after `exp_029` closed on its third model attempt.

No further premise is justified. Track B has a passing model but a resource miss without a new cell-level or hierarchy-level lever. Track C exhausted three bounded model attempts. Track D fails every perplexity gate across the three fixed batches. Another coefficient, LUT, or token-batch adjustment would repeat an exhausted premise.

Reopen Track D only when a human supplies a local pretrained GPT-2 checkpoint plus a fixed evaluation corpus and authorizes a new predeclared Track D unit. Integration still requires passing Track B and Track C finalists.

## Top 3 Buildable Post-Endsem Artifacts

1. The unified Q6.10 GELU and SiLU core at [`experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv`](experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv). It verifies both modes over all 65,536 signed inputs, a 131,072-record mixed-mode II=1 stream, synchronous reset, 203 LUTs, 66 FFs, 0 DSPs, 0 EBRs, and 2-cycle latency. Worst measured MaxAE is `0.0044251087806624345`. The three-seed audit measures an `80.50233459472656` MHz median and `4.219169616699219` MHz spread. The 95.0 MHz stretch target is unmet under Rule B.

2. The standalone Q6.10 GELU core at [`experiments/exp_022_gelu_q610_rom_interp/rtl/gelu_q610_rom_interp.sv`](experiments/exp_022_gelu_q610_rom_interp/rtl/gelu_q610_rom_interp.sv). It verifies all 65,536 signed inputs, contiguous II=1, synchronous reset, 123 LUTs, 34 FFs, 0 DSPs, and 1-cycle latency. MaxAE is `0.004028964062792`. The single seed-1 route measures `60.7459602355957` MHz.

3. The standalone Q6.10 SiLU core at [`experiments/exp_021_silu_q610_rom_interp/rtl/silu_q610_rom_interp.sv`](experiments/exp_021_silu_q610_rom_interp/rtl/silu_q610_rom_interp.sv). It verifies all 65,536 signed inputs, contiguous II=1, synchronous reset, 151 LUTs, 34 FFs, 0 DSPs, and 1-cycle latency. MaxAE is `0.0044251087806624345`. The single seed-1 route measures `57.09392166137695` MHz.

## Retro at `e81994e`

The retro base is commit `e81994e` on branch `research`. The working tree was clean before this documentation pass. The full suite ran with `source tools/env.sh && python3 -m unittest discover -s tests`. All 238 tests passed in 190.027 seconds. The final scan found no `obj_dir`, `obj_dir_audit`, or VCD files. Git status showed only `AGENDA.md` and `INSIGHTS.md` modified.

The protected files retain these SHA-256 values.

| File | SHA-256 |
| --- | --- |
| `tools/measure_hw.py` | `28d81d5b3c3fc6d38bcd7b995fadb3659b4643544d7df9b80c4308a10409e812` |
| `tools/profiles/q88_single_stream.py` | `193101d3f036f9a6694f8e679263eb62ee38b064398ba6a737cc11c8cf5538d1` |
| `tools/profiles/multi_mode_16b.py` | `14f4c3c2fcdbf00dbe7b4d2334b5ade5d12a553e9240a7c75f4eeb02ab691ff6` |
| `tools/profiles/q610_single.py` | `8cfe41067a8da73b961a7ba92c3465f68fd3acfc796df2e9357c1ce192c637fa` |
| `tools/profiles/multi_mode_q610.py` | `b7e0c0c9ca395c3a2f2d8317ba48e211aff42913c863bd1359afbf4ebc8150ef` |
| `tools/profiles/streaming_softmax.py` | `0bd14d5fcfd48a5fd9a54955661eb906c92ad7865195f5d1faef58730de8aaf4` |
| `tools/profiles/streaming_rmsnorm.py` | `f593a52a0ef181da7dbd0b617bd616faadd34c63651899b2a4436d1f74c4f6a9` |

The ledger audit found 16 rows, all with status `pass` and the 21-column schema. Every short SHA resolves to a commit that contains the row's metrics file. Every nonblank ledger metric matches its metrics JSON. Every ledger oracle hash matches the current protected file. No rejected experiment appears as a ledger finalist.

The existing `decisions.tsv` was reviewed and left unchanged under the documentation-only scope. No RTL, profile, tool, metrics, or experiment file changed.

Two hygiene candidates remain for a later tools pass. The case-insensitive filesystem displays `agenda.md`, while Git tracks `AGENDA.md`, so scripts should use the Git path. The current ledger tests check schema and stamping behavior but do not audit every repository row against metrics, profile hashes, and Git commits. A later test can make this retro audit repeatable.

Prove It Works required the real metrics, hashes, artifact scan, and ledger audit. Explain the Number tied the 231-LUT result to live ROMs and limited timing claims to one route. Attack the Premise replaced shared-unit Softmax retries and exact-arithmetic RMSNorm patches with new questions. Sequence Work into Verifiable Units kept evidence checks ahead of the documentation commit. Show me your work was applied by reviewing the existing decision trail without adding out-of-scope rows.
