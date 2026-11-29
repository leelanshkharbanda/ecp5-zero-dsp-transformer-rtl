# Dead ends

## Output-register-only timing baseline

An output-register-only ReLU left no interior timing path. nextpnr reported no achieved frequency. The baseline now includes an input register. Do not use input-to-register and register-to-output paths alone to validate timing.

## Extra idle edges as latency

Waiting through extra clock edges before sampling inflated the apparent pipeline depth. The testbench now samples where the output first becomes valid and checks that it remains stable.

## Bash-only environment lookup

Using `BASH_SOURCE` made `tools/env.sh` resolve the wrong root when sourced from Zsh. A regression test now runs the script from Bash and Zsh outside the project directory.

## Exact Q8.8 reciprocal premise
Rejected: the unfinished implementation reached 522 LUTs; Softmax/Norm must pivot to log-domain `E2Softmax` and dynamic-compressed `RMSNorm` per `RESEARCH_BRIEF.md`.
## Q-A2 Q6.10 DWMSE correction-domain premise
Rejected after three bounded attempts: quantile segment decode and coefficient/interpolation logic stayed above the predeclared LUT limit, and the immutable Q6.10 profile rejected the sub-constraint route before publishing metrics; no failed RTL was committed.

Follow-up: the Q6.10 oracle now passes `--timing-allow-fail`, so sub-constraint routes publish fresh metrics unless `--min-fmax` is explicit. This reporting repair does not overturn the Q-A2 premise rejection above.
## Q-B1 1-bit E2Softmax bounded pipeline premise
Rejected after three bounded attempts: the third run reached simulation but row 0 element 0 was probability code 1 versus the independent model's 5, so the registered-memory/data-alignment premise remained unclosed; no candidate metrics or failed RTL were committed.
## Q-B2 2-bit E2Softmax shared-unit premise
Rejected after three bounded alignment fixes: the drained accuracy pass completed but II=1 row 1 element 0 returned 29 versus model 4 because one state-selected Log2Exp unit could not normalize concurrent input during output; no candidate metrics or failed RTL were committed.
## Q-C1 exp_016 dynamic-compressed RMSNorm premise
Rejected after three bounded attempts: width cleanup and two normalization fixes shared the untested premise that row scaling, LOD coefficient selection, and output exponent alignment were jointly correct, but the immutable profile still rejected normal-vector accuracy; no metrics or failed RTL were committed.
## Q-B3 exp_017 dual-Log2Exp resource premise
Rejected after three bounded refinements: a fresh seed-1 `streaming_softmax` run verified all 960 logits, synchronous reset, II=1, 199 FFs, 0 DSPs, 39.37628173828125 MHz, KL 0.10016993224497585, MaxProbErr 0.17968738742109425, and probability MSE 7.667322791331943e-05, but independent mapped accounting reproduced 502 LUT4s and missed the fixed `<500` gate by 2; the shared-unit control also failed II=1 at row 1 element 0 (29 versus 4), so separate concurrent Log2Exp datapaths plus row-buffer control did not earn the declared area budget and no candidate RTL or metrics were committed.

## Q-C1 exp_018 table-driven RMSNorm baseline
Rejected after three bounded attempts: contract self-checks passed, but the immutable profile still rejected normal vector 0 element 0 with observed code 32767 versus expected 0.886342 after build integration, signed-square, width, and epsilon fixes; no candidate metrics or failed RTL were committed.
Attack the Premise: the failed fixes shared the untested premise that contract self-checks established candidate arithmetic correctness, so the next contract must exercise the RTL square accumulator, epsilon conversion, table factor, and output alignment together before another implementation attempt.

## Q-C1 exp_019 exact-bit RMSNorm resource premise
Rejected after model and RTL checks passed all 256 literals and the full `streaming_rmsnorm` oracle passed four fixed regimes, synchronous reset, and II=1 with 8191 LUT4 plus 0 TRELLIS_COMB, 201 FFs, 11 DSPs, 3.5665245056152344 MHz, 71-cycle maximum latency, vector MSE 8.810841547207584e-07, MaxAE 0.00191900458906491, and cosine 0.9999993502724691, but the fixed `<350` LUT and `0` DSP gates failed because exact wide products inferred 11 DSPs and the unrolled 31-step division plus 16-step square root drove 8191 LUTs; Attack the Premise rejects local cleanup of this exact-bit shape, and no failed RTL or metrics were committed.
Q-A2 exp_020 Q6.10 DWMSE correction-line premise: rejected after the fresh `q610_single` oracle verified exhaustive accuracy, reset, and II=1 with 318 LUT4 plus 0 TRELLIS_COMB, 34 FFs, 0 DSPs, 37.434959411621094 MHz, 1-cycle latency, active MSE 9.566985149305053e-07, full MSE 3.665060024563449e-07, MaxAE 0.0029696810038180033, and DWMSE 7.276991529610923e-07, but the fixed `<180` LUT gate failed and the three-run diagnosis cap forbids another candidate.
Attack the Premise: the 14-way inverse-CDF segment decode, coefficient selection, and per-segment shift-add interpolation share the rejected premise that their combined logic fits below 180 LUTs; passthrough and valid-gap controls were rejected as intended, and no failed RTL or metrics were committed.
## Q-D1 exp_024 unified Q6.10 downstream cosine premise
Rejected on the single fixed compact probe. Aggregate, GELU, and SiLU each missed the predeclared `cosine >= 0.9999` gate. The profile exited 1 and published no `metrics.json` or table sidecars. No threshold was weakened, no measurement was rerun, and no failed RTL or metrics were committed.

## Q-A4 exp_026 registered ROM-output timing premise
Rejected on the single fixed three-seed run. The candidate was bit-exact to `exp_023` for 131072/131072 mode/input records with latency 2 and passed reset, II=1, accuracy, and resource checks. It measured 203 LUT4 plus 0 TRELLIS_COMB, 66 FFs, 0 DSPs, 0 DP16KD EBRs, and no pre-mapping `$mul` or `$div`. Seed Fmax values were 79.9488296508789, 80.50233459472656, and 84.16799926757812 MHz. The median was 80.50233459472656 MHz and the spread was 4.219169616699219 MHz. The fixed median >=95.0 MHz gate failed by 14.497665405273438 MHz. Worst MaxAE was 0.0044251087806624345 and aggregate DWMSE was 1.7056024889937295e-06.
Attack the Premise: the extra ROM-output register reduced measured area relative to `exp_023` but missed the speed target on this single attempt. The immutable profile recorded no critical path, so no timing limiter is claimed. No threshold was weakened, no changed-limit rerun occurred, and no failed RTL or metrics were committed.

## Q-B4 exp_027 one-bit q(s) E2Softmax model premise
Rejected before RTL by the fixed `streaming_softmax_v2` model gate at `2026-11-29T01:28:00Z`. The oracle SHA-256 is `403100cd7ac82f692d4a27f3ca21b79029f7029e1caf742f3a38487ed7c58d5e`, the model SHA-256 is `fe451634ba7f4a53335d1b93b2a38d13d1b719efdc660748499670758895c3f1`, and the exact 960-logit vector SHA-256 is `bb8669cba59f7631d0543b456fd181350d32e24dca0155d1664fe9252a15db8c`. Failed gates are `accuracy.aggregate.KL_divergence`, `accuracy.aggregate.max_probability_error`, `accuracy.aggregate.probability_MSE`, `accuracy.length_64.KL_divergence`, `accuracy.length_64.max_probability_error`, `accuracy.length_64.probability_MSE`, `accuracy.length_256.max_probability_error`, and `accuracy.length_256.probability_MSE`.
Measured aggregate KL is `0.09369787958193405`, MaxProbErr is `0.17968738742109425`, and probability MSE is `7.671199014832362e-05`. Length 64 measured KL `0.17794830571045808`, MaxProbErr `0.17968738742109425`, and MSE `0.0001835267563318952`. Length 256 measured KL `-0.08425042612852403`, MaxProbErr `0.1796873874137952`, and MSE `5.000829860243072e-05`. Outlier row 2 measured KL `0.19806860151817812`, MaxProbErr `0.17968738742109425`, and MSE `0.0005195134379632171`; outlier row 5 measured KL `0.19806860132796605`, MaxProbErr `0.1796873874137952`, and MSE `0.00014132245127721`. Both outlier maxima emitted code `210` versus reference code `256`. Attack the Premise: the one-bit unbiased coefficient has a `q=0` endpoint of `0.818`, so the dominant outlier probability cannot meet the fixed 0.125 MaxProbErr or 0.05 KL gates. No limit moved, no RTL was authored, no perturbed control ran after the base failure, no metrics were published, and the failed exp_027 directory was removed without a commit.

Superseding normalization note. All legacy KL values and KL-based gate failures above are invalid under the corrected probability contract. The v2 model sent overnormalized `q` to KL without first normalizing its mass. The length 256 KL `-0.08425042612852403` is therefore invalid and must not be used as a valid KL result. The legacy MaxProbErr and MSE values remain historical evidence of the pre-RTL failure. No corrected exp_027 KL verdict is claimed.

Tools fix `4a64b44` normalizes candidate probability mass before KL, MaxProbErr, and MSE, and records raw mass. The root cause was the missing normalization boundary. The profile SHA-256 is `3d943b71e7ff8659b5611c0950bd10d02345bf5645c49cbba5b52d61ef5e860e`. Independent verification passed 21 focused and 360 full tests. No threshold moved and no RTL was authored.

## Q-B5 exp_028 two-bit q(s) four-way-mux model premise

Rejected before RTL by the fixed `streaming_softmax_v2` model gate at `2026-11-29T06:18:04Z`. The oracle SHA-256 is `3d943b71e7ff8659b5611c0950bd10d02345bf5645c49cbba5b52d61ef5e860e`, the behavioral-contract SHA-256 is `0bd14d5fcfd48a5fd9a54955661eb906c92ad7865195f5d1faef58730de8aaf4`, the model SHA-256 is `216ea00eaf5f4bae501b57f66b92d8f6b10811d97e2ef2db92823d53862270cf`, and the exact 960-logit vector SHA-256 is `bb8669cba59f7631d0543b456fd181350d32e24dca0155d1664fe9252a15db8c`. The predeclared coefficients were `(256, 205, 171, 146)`, selected by the two bits immediately below the sum leading one as `q_index = (S15 >> (lead - 2)) & 3`, with `C[q_index] = round(256 / (1 + q_index / 4))` and `ALDivision = round(C[q_index] / 2^(k_y + k_s))`. Failed gates are `accuracy.aggregate.KL_divergence`, `accuracy.length_64.KL_divergence`, and `accuracy.length_256.KL_divergence`.

Measured aggregate KL is `1.5430070644943803`, MaxProbErr is `0.019769354474365897`, and probability MSE is `2.168294437469054e-06`. Length 64 measured KL `0.2687133582626759`, MaxProbErr `0.019769354474365897`, and MSE `8.175584106776151e-06`. Length 256 measured KL `1.2742937062317043`, MaxProbErr `0.008081811628209697`, and MSE `6.664720201422851e-07`. Normal row 0 measured KL `0.2687043038806806`, MaxProbErr `0.019769354474365897`, MSE `2.452291600928352e-05`, raw code sum `269`, and 13 zero codes. Normal row 3 measured KL `1.2742850022629695`, MaxProbErr `0.008081811628209697`, MSE `1.9991869801633114e-06`, raw code sum `310`, and 122 zero codes. Near-zero rows 1 and 4 measured KL `7.857927305002699e-06` and `7.5075416042232155e-06` with zero zero-codes. Outlier rows 2 and 5 measured KL `1.1964546902929606e-06` and `1.1964271306955818e-06` with raw code sum `256` each. Attack the Premise: the fixed 4-bit log2-code and Q8.8 output shape maps many normal-row probabilities to zero, and the corrected KL contract applies epsilon `1e-12`; changing the four sum coefficients cannot restore those missing probabilities. No limit or coefficient moved, no SystemVerilog or metrics were created, no perturbed control ran after the base failure, no ledger row or experiment commit was created, and no exp_028 directory exists.

## Q-C2 exp_029 LOD RMSNorm model gate execution failure

Rejected before RTL on the single fixed model-only run at `2026-11-29T11:39:37Z`. The oracle SHA-256 is `aedcb2a14a801b23d67f951ce137c9ec46b4131e55071fbd60209aacc6d99e07`, the model SHA-256 is `a530d7738f256dd6d20d88997b8c3243e767466d175d3612c9d2f50d0f7db9d6`, and the failed gate is `execution`. Exact diagnostic: `python3 exited 1; see /var/folders/zs/rdmt14d14_q3z7h2vljcpkrr0000gn/T/rmsnorm-v2-model-pt_yjv2w/model.log`.
No accuracy outputs or metrics were published. No LUT entry, threshold, or model arithmetic changed after the failure. No perturbed control or rerun was run, no RTL or ledger row was created, the failed `experiments/exp_029_rmsnorm_lod_rescue` directory was removed, and no commit was created.

Superseding checkpoint. The temporary `model.log` was removed with the model directory, so the exact exception is unavailable. The profile interface is valid, and the execution failure is inconclusive. No arithmetic or premise verdict is claimed. One bounded model-only retry may proceed with unchanged LUTs and gates and mandatory preservation of `model.log` in the failed model directory for diagnosis.

## Q-C3 exp_029 integer leading-one retry smoke execution failure

Rejected before the profile run at `2026-11-29T12:00:44Z` on branch `research` at HEAD `0b543f2`. The oracle SHA-256 is `aedcb2a14a801b23d67f951ce137c9ec46b4131e55071fbd60209aacc6d99e07`, the model SHA-256 is `b8b0e8ae0f7a57203c77285795d688b28b9edf78692b21c6e6c272195913c3bb`, and the smoke-log SHA-256 is `74170b51198d93c42a1510c0c63bd69e540323a334837d16347fe92dbb4b8e53`. The direct smoke command exited 1 because its literal fixture contained 63 elements and the model requires exactly 64. Exact traceback preserved from `model_smoke.log`:

```text
Traceback (most recent call last):
  File "<stdin>", line 15, in <module>
  File "/Users/leelanshkharbanda/Research/experiments/exp_029_rmsnorm_lod_rescue/model.py", line 35, in rmsnorm_vector
    raise ValueError("rmsnorm_vector requires exactly 64 inputs")
ValueError: rmsnorm_vector requires exactly 64 inputs
```

No profile run, accuracy output, hardware metric, perturbed control, RTL, build artifact, ledger row, or experiment commit was created. No LUT entry, formula, threshold, vector regime, or seed changed after the failure. This is a smoke-fixture execution failure, not an arithmetic or accuracy verdict. The failed `experiments/exp_029_rmsnorm_lod_rescue` directory was removed and no commit was created.

## Q-C4 exp_029 final pure-integer leading-one model accuracy failure

Closed before RTL on the third and final bounded model attempt at `2026-11-29T12:14:33Z` on branch `research` at HEAD `cfe26d9`. The oracle SHA-256 is `aedcb2a14a801b23d67f951ce137c9ec46b4131e55071fbd60209aacc6d99e07`, the behavioral-contract SHA-256 is `f593a52a0ef181da7dbd0b617bd616faadd34c63651899b2a4436d1f74c4f6a9`, the model SHA-256 is `82599e15fdddb58ae2917c320447e989dcf8905e498e51a4fb00b61d4baaf1f9`, and the exact four-vector input SHA-256 is `41166d421d2615a501b11195e2ee8958b5fdb47aec0f9a2c6281502ec753ae66`. The fixed smoke fixture passed with exit 0 and 64 non-boolean signed-int16 integers; `model_smoke.log` SHA-256 is `5362e72937551b99925d54bf07d6de0104bea603eff258bd8bc3a4d821364452`.

The fixed profile command was run once. `model_gate.log` SHA-256 is `e058585a0359130bc3be886e584388e5ff70e905250a274ab65ead0b0c79a188`. Exact diagnostic: `streaming_rmsnorm_v2.py: failed gates: accuracy.aggregate.MSE, accuracy.aggregate.max_abs_error, accuracy.vector_0.vector_MSE, accuracy.vector_0.vector_max_abs_error, accuracy.vector_1.vector_MSE, accuracy.vector_1.vector_max_abs_error, accuracy.vector_2.vector_MSE, accuracy.vector_2.vector_max_abs_error, accuracy.vector_3.vector_MSE, accuracy.vector_3.vector_max_abs_error`. `model_check.json` and `diagnostics.json` are identical with SHA-256 `d1a13a7f316e6c793495f2a364d16b3ea3c9edcdccb06c41e9ece23eea50135e`, `status="fail"`, `stage="model"`, and `metrics_published=false`.

Fixed limits are aggregate and per-vector MSE `<= 0.02`, MaxAE `<= 0.1`, and cosine `>= 0.99`. Exact aggregate metrics are MSE `0.9196355071538281`, MaxAE `3.649162323437132`, minimum cosine `0.999270830734553`, worst-vector MSE `0.9368679889957694`, and worst-vector MaxAE `3.649162323437132`. Vector 0 normal seed 6401 measured MSE `0.9368679889957694`, MaxAE `3.0204172038334773`, cosine `0.999270830734553`. Vector 1 outlier seed 6402 measured MSE `0.935662071979394`, MaxAE `3.649162323437132`, cosine `0.9993469785430539`. Vector 2 near-zero seed 6403 measured MSE `0.8837331349650118`, MaxAE `1.786538546859547`, cosine `0.9995022436435076`. Vector 3 low-variance seed 6404 measured MSE `0.9222788326751381`, MaxAE `1.4131932161753071`, cosine `1.0`. All four vectors contain 64 inputs and 64 outputs. Near-zero has 38 nonzero outputs; its first eight outputs are `[0, 8, -8, 15, -15, 0, 8, -8]` versus reference codes `[0, 236, -236, 472, -472, 0, 236, -236]`.

No threshold, LUT, formula, vector regime, or seed changed after measurement. No perturbed control ran after the base accuracy failure. No runtime floating point, exact wide squaring product, unrolled divider, root iteration, SystemVerilog, hardware metric, ledger row, or experiment commit was created. The failed `experiments/exp_029_rmsnorm_lod_rescue` directory was removed. exp_029 is closed with no fourth attempt and RTL may not start.

## Q-B6 exp_032 full-logit two-bit E2Softmax RTL resource failure

Rejected on the single fixed research-profile run at `2026-11-29T17:43:04Z`. The command was `bash experiments/exp_032_e2softmax_2bit_jsd_rescue/run.sh`. Local controls passed first. The profile then wrote `diagnostics.json` with `status="fail"`, `stage="rtl"`, `failed_gates=["resources.LUT"]`, and `metrics_published=false`. It published no `metrics.json` or `audit.json`. The fixed LUT gate failed at `916 <= 320`, an excess of 596 LUTs. No threshold, coefficient, corpus, number format, resource limit, or seed changed. No changed-limit rerun or post-measurement tuning ran.

The fresh diagnostics SHA-256 is `57a977e2dbc671c28505bb3765e14fee5510861523f0c03b803f3571a833d4f8`. The profile SHA-256 is `5c98f6688fce44d2dac42895face6b121b523b20b49b8ba2eef5a6e0a5fae70f`. The behavioral-contract SHA-256 is `0bd14d5fcfd48a5fd9a54955661eb906c92ad7865195f5d1faef58730de8aaf4`. The full-logit model SHA-256 is `477c5e79616a085bb55154df96732e85e7fd68a8bc465d36bcf28dad6c4201c5`. The model-check SHA-256 is `58bd00b9899ad668bc8814850aa3a2c7ab00977fc0a42236abc6a8f599a3fe45`. The schedule-check SHA-256 is `0ffadee54be744c9c41363bca15a5ec8a2abe8148cfc7a7fe2d4c121940017f3`. The exact 960-logit vector SHA-256 is `bb8669cba59f7631d0543b456fd181350d32e24dca0155d1664fe9252a15db8c`. The RTL SHA-256 is `0cafa280aab94937ca5f5919a15bdb073ab84fde33bd7c9bda6588562c864611`. The testbench SHA-256 is `7b4ee971147bd461f195a88cb2ca82934092e06c43f77a30ba1c06815ee7169e`.

All six rows and 960 logits were measured. The local control matched the full-logit model for 960 of 960 records with zero mismatches. The profile recorded 960 accuracy records and 960 stream records. Aggregate and both per-length accuracy gates passed. KL is diagnostic only.

| Scope | JSD | TV | KL diagnostic | MaxProbErr | Probability MSE | Raw code sum | Raw mass | Zero codes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggregate | 0.06493209894815062 | 0.2549426262108862 | 3.0556222434870293 | 0.019769354474365897 | 2.75276067468609e-06 | 1558 | 6.0859375 | 498 |
| Length 64 | 0.010408587470232811 | 0.09637615864038064 | 0.2687133582626759 | 0.019769354474365897 | 8.175584106776151e-06 | 781 | 3.05078125 | 76 |
| Length 256 | 0.054523511477917806 | 0.15856646757050555 | 2.7869088852243533 | 0.01431274343179946 | 1.3970548166635744e-06 | 777 | 3.03515625 | 422 |

| Row | Regime | Length | JSD | TV | KL diagnostic | MaxProbErr | Probability MSE | Raw code sum | Raw mass | Zero codes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | normal | 64 | 0.010406583822645414 | 0.09494744145194473 | 0.2687043038806806 | 0.019769354474365897 | 2.452291600928352e-05 | 269 | 1.05078125 | 13 |
| 1 | near-zero | 64 | 1.96463071033216e-06 | 0.0014286046095301954 | 7.857927305002699e-06 | 0.0001243470424275063 | 3.836310649022467e-09 | 256 | 1.0 | 0 |
| 2 | outlier | 64 | 3.9016877065766346e-08 | 1.1257890572486178e-07 | 1.1964546902929606e-06 | 1.1257890575322449e-07 | 3.9590897109836836e-16 | 256 | 1.0 | 63 |
| 3 | normal | 256 | 0.05452159543974882 | 0.1571251841433682 | 2.7869001812556182 | 0.01431274343179946 | 4.1909353697271946e-06 | 265 | 1.03515625 | 167 |
| 4 | near-zero | 256 | 1.8770187622453813e-06 | 0.001441170840932539 | 7.5075416042232155e-06 | 3.054605980790147e-05 | 2.2908016454508536e-10 | 256 | 1.0 | 0 |
| 5 | outlier | 256 | 3.901940673867459e-08 | 1.1258620479625176e-07 | 1.1964271306955818e-06 | 1.1258620480347759e-07 | 9.898366265435396e-17 | 256 | 1.0 | 255 |

The stream had input II=1, per-row output II=1, zero idle input cycles, and zero valid gaps. Inputs occupied cycles 0 through 959. Every row had latency 2 and contiguous outputs. Reset was synchronous active-low. Assertion, clearing, and release cycles were 89, 90, and 91. All row reset flags passed. There were no output overlaps. Physical read-issue and logical output-cycle reports each had zero same-address collisions, zero unread-overwrite collisions, zero invalid reads, zero unsafe reuse, and zero final live entries. They reused 702 addresses. Physical and logical peak live counts were 256 and 257.

The five negative controls were rejected. The coefficient control reported `RTL output differed from the altered coefficient model`. The output control reported `stream probability is misaligned with the accuracy trace`. The gap control reported `stream valid-cycle evidence has gaps or extras; missing=[67] extra=[]`. The reset control reported `stream reset evidence does not prove cleared_inflight_valid`. The collision control reported `row write pointers differ`. The fresh controls SHA-256 was `6b8504dbd813af7357156925bfe4c27cd6cb03e4a00fbbddc2334d34a0df2e55`.

Final mapped resources were 916 LUT4 plus 0 TRELLIS_COMB, 192 TRELLIS_FF, 0 MULT18X18D, and exactly 1 DP16KD. FF, DSP, EBR, and latency gates passed. The three 100.0 MHz routes used seeds 1, 2, and 3 with no `--min-fmax`. Seed Fmax values were 33.46832275390625, 34.06806564331055, and 33.52104949951172 MHz. The median was 33.52104949951172 MHz. The spread was 0.5997428894042969 MHz. One simulation, one synthesis, and three routes were used. Every EDA call had a 60-second timeout.

The independent audit helper stopped before writing `audit.json` because its pre-mapping check counted `$memrd=1` and `$memwr_v2=1` as two memory cells. This was an audit-parser defect, not a second inferred memory. The exact profile synthesis command was rerun independently without the full profile. It reproduced the profile's final counts and netlist SHA-256 `c3f4d729849916b4afdcfad274720143c3eb9573b73531c49b7da35e991f5b76`. The final netlist had one DP16KD, zero MULT18X18D, zero `$mul`, zero `$div`, no LUTRAM, and no FF row-buffer fallback. The 512 by 16 memory inferred as one EBR. The measured LUT miss is final.

## Q-D2 exp_033 fixed-checkpoint token-batch 47 sensitivity failure

Stopped on the first fixed batch at `2026-11-29T18:46:33Z`. The command used the `exp_030` RTL, the fixed `exp_031` checkpoint, weights seed 11, token seed 47, Torch seed 33, and `--training-steps 0`. The profile exited 1. Exact failed gates are `aggregate.perplexity_delta`, `aggregate.top1_agreement`, `gelu.perplexity_delta`, `silu.perplexity_delta`, and `silu.top1_agreement`.

| Scope | Reference perplexity | Quantized perplexity | Perplexity delta | Top-1 agreement | Final hidden cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aggregate | 1082.7172157683 | 1077.0362842255731 | -5.68093154272708 | 0.9642857015132904 | 0.9999340176582336 |
| GELU | 1084.5435538296979 | 1085.1441319801822 | 0.6005781504843526 | 1.0 | 0.9999640583992004 |
| SiLU | 1080.8908777069023 | 1068.9284364709638 | -11.962441235938513 | 0.9285714030265808 | 0.9999039769172668 |

All three cosine gates pass. Five of nine fixed sensitivity gates fail. The fresh diagnostics SHA-256 is `6cffc09a7b16635ae04e9aa1af08974441c5688f058b6cb4991c818a65b01b77`. The source checkpoint SHA-256 is `b940489c8c85cea3c5d7fb07520d4b5186a4c53e0396573d79e2d1bc121481c0`. The preserved output checkpoint SHA-256 is `538b2e0ad7295160d0be3b2124fd59f08a89e8ac4f157d85b300dee34ff2b097`. Its 29 tensors match the source exactly and reproduce weights SHA-256 `687a8b91e8e6ad23ede297462ebe5ea8842ae17029b4d8bddb9917901e466d42`. Training evidence records `source_kind="pretrained_torch_checkpoint"`, `optimizer_steps=0`, and no retraining during quantized evaluation. Tokens SHA-256 is `7e049995fd4ee87949a5132d7db07ad4f3117943f100be4865ad28b967d52aef`. Task SHA-256 is `bbdc00f9dd54fd0acb45bfb67fb3251400ebeaf9d576907d40e368e7a1684ac5`.

The exporter verified 65,536 records per mode and 131,072 interleaved II=1 records with zero idle input cycles, zero valid gaps, latency 2, and all synchronous active-low reset checks. GELU table SHA-256 is `335520fda2ab2e1ef36ee42e19cb119d91a17e846fdd7b52a01fb1697bc66b18`. SiLU table SHA-256 is `2307235e87d12b0bf291299273ba1f8eb344e36374799dfefbac098b660e98ab`. Both match `exp_031` and `exp_030`. The export-report SHA-256 is `a598736fcb826663a18fb46d37ed60cee962012b13a3dd938eac22cf1261d690`.

No threshold, seed, checkpoint, config, table, or RTL changed. No retry ran. Token seeds 83 and 109 were not run. No `metrics.json`, table sidecars, pass summary, ledger row, or failed RTL was published. Diagnostics and the output checkpoint remain in `experiments/exp_033_track_d_unified_q610_token_sweep/batch_47/`. This is one token batch from one checkpoint on one synthetic task, not three independent training runs or production evidence. No three-batch median or stretch verdict exists.
