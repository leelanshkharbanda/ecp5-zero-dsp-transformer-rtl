# Research agenda

Read `RESEARCH_BRIEF.md` and `AGENTS.md` first. This agenda starts from the six committed activation experiments through `exp_023`. It treats `exp_023` as the verified Track A finalist. It does not treat the uncommitted `exp_017` Softmax result or the rejected RMSNorm candidates as finalists.

## Verified evidence

LUT means `LUT4 + TRELLIS_COMB`. All rows have 0 DSPs, verified II=1, and 1-cycle profile latency. All routes used a 100.0 MHz constraint. Fmax values marked seed 1 have no spread.

| Experiment | LUT | FF | Fmax MHz | Active MSE | Full MSE | MaxAE | DWMSE | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [`exp_010`](experiments/exp_010_gelu_q88_timing_audit/metrics.json) GELU Q8.8 audit | 80 | 34 | 50.976192474365234 median, 1.2273292541503906 spread, seeds 1 to 3 | 4.6883068405997194e-05 | 2.9309071542262345e-06 | 0.024675350701685 | 0.00012650115821159766 | Committed pass |
| [`exp_011`](experiments/exp_011_silu_q88_timing_audit/metrics.json) SiLU Q8.8 audit | 112 | 34 | 49.62779235839844 median, 1.38580322265625 spread, seeds 1 to 3 | 8.594727284559059e-05 | 5.404762947379886e-06 | 0.02754041421009347 | 9.616062486562985e-05 | Committed pass |
| [`exp_013`](experiments/exp_013_unified_gelu_silu_q88/metrics.json) unified Q8.8 aggregate | 162 | 35 | 49.72650146484375, seed 1 | 6.340566563947754e-05 | 3.979695067756521e-06 | 0.02754041421009347 | 0.00010153815827352733 | Committed resource result, above ML-safe MaxAE |
| [`exp_021`](experiments/exp_021_silu_q610_rom_interp/metrics.json) SiLU Q6.10 | 151 | 34 | 57.09392166137695, seed 1 | 1.173643018944515e-06 | 4.207454387702731e-07 | 0.0044251087806624345 | 2.031681253174662e-06 | Committed pass |
| [`exp_022`](experiments/exp_022_gelu_q610_rom_interp/metrics.json) GELU Q6.10 | 123 | 34 | 60.7459602355957, seed 1 | 5.643250445141283e-07 | 1.41089872045349e-07 | 0.004028964062792 | 1.4614000705802626e-06 | Committed pass |
| [`exp_023`](experiments/exp_023_unified_gelu_silu_q610/metrics.json) unified Q6.10 aggregate | 231 | 35 | 55.7196159362793, seed 1 | 8.555946819951857e-07 | 2.7757011366901384e-07 | 0.0044251087806624345 | 1.7056024889937295e-06 | Committed Track A finalist |
| [`exp_025`](experiments/exp_025_unified_gelu_silu_q610_timing_audit/metrics.json) unchanged unified Q6.10 timing audit | 231 | 35 | 55.533958435058594 median, 0.5228424072265625 spread, seeds 1 to 3 | 8.555946819951857e-07 | 2.7757011366901384e-07 | 0.0044251087806624345 | 1.7056024889937295e-06 | Committed pass |

`exp_013` and `exp_023` report aggregate accuracy in this table. Their per-mode values are in `INSIGHTS.md` and the linked metrics. Q8.8 and Q6.10 use different scales and oracle contracts. Do not rank their error values as a direct format comparison.

The ROM-interpolation premise has two measured wins. `exp_021` uses 151 LUTs versus the rejected 318-LUT `exp_020` candidate under the same Q6.10 oracle. `exp_023` uses 231 LUTs versus the 274-LUT standalone sum and the 292-LUT hierarchy-preserved mux control.

## Budget and open gates

Track A allocates 231 LUTs. The strict `<500` target leaves 268 integer LUTs for Tracks B and C. This is budget arithmetic, not a measured integrated total.

Track B has no committed finalist. `exp_017` is an uncommitted near-miss at 502 LUTs, 199 FFs, 0 DSPs, II=1, and `39.37628173828125` MHz on seed 1. It missed the fixed `<500` gate by 2 LUTs. No candidate RTL or metrics were committed. Its shape cannot fit the suite budget after Track A.

Track C has no committed finalist. `exp_016` and `exp_018` failed accuracy. `exp_019` passed vector accuracy and II=1 but used 8191 LUTs and 11 DSPs. Exact products and unrolled division and root remain rejected premises.

Track D has no committed downstream metrics. The single fixed compact probe in `exp_024` failed the predeclared cosine gate in aggregate, GELU, and SiLU scopes. The profile exited 1 and published no metrics or table sidecars, so zero-retraining viability remains unproven. The complete suite has no measured LUT total, no suite-wide 0-DSP proof, and no suite-wide timing sweep. The 0-DSP and II=1 evidence for `exp_023` applies to Track A only.

## Ranked next questions

The former downstream question is answered negative under the fixed compact probe. `exp_024` missed the predeclared cosine gate in all three scopes without publishing metrics or sidecars. The unchanged unified Q6.10 timing question is answered by `exp_025`. The two-pass single-`Log2Exp` Softmax question is now first.

1. Can Softmax remove the concurrent second `Log2Exp` unit instead of retrying the 502-LUT dual-unit shape? The premise is a two-pass row protocol. Store 4-bit log2 codes against a fixed row reference during input, finalize the online max, rebase the stored codes, then normalize through one shared `ALDivision` path at one element per cycle. This attacks the shared-unit bottleneck recorded after `exp_015` and `exp_017`. Fix the 64-row and 256-row accuracy, reset, per-element II=1, and LUT gates before RTL. Row latency is unmeasured.

2. Can RMSNorm remove exact products and unrolled division and root rather than patch them? The premise is block-floating accumulation of 4-bit dynamic-compressed square-LUT codes, followed by one LOD and a small reciprocal-square-root LUT. The candidate must contain no exact wide product, unrolled divider, or root iteration. Fix standard and outlier vector error, 0-DSP, II=1, and LUT gates before RTL. This replaces the rejected exact-bit shape from `exp_019`.

3. Does the integrated A, B, and C suite fit below 500 LUTs with shared control and I/O? Synthesize the real top level only after Tracks B and C have passing candidates. Report total `LUT4 + TRELLIS_COMB`, total DSPs, reset behavior, II=1, and a three-seed timing sweep. The current 231-LUT Track A allocation is not a suite total.

## Closed timing question

`exp_025` routed the byte-identical `exp_023` RTL and testbench at 100.0 MHz with seeds 1, 2, and 3. Seed 1 achieved `55.7196159362793` MHz, seed 2 achieved `55.533958435058594` MHz, and seed 3 achieved `55.196773529052734` MHz. The median is `55.533958435058594` MHz and the spread is `0.5228424072265625` MHz. One simulation and one netlist served all three routes. No `--min-fmax` predicate was declared. The fresh profile records no critical path, so the audit does not name the ROM/interpolation datapath as the timing limiter.
