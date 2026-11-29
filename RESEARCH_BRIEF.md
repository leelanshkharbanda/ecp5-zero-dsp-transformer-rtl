# Converged Hardware Research Brief: Zero-DSP Transformer Non-GEMM Datapaths on ECP5-25K

This brief synthesizes primary-source hardware literature (2021–2026) and a quantitative audit of `exp_000`–`exp_009` in this repository. Read this before proposing new experiments so the campaign starts from 2026 state-of-the-art rather than rediscovering known traps.

## 1. Where This Repo Stands—and Three Critical Findings

Across `exp_000`–`exp_009`, the campaign independently discovered **correction-domain folding** (`GELU(x) = ReLU(x) - c(|x|)` and `SiLU(x) = ReLU(x) - c(|x|)`), pushing DSP-free Q8.8 activations down to **79 LUTs** (`exp_008` GELU) and **113 LUTs** (`exp_009` SiLU) at 2-cycle latency. That algebraic decomposition is isomorphic to the exact even-residual identity formalized in [Hu (2026, arXiv:2610.00049v1)](https://arxiv.org/html/2610.00049v1): `SiLU(x) - x/2 = x * (sigma(x) - 1/2)`.

However, cross-referencing `LEDGER.csv` against real Transformer sensitivity literature exposes **three critical blind spots**:

1. **Both `exp_008` (MaxAE `0.0247`) and `exp_009` (MaxAE `0.0275`) sit ABOVE the real ML degradation cliff.**
   - In [I-BERT (arXiv:2101.01321v3)](https://arxiv.org/html/2101.01321v3) and [I-ViT (arXiv:2207.01405v4)](https://arxiv.org/html/2207.01405v4), even `L_inf = 0.018` (`i-GELU`) causes **-0.86% Top-1 drop on DeiT-B** and **-0.91% on Swin-S** without retraining.
   - In [Hu (2026, arXiv:2610.00049v1)](https://arxiv.org/html/2610.00049v1), `MaxAE ~ 0.020` on SiLU causes severe perplexity blowup on dense SwiGLU LLMs (Qwen2.5-7B) unless curvature and asymptotic tails are tightly controlled.
   - Safe zero-retraining drop-in regimes in [ISPA (2025)](https://www.mdpi.com/2079-9292/14/9/1825) and [Uni-SFU (arXiv:2608.11577v1)](https://arxiv.org/html/2608.11577v1) require **`MaxAE <= 5e-3`** (ideally `<= 2e-3`).

2. **Uniform MSE over `[-8, +8]` is the wrong proxy metric, and Q8.8 wastes 4 integer bits.**
   - [DAPA (DAC 2026, arXiv:2603.19338v1)](https://arxiv.org/html/2603.19338v1) proved that uniform MSE has only `r = 0.230` Pearson correlation with GPT-2 perplexity (a 16-segment uniform-MSE PWL degraded GPT-2 from `29.37 -> 36.50` PPL, `+7.13`), whereas **activation-PDF-weighted DWMSE** (placing knots at inverse-CDF quantiles near `[-2.5, +2.5]`) achieved `r = 0.903` and **+0.10 PPL (`29.47`)** in Fix16 (`Q7.9`).
   - Exact quantization-floor analysis for 16-bit signed fixed-point GELU:
     - `Q8.8` (`[-128, +128]`, LSB `0.00391`): rounding-floor MaxAE `0.00195`, MSE `9.35e-7`
     - `Q6.10` (`[-32, +32]`, LSB `0.00098`, used by [CAMTA 2026](https://arxiv.org/html/2608.02988v1)): rounding-floor MaxAE `0.00049`, MSE `5.99e-8` (**16x lower floor**)
     - `Q5.11` (`[-16, +16]`, LSB `0.00049`): rounding-floor MaxAE `0.00024`, MSE `1.58e-8` (**59x lower floor**)

3. **Do NOT build a 500+ LUT exact Q8.8 reciprocal divider for Softmax/Norm.**
   - `exp_010` hit 522 LUTs trying to compute exact `1/x` in Q8.8. State-of-the-art Transformer hardware eliminates explicit division entirely by moving Softmax into the **base-2 log domain** ([Softermax](https://arxiv.org/html/2103.09301v1), [SOLE](https://arxiv.org/html/2510.17189v1)) and using **4-bit dynamic compression + small `x^-0.5` LUT** for normalization ([SOLE](https://arxiv.org/html/2510.17189v1)).

---

## 2. SOTA Hardware Benchmarks & Exact Mathematical Identities to Exploit

### A. Unified & Symmetry-Folded Activations (`GELU`, `SiLU`, `SwiGLU`)
- **Benchmarks to beat/compare against:**
  - [ISPA-8 / ISPA-16 (Electronics 2025)](https://www.mdpi.com/2079-9292/14/9/1825): BF16 odd-symmetry PWL on `erf(x/sqrt(2))` over `[0, 3]` -> **295 / 337 LUTs, 0 DSPs, 450 MHz, 2 cycles**, MaxAE `2.74e-5` / `1.07e-5` (`<= 0.03%` ViT Top-1 loss).
  - [DAPA `D(16)` (DAC 2026, arXiv:2603.19338v1)](https://arxiv.org/html/2603.19338v1): Quantile-knot WLS PWL in Fix16 -> **401 LUTs, 100 FFs, 1 DSP, 200 MHz, 4 cycles** (`+0.10` GPT-2 PPL).
  - [GRAU (arXiv:2602.22352v3)](https://arxiv.org/html/2602.22352v3): Multiplier-free PoT/APoT-slope PWL across SiLU/GELU/Sigmoid -> **270–458 LUTs, 0 DSPs, 250 MHz**.
  - [NN-LUT (arXiv:2112.02191v1)](https://arxiv.org/html/2112.02191v1): Unified 16-entry PWL LUT across GELU/Softmax/LayerNorm (`2.6x` smaller than I-BERT at 7nm), but [NLI (ICLR 2026, arXiv:2602.02988)](https://arxiv.org/pdf/2602.02988) warns that wide LLM outlier domains (`[-150, 150]`) require exact asymptotic tail pass-through (`y = x` / `y = 0`) so curvature knots stay concentrated in `[-6, +6]`.
- **Key algebraic identities:**
  - Exact even residual: `GELU(x) = ReLU(x) - c_g(|x|)` (tail zero for `|x| >= 4`); `SiLU(x) = ReLU(x) - c_s(|x|)` (tail zero for `|x| >= 6`).
  - `SwiGLU(x, g) = SiLU(x) * g` — fusing or sharing sign/shift-add structure avoids redundant register stages.

### B. Multiplier-Free, LUT-Free Log-Domain Softmax ([SOLE `E2Softmax`, arXiv:2510.17189v1](https://arxiv.org/html/2510.17189v1))
SOLE achieves **3.04x energy efficiency and 2.82x area efficiency over Softermax** with **<0.2% avg INT8 accuracy drop and zero retraining** using two shift-add primitives:
1. **`Log2Exp` (for `x <= 0` after subtracting running max):**
   - `1 / ln(2) ~= 1.4375 = 1 + 1/2 - 1/16`
   - `Log2Exp(x) = -round(x + (x >> 1) - (x >> 4))` -> quantized to **4-bit unsigned integer `k_y`** (compressing intermediate Softmax buffer 4x vs. 16-bit!).
2. **Approximate Log-Based Division (`ALDivision`):**
   - Write the accumulated sum `S = 2^k_s * (1 + s)` via a **Leading-One Detector (LOD)** where `k_s` is the leading-one index and `q(s) in {0, 0.5}` is the single bit immediately below the leading one.
   - Unbiased approximation: `Q_y / S ~= 2^-(k_y + k_s + 1) * (1.636 - q(s))`, which reduces to a **2-to-1 mux selecting `{0.818, 0.568}` followed by a right barrel-shift by `(k_y + k_s)`**! Zero multipliers, zero dividers, zero LUTs.
   - **Open hardware research question:** Does extending `q(s)` from 1 bit (2-way mux) to 2 bits (4-way mux) or 3 bits on ECP5 LUT4s cut Softmax KL-divergence/MSE dramatically for <25 extra LUTs?

### C. Zero-DSP Streaming Normalization ([SOLE `AILayerNorm`, arXiv:2510.17189v1](https://arxiv.org/html/2510.17189v1) & [I-BERT](https://arxiv.org/html/2101.01321v3))
SOLE achieves **3.86x energy efficiency and 3.32x area efficiency over NN-LUT** for normalization by eliminating wide squaring multipliers:
1. **Dynamic 4-bit Compression for `x^2`:** Compress unsigned 8-bit `|x|` to 4 bits (`y = clip(round(x / 2^4), 0, 15)` if `x[7:6] != 0`, else `clip(round(x / 2^2), 0, 15)` with 1-bit shift flag `s`). Compute `y^2` via a **16-entry LUT** (zero multipliers!) and decompress via `y^2 << (4s + 4)` — inducing only **0.2% error on `E(x^2)`** and **0.4% on standard deviation**.
2. **Leading-One `x^-0.5` Unit:** Extract the leading-one exponent `e` of mean-square `v = 2^e * m` (`m in [1, 2)`), shift out `e >> 1` (handling odd/even `e` with a `1/sqrt(2)` factor), and evaluate `m^-0.5` with a tiny 16–32 entry LUT or 1-step PWL.

---

## 3. Converged Research Thesis & Post-Endsem Target

**Thesis:** Build and empirically characterize a **Complete Zero-DSP, Zero-Retraining Transformer Non-GEMM Micro-IP Suite on Lattice ECP5-25K** — targeting **<900 total LUT4 + TRELLIS_COMB, 0 DSPs, <=2 DP16KD EBRs, `II = 1` streaming throughput, and >=100 MHz P&R pressure** across three coupled blocks:

1. **Track A — ML-Safe Unified `GELU`/`SiLU` Core (`Q6.10` & `Q8.8`):** Close the MaxAE gap (drive `MaxAE <= 5e-3`, report DWMSE alongside uniform MSE) and prove whether one mode-selected `GELU`/`SiLU` core beats separate cores in total LUTs + Fmax.
2. **Track B — Log-Domain `E2Softmax` Streaming Unit:** Replace exact Q8.8 reciprocal with `Log2Exp` + online running-max normalization + `ALDivision` (1-bit vs. 2-bit `q(s)` ablation).
3. **Track C — Dynamic-Compressed Streaming `RMSNorm`:** 4-bit dynamic-compression `x^2` LUT + LOD-based `1/sqrt(v)` unit evaluated on 64-element vectors (including outlier channels).
4. **Track D — Downstream PyTorch Sensitivity Check:** Export the exact Verilator bit-level lookup tables of the winning Track A/B/C modules and verify real accuracy/perplexity impact on a trained compact Transformer or an already-local pretrained checkpoint, confirming zero-retraining viability.

### Mid-campaign v2 suite budget

| Track | LUT4 + TRELLIS_COMB allocation | DSP allocation | DP16KD allocation | Required throughput |
| --- | ---: | ---: | ---: | --- |
| A, unified Q6.10 | <=245 | 0 | 0 | II=1 |
| B, E2Softmax | <=320 | 0 | <=1 | II=1 |
| C, RMSNorm | <=340 | 0 | <=1 | II=1 |
| Integrated A+B+C | <900 | 0 | <=2 | II=1 |

LUT means `LUT4 + TRELLIS_COMB`. EBR means the final Yosys `DP16KD` cell count. These are predeclared gates, not measured integrated results. The v2 streaming profiles record LUT, FF, DSP, EBR, timing, and latency together and publish `diagnostics.json` on accuracy or resource misses.

The measured Track A finalist remains 231 LUTs from `exp_023`, re-audited unchanged by `exp_025`. Current arithmetic is `231 + 320 + 340 = 891`, leaving 8 LUTs below the strict `<900` suite cap. If Track A regrows to its 245-LUT allocation, the nominal sum becomes 905 and shared control must remove at least 6 LUTs to reach 899 or less.

The historical 502-LUT dual-unit Softmax near-miss remains uncommitted evidence. It is not a finalist under the new 320-LUT Track B allocation, not because the retired `<500` total-suite cap still applies. Historical measurements elsewhere in this brief remain unchanged.
