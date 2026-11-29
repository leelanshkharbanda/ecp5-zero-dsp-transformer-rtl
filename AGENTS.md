# Hardware Research Charter (AGENTS.md)

## Mission
Execute the converged research thesis in `RESEARCH_BRIEF.md`: design, verify, and empirically characterize a **Zero-DSP, Zero-Retraining Transformer Non-GEMM Micro-IP Suite** on Lattice ECP5-25K (via OSS CAD Suite: Verilator, Yosys `synth_ecp5`, `nextpnr-ecp5`) spanning:
1. **Track A:** ML-safe unified `GELU`/`SiLU` cores (Q6.10 vs. Q8.8, DWMSE + `MaxAE <= 5e-3`).
2. **Track B:** Multiplier-free, log-domain `E2Softmax` (`Log2Exp` + online max + `ALDivision` ablations).
3. **Track C:** Zero-DSP streaming `RMSNorm` (4-bit dynamic-compression `x^2` LUT + LOD `1/sqrt(v)`).
4. **Track D:** Downstream PyTorch bit-exact sensitivity validation of winning RTL blocks.

## Installed Skill Stacks
Both **pstack** and **mattpocock/skills** are installed. Inspect exact local names/prefixes and apply:
- `pstack`: `/poteto-mode` (`Prove It Works`, `Explain the Number`, `Build the Lever`, `Exhaust the Design Space`, `Attack the Premise`), `show-me-your-work` (`decisions.tsv`), `unslop` (`notes.md`, `INSIGHTS.md`).
- `mattpocock/skills`: `tdd` (test-first oracle profiles & negative controls), `diagnosing-bugs` (gated 3-attempt debugging), `retro` (periodic hygiene).
- **Autonomy override:** Never block on interactive interview skills (`grill-me`, `wayfinder`) or pause to ask permission between experiments.

## Orchestration & Context Discipline
- Main agent acts strictly as a **thin Research Orchestrator**: never write/debug Verilog or read raw Verilator/Yosys/nextpnr logs in the main thread.
- Delegate every experiment, oracle profile addition, and synthesis pass to a **fresh subagent** returning only a 5-line structured summary (`status`, `exp_id`, `commit`, `metrics`, `takeaway`).

## Exploration & Breadth Discipline
- **Max-3 Rule:** Never run more than 3 consecutive refinements on the same operator and number format. Every 4th experiment must pivot to a different track (A/B/C/D), a new number format (`Q6.10`/`Q5.11`), multi-op sharing, or a controlled timing/accuracy ablation.
- **Versioned Oracle Profiles:** Keep `tools/measure_hw.py` immutable for existing Q8.8 single-input contracts. To support `Q6.10`, mode-selected multi-op cores, streaming `E2Softmax`, or vector `RMSNorm`, add new immutable profiles under `tools/profiles/<profile_name>.py` in a dedicated `tools:` commit, TDD-verified on a simple baseline first, and record `profile_name` + `oracle_sha256` in `LEDGER.csv`.

## Non-Negotiable Hardware & Anti-Slop Rules
- **Measured numbers only:** Every LUT (`LUT4 + TRELLIS_COMB`), FF, DSP, Fmax (MHz), latency, MSE, DWMSE, and MaxAE written anywhere must come verbatim from a fresh `metrics.json` produced by the verified oracle.
- **Mandatory `II = 1` streaming + reset:** Every pipelined RTL module must include synchronous `rst_n` clearing `valid_out`. Every testbench must run BOTH accuracy verification (exhaustive 65,536 codes for 16-bit single-input ops; fixed seeded vectors including near-zero/outlier regimes for streaming/vector ops) AND a **back-to-back `II = 1` streaming pass** (1 new input every clock cycle with no idle draining) to catch stage-alignment hazards.
- **Honest timing pressure:** Default `nextpnr-ecp5` constraint is `--freq 100.0` (report achieved Fmax without rejecting routes below 100 MHz unless a candidate explicitly targets a speed predicate). Any finalist speed claim requires a **3-seed sweep** (`seeds 1, 2, 3`) reporting median and spread.
- **Dual-range + ML-aware accuracy:** Always report `active_MSE` (`[-8, +8]`), `full_MSE`, `active_max_abs_error`, and Gaussian-PDF-weighted `active_DWMSE` (`sigma = 1.5`). Never weaken limits or narrow test ranges after seeing a run.
- **Rule A, Quantization-Floor Feasibility Check:** Before declaring any accuracy threshold for a quantized output format, run exact FP64 ground truth rounded to the target output format through the oracle and verify it passes every gate with comfortable headroom. A gate that rejects exact FP64 rounded to the declared output format is a proven oracle math bug, not a candidate rejection.
- **Rule B, Separate Hard Safety Gates from Stretch Targets:** Bit-exactness/accuracy, `rst_n`, II=1, 0 DSPs, and resource ceilings are hard gates. Never use an arbitrary ungrounded stretch target such as >=95 MHz as a hard deletion cliff when a candidate passes every hard gate and strictly dominates the committed finalist on area and/or speed. Preserve and commit such Pareto winners with the stretch target reported as unmet.
- **Clean Git & real SHAs:** Only commit verified passing experiments (`run.sh` exit 0 + fresh `metrics.json`). Delete `obj_dir/` and `*.vcd` before committing. Stamp real Git short SHAs into `LEDGER.csv` (never leave `commit=none`) via a small post-commit helper or amend step. Hard 60s timeout per EDA tool call.
