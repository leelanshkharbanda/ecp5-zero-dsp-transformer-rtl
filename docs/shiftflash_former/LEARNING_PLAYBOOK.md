# Path B Hands-On Learning & Build Playbook
### *How to Build **ShiftFlash-Former** in 12 Weeks So You Actually Master AI Hardware (and Ace Silicon/FPGA Interviews)*

> [!IMPORTANT]
> **The Golden Rule of This Playbook:** Never let an AI run on autopilot for 36 hours again. To get BOTH a publishable paper **and** real job-market leverage (NVIDIA, Google Silicon/TPU, AMD, Qualcomm, Apple, Synopsys, HFT FPGA), **YOU** must own the mental model, the hand math, the core RTL, the waveforms, and the timing reports. AI acts strictly as your **Socratic tutor, hostile verification engineer (DV adversary), and script/boilerplate assistant**.

---

## 1. Division of Labor: What YOU Do vs. What AI Does

| Activity | YOU (Human Engineer) | AI (Co-Pilot) |
| :--- | :--- | :--- |
| **Algorithm & Fixed-Point Math** | Derive bit-widths, radix points, overflow guards, and BRAM sizes on paper first. | Check your algebra, write Python sweep plots, stress-test edge cases. |
| **Core RTL (`rtl/common`, `rtl/non_gemm`, `rtl/gemm`)** | Write every core SystemVerilog module yourself (`skid_buffer`, `lod_unit`, `rmsnorm_0dsp`, `flash_attn_shift_0dsp`, `dsp_packed_mac_pe`). | Review your code for synthesis traps (inferred latches, DSP leakage, CDC/reset bugs); explain primitives (`DSP48E2`, `CCU2C`). |
| **Verification (DV & Formal)** | Write your first `SymbiYosys` formal properties & read **GTKWave** waveforms on every bug. | Act as a **hostile DV engineer** — generate nasty randomized backpressure/reset/overflow testbenches to try to break your RTL! |
| **Synthesis, P&R & Timing Closure** | Read the actual `nextpnr-ecp5` and Vivado timing reports; decide *where* to add pipeline stages or break fanout. | Write Tcl/Makefile automation scripts and parse utilization JSONs. |
| **PyTorch & Paper Writing** | Interpret every ablation table, explain *why* perplexity or Fmax moved, draft key sections. | Automate HuggingFace/WikiText-2 sweep runners, LaTeX tables, and matplotlib figures. |

---

## 2. Day-1 Free Toolchain Setup (100% Zero License Cost!)

Install these on your Linux/macOS workstation (or Ubuntu WSL2 on Windows):

1. **Open-Source FPGA + Formal Verification Stack (`OSS CAD Suite`):**
   - Download the prebuilt tarball from `https://github.com/YosysHQ/oss-cad-suite-build/releases` (includes **`verilator`**, **`yosys`**, **`nextpnr-ecp5`**, **`sby` (SymbiYosys)**, **`z3`**, **`gtkwave`** all in one directory!).
   - *Why it matters:* 2-second compile/sim/formal loops — 50× faster than waiting on Vivado GUI for day-to-day RTL debugging.
2. **Industry FPGA Stack (`AMD Vivado ML Standard Edition` — FREE for Kria KV260 `XCK26` & all 7-Series!):**
   - Download **Vivado ML Standard Edition (2025.2 / 2026.1)** from AMD. Select **Kria SOM (`XCK26`)** and **7-Series** devices during install.
   - *Note:* Do **not** pick `ZCU102` (`XCZU9EG`) unless your university gives you an Enterprise license (`$4,395`); **`Kria KV260` (`XCK26`) is 100% free** and is the exact board used by `TeLLMe v2`, `PD-Swap`, and `Hummingbird`!
3. **Open-Source ASIC Cross-Check (`IIC-OSIC-TOOLS` Docker — FREE):**
   - Single Docker pull (`github.com/iic-jku/IIC-OSIC-TOOLS`) includes **OpenROAD / LibreLane** + **`Sky130`** & **`ASAP7` (7nm predictive PDK)** for ASIC area ($\mu\text{m}^2$) and power (`mW`) tables.
4. **Python ML Stack:**
   - `python3 -m venv .venv && pip install torch transformers datasets accelerate matplotlib pytest` (CPU-only PyTorch is completely fine for `SmolLM2-135M` WikiText-2 evaluation — runs in a few minutes!).

---

## 3. The 12-Week Build & Learning Roadmap

### Phase 1 (Weeks 1–2): Fix the Past, Master AXI4-Stream & Formal Verification
*Goal: Own the existing codebase, fix every audit bug, and master the #1 hardware interview topic (`valid`/`ready` + formal proofs).*

- **Week 1 — Starter Exercises (Do These Right After Waking Up!):**
  1. **Code Reading & Block Diagram:** Open [`unified_gelu_silu_q610.sv`](../../experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv) and sketch its 3 register stages by hand on paper. Trace the exact bit-slices (`magnitude[12:7]`, `magnitude[6:3]`).
  2. **Catch & Fix the Real Bug:** Look at lines 238–257. Write a **1-cycle reset pulse test** in Verilator, open the `.vcd` in **GTKWave**, and watch the phantom `valid_out = 1` leak out after reset! Move `valid_stage2 <= valid_stage1;` inside the `else` branch, re-run, and confirm `"$sdff": 3` in Yosys.
  3. **Your First Formal Proof (`SymbiYosys`):** Write a 15-line `.sby` + SVA wrapper proving `assert(!valid_out)` on the cycle after ANY 1-cycle `!rst_n` pulse across *all possible input histories* (not just one testbench!).
  4. **Fix Honest Accounting:** Update resource parsing to read `nextpnr-ecp5 --report` (`TRELLIS_COMB` = true `LUT4 + 2*CCU2C`) so you never undercount area again.
- **Week 2 — Master Backpressure & Handshakes:**
  1. Write **`rtl/common/axis_skid_buffer.sv`** from scratch (2-entry skid buffer breaking combinational `tready` loops while maintaining `II = 1`!).
  2. Formally prove AXI4-Stream protocol compliance in `SymbiYosys`: no data loss, no duplication, `tvalid`/`tdata` stability under arbitrary `tready` stalls.
  3. Wrap your fixed `exp_030` core into **`rtl/non_gemm/silu_gelu_q610_axis.sv`** with full `valid`/`ready` backpressure + the 1-bit outlier shift guard, and let AI attack it with a 50%-stall randomized Verilator testbench.

> **Interview Skill Unlocked:** *"Design a zero-bubble `valid`/`ready` pipeline stage (skid buffer) without a combinational path from `m_ready` to `s_ready`, and prove it doesn't deadlock."* — Literally the #1 most-asked RTL interview question at NVIDIA, Apple, AMD, and Qualcomm!

---

### Phase 2 (Weeks 3–4): Real Pretrained LLM Validation (ML Systems Co-Design)
*Goal: Prove zero-retraining viability on REAL weights (`SmolLM2-135M` on WikiText-2) BEFORE building the big system RTL.*

- **Week 3 — Baseline & Activation Outliers:**
  1. Fix the `block.mlp.act` bug (and add Llama/SmolLM2 hook support for `layer.mlp.act_fn`, `layer.input_layernorm`, `layer.post_attention_layernorm`, and `layer.self_attn`).
  2. Run **`SmolLM2-135M`** (FP16 baseline) on the full **WikiText-2** test split and record exact baseline perplexity.
  3. Plot histograms of real `SmolLM2-135M` pre-SiLU, pre-RMSNorm, and $QK^T$ score distributions across all 30 layers! Check the 99.99th percentile vs `Q6.10` ($\pm 32$).
- **Week 4 — End-to-End Bit-Exact Non-GEMM Ablation Table (Paper Table 1!):**
  1. Plug our exact integer algorithms from [verify_path_b.py](file:///home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5372ce94-1543-4c8b-8408-632ec8458ae3/scratch/verify_path_b.py) into `SmolLM2-135M` (and `Qwen2.5-0.5B`) one operator at a time, then all together + W4A8/W8A8 weights:
     - FP16 Baseline → + `0-DSP SwiGLU` → + `0-DSP RMSNorm` → + `0-DSP Shift-Rescaled FlashAttention` → + `W4A8` GPTQ weights.
  2. Sweep `F_BITS ∈ {4, 5, 6}` and `R_BITS ∈ {5, 6}` to lock the **exact minimum bitwidths** that keep WikiText-2 $\Delta\text{PPL} \le 0.15$ with zero retraining!

> **Interview Skill Unlocked:** *"How do activation outliers affect INT8/fixed-point LLM quantization, and how do you build a bit-exact software golden model before writing RTL?"* — Core skill for AI Architect / ML Hardware Co-Design roles!

---

### Phase 3 (Weeks 5–7): Build the Zero-DSP Fused Non-GEMM Pipeline (Core RTL)
*Goal: Write clean, pipelined, timing-closed SystemVerilog for the shared LOD, Streaming RMSNorm, and Shift-Rescaled Online FlashAttention.*

- **Week 5 — Shared `lod_unit.sv` + `rmsnorm_0dsp.sv`:**
  1. Write a parameterized 32-bit tree-structured Priority Encoder **`lod_unit.sv`** (binary tree LOD — way faster Fmax than a linear `for`-loop chain!).
  2. Write **`rmsnorm_0dsp.sv`** (Pass 1: replay BRAM write + 32-entry dynamic-compressed $x^2$ LUT + accumulator + 4-term shift-add $1/576$; Compute: shared LOD + 128-entry parity-split `rsqrt` ROM; Pass 2: Radix-4 Booth shift-add normalize).
  3. Verify bit-exactness against `verify_path_b.py` across all 6 regimes + random `tready` stalls + `SymbiYosys` reset proof. Synthesize on both ECP5 (`0 DSPs`) and Vivado KV260 (`0 DSP48E2`, target `>= 250 MHz`).
- **Week 6–7 — `flash_attn_shift_0dsp.sv` + `rope_quarterwave_0dsp.sv`:**
  1. Write **`flash_attn_shift_0dsp.sv`** implementing our Integer-Ceiling Base-2 Shift-Rescaled Online Softmax:
     - 4-term shift-add $\log_2 e$ converter → tile max & integer ceiling $M_{\text{tile}}$ → $\Delta M = M_{\text{new}} - M_{\text{old}}$ → **exact right barrel-shift rescaler** for $l_{\text{acc}}$ and $O_{\text{acc}}$ → 32-entry $2^{-f}$ LUT → end-of-row shared LOD + 64-entry $1/m_l$ ROM!
  2. Write **`rope_quarterwave_0dsp.sv`** (64-entry quarter-wave sine ROM + quadrant sign/mirror logic → eliminates 256 KB of RoPE BRAM!).
  3. Read the real **Vivado timing report (`report_timing_summary`)** and **ECP5 critical path (`nextpnr-ecp5 --report`)**. Practice manual **retiming/pipelining** to close timing cleanly at **250 MHz on KV260** (`WNS >= 0.0 ns`)!

> **Interview Skill Unlocked:** *"Walk me through a real timing violation you encountered in synthesis/P&R, how you diagnosed whether it was logic depth vs. routing/fanout, and how you closed timing."* — Guaranteed question in every ASIC/FPGA design interview!

---

### Phase 4 (Weeks 8–10): Tiled DSP-Packed GEMM Engine & Full Fused Block Integration
*Goal: Connect the 100%-DSP matrix engine to the 0-DSP non-GEMM pipeline with ping-pong BRAMs so intermediate tensors NEVER leave the chip!*

- **Week 8 — DSP-Packed Matrix Engine (`dsp_packed_mac_pe.sv` + `tiled_gemm_array.sv`):**
  1. Learn **Xilinx DSP48E2 INT8 Dual-MAC Packing** (packing two `INT8 × INT8` multiplies into one `27×18` DSP48E2 pre-adder + multiplier — doubles your TOPS per DSP! Classic technique from Xilinx WP486 & `FSD-Acc` 2026).
  2. Write a clean parameterized tiled MAC array (`M × N` PEs, supporting W4 group-32 on-the-fly unpacking + INT8 activations) + **`pingpong_bram.sv`** double-buffer controller.
- **Week 9 — Top-Level Fused Streaming Transformer Block (`shiftflash_block_top.sv`):**
  1. Write **`transformer_block_ctrl.sv`** (clean hierarchical FSM stepping through: `RMSNorm1 → QKV+RoPE → Tiled Shift-FlashAttention (QK^T → Online Softmax → PV, zero DDR writes!) → W_O + Residual → RMSNorm2 → Interleaved Gate/Up + SwiGLU → W_down + Residual`).
  2. Run a **full 1-layer Verilator end-to-end simulation** feeding real `SmolLM2-135M` Layer-0 weights and tokens, checking **bit-exact agreement** between your SystemVerilog top-level and your PyTorch golden model!
- **Week 10 — Multi-Target Post-P&R Characterization:**
  1. Run full place-and-route & power estimation on:
     - **AMD Kria KV260 (`XCK26`)** via free Vivado ML Standard (target `250 MHz`, full `CLB LUT`, `FF`, `DSP48E2`, `BRAM36`, `URAM`, `WNS`, `W`).
     - **Lattice ECP5-25K / ECP5-85K** via OSS CAD Suite (3-seed median Fmax + true `TRELLIS_COMB`!).
     - **ASAP7 (7nm) / Sky130 ASIC** via `IIC-OSIC-TOOLS` OpenROAD for the Non-GEMM Engine ($\mu\text{m}^2$, MHz, mW).
  2. Run a cycle-accurate DDR bandwidth simulator (modeling KV260's 19.2 GB/s 4-port AXI DDR4, comparing fused vs unfused traffic across $N = 128 \dots 2048$!).

> **Interview Skill Unlocked:** *"Explain double-buffering, roofline analysis, DSP packing, and why fusing FlashAttention on-chip shifts an accelerator from memory-bound to compute-bound."* — That is Staff-level AI Accelerator Architecture thinking!

---

### Phase 5 (Weeks 11–12): Paper Writing, Artifact Packaging & Open-Source Release
*Goal: Turn your verified work into a crisp, submission-ready **FPL 2027** (or **ICFPT 2027 / IEEE TCAS-I**) paper + portfolio-defining GitHub repo.*

- **Week 11 — Ablations & Figures:**
  - Figure 1: Roofline & DDR traffic reduction plot (`SmolLM2-135M` $N=128 \dots 2048$: Unfused vs. ShiftFlash-Former, showing the KV260/ZCU102 ridge crossing!).
  - Figure 2: Clean microarchitecture diagram showing 100% DSP partitioning + shared LOD/ROM.
  - Table 1: End-to-end WikiText-2 perplexity ablation (`SmolLM2-135M` & `Qwen2.5-0.5B`) across bitwidths (`F`, `R`, `C`).
  - Table 2: Multi-target post-P&R hardware breakdown (ECP5, KV260, ASAP7) + honest apples-to-apples SOTA comparison against `TeLLMe v2`, `PD-Swap`, `Hummingbird`, `LlamaF`, `MEADOW`, `QUARK`, `SOLE`.
- **Week 12 — Polish, Reproducible Artifact & Submission:**
  - Clean GitHub repository with 1-command `make verify` (Verilator + SymbiYosys + Python golden model) — **Artifact Evaluation Badge** ready (FPL & ACM FPGA love artifact badges, AND hiring managers *will* click your GitHub link!).

---

## 4. Your Immediate First Session Tomorrow (60 Minutes)

When you wake up, tell me **"Start Week 1, Step 1"** and we will:
1. Walk through [`unified_gelu_silu_q610.sv`](../../experiments/exp_030_unified_gelu_silu_q610_pipelined_rescue/rtl/unified_gelu_silu_q610.sv) together like a real design review until every line makes total intuitive sense.
2. Have **you** pinpoint and fix the `valid_stage2` reset bug, write a 1-cycle reset check + first `SymbiYosys` formal assertion, and get your local OSS CAD Suite + Vivado ML Standard environment running cleanly.
