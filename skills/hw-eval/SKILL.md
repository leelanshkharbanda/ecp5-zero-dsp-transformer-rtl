---
name: hw-eval
description: Run or review ECP5 25k hardware experiments with the immutable measurement oracle. Use when creating RTL candidates, checking exhaustive accuracy, interpreting LUT/FF/DSP/Fmax/latency results, or updating research evidence.
---

# Evaluate hardware experiments

## Before the run

1. Read `AGENTS.md`, `AGENDA.md`, and the latest baseline notes.
2. Source `tools/env.sh` from Bash or Zsh. Use the local CAD suite and Python environment.
3. Choose a new experiment directory. Keep `rtl/`, `tb/`, `reference.py`, and `run.sh` separate from the baseline.
4. Write the falsifiable predicate and both MSE limits before implementing RTL.
5. Add reference and testbench checks first. Keep the FP64 reference independent of the RTL.

## Implement the experiment

1. Use signed Q8.8 for 16-bit single-input operations.
2. Drive all 65,536 input codes. Assert the expected output in the testbench.
3. Emit one TSV record per input with input, output, and observed latency.
4. Measure latency at the pipeline stage where the output first becomes valid. Do not add idle clock edges before sampling.
5. Keep the output live in the netlist. Check that simulation produces input-dependent results.

## Measure

1. Call `tools/measure_hw.py` through the experiment `run.sh`.
2. Pass the top module and explicit active and full MSE limits.
3. Let the oracle enforce the 60-second timeout for every EDA call.
4. Treat a nonzero exit as a failed run. Do not reuse an older `metrics.json`.
5. After exit 0, read the fresh `metrics.json` and verify source hashes, exhaustive coverage, tool versions, target settings, and both error metrics.
6. Confirm that `obj_dir` and VCD files are absent.

## Record evidence

1. Copy hardware and error values verbatim from the same fresh `metrics.json`.
2. Report active and full MSE together. State the unit for latency and Fmax.
3. Treat Fmax as a single routed result unless repeated runs support a spread.
4. Explain unexpected resource counts with simulation coverage and netlist evidence. Rule out removed logic and constant folding.
5. Append the result to `LEDGER.csv` and `decisions.tsv`. Add durable findings to `INSIGHTS.md` and rejected approaches to `DEAD_ENDS.md`.
6. Commit only a passing experiment with fresh metrics and verified cleanup.

## Protect the oracle

`tools/measure_hw.py` is frozen after the baseline. Change experiment code, references, thresholds, and testbenches instead. A proven oracle bug needs a dedicated `tools:` commit followed by a baseline rerun. Never weaken a test, reduce vector coverage, or alter parsing to force a pass.
