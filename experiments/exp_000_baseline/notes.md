# Baseline notes

## What ran

`experiments/exp_000_baseline/run.sh` ran the frozen oracle against a signed 16-bit Q8.8 ReLU. The RTL registers the input, then registers the ReLU result. The testbench checks every signed input code and emits the observed pipeline latency.

The run exited 0. These values come verbatim from the fresh `experiments/exp_000_baseline/metrics.json`.

| Metric | Measured value |
| --- | --- |
| LUT | 0 |
| FF | 31 |
| DSP | 0 |
| Fmax | 401.92926025390625 MHz |
| Latency | 2 cycles |
| Active MSE | 0.0 |
| Full MSE | 0.0 |

Simulation covered 65,536 unique inputs and produced 32,768 unique outputs. Both maximum absolute errors are 0.0. The target is ECP5-25K, CABGA381, a 25.0 MHz constraint, and nextpnr seed 1.

## Explain the number

The zero LUT count is a mapped result, not a missing measurement. Exhaustive simulation exercises every input and produces input-dependent outputs. Total logic removal or constant folding cannot explain that behavior. The mapped design also retains 31 FF.

The internal input register creates a register-to-register timing path. This lets nextpnr report an achieved frequency. The earlier output-register-only version had no interior timing path and correctly failed the oracle.

Latency is 2 cycles because the testbench samples the ReLU result after the second clock edge. The trace records that latency for every vector. Extra idle edges do not contribute to the reported value.

Fmax is one place-and-route result for the recorded package, constraint, and seed. It is not a comparative speed claim. No run-to-run spread was collected, so the baseline supports workflow validation only.

## Debugging record

The first run failed because the testbench expected an extra pipeline stage that the RTL did not contain. The testbench was corrected to sample the actual stage.

The second run reached place-and-route but produced no achieved frequency. The design had no interior timing path. An input register was added, and the testbench again checked the resulting pipeline depth.

The third run passed. The oracle did not change during these attempts.

A separate test-first check found that `tools/env.sh` resolved the wrong root when sourced from Zsh. The script now resolves its own path in Bash and Zsh. The new regression test failed before the fix and passes after it.

## Reproduction

Run `bash experiments/exp_000_baseline/run.sh` from any directory. The script sources `tools/env.sh`, regenerates `metrics.json`, checks exhaustive coverage and zero error, and removes `obj_dir` and VCD files on success.

The frozen oracle SHA-256 is `d2c35629ad0fc1f7679d7808c0abe3cb3ac608a9a2bb791e9c0b114493fe3ec9`.
