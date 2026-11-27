# Dead ends

## Output-register-only timing baseline

An output-register-only ReLU left no interior timing path. nextpnr reported no achieved frequency. The baseline now includes an input register. Do not use input-to-register and register-to-output paths alone to validate timing.

## Extra idle edges as latency

Waiting through extra clock edges before sampling inflated the apparent pipeline depth. The testbench now samples where the output first becomes valid and checks that it remains stable.

## Bash-only environment lookup

Using `BASH_SOURCE` made `tools/env.sh` resolve the wrong root when sourced from Zsh. A regression test now runs the script from Bash and Zsh outside the project directory.

## Exact Q8.8 reciprocal premise
Rejected: the unfinished implementation reached 522 LUTs; Softmax/Norm must pivot to log-domain `E2Softmax` and dynamic-compressed `RMSNorm` per `RESEARCH_BRIEF.md`.
