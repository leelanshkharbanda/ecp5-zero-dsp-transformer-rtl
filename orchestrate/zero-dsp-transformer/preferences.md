# Standing orders

1. Work only in `/Users/leelanshkharbanda/Research` on branch `research`.
2. Read `/Users/leelanshkharbanda/.qoder/skills/poteto-mode/SKILL.md` in full before work.
3. Keep raw Verilator, Yosys, and nextpnr logs out of the main context. Return only the five-line report requested by the brief.
4. Never modify `tools/measure_hw.py` or verified experiment metrics. Add new oracle profiles under `tools/profiles/` with tests, a focused `tools:` commit, and a baseline rerun.
5. Every pipelined RTL module has synchronous active-low `rst_n` clearing `valid_out`. Every testbench runs accuracy verification and a back-to-back `II=1` pass.
6. Use a hard 60-second timeout per EDA call. Treat `--freq 100.0` as routing pressure, not a default rejection gate. Count LUTs as `LUT4 + TRELLIS_COMB`.
7. Predeclare falsifiable predicates and a negative control before RTL. Never weaken limits or narrow coverage after measurement.
8. Use at most three debugging attempts per experiment. Apply Attack the Premise when two fixes share a failed premise.
9. On pass, update notes, `LEDGER.csv`, `AGENDA.md`, `decisions.tsv`, and durable findings in `INSIGHTS.md`. Commit the experiment, run `tools/stamp_ledger.py`, and leave a clean tree.
10. On failure, preserve unrelated work, remove only the failed experiment directory, and record a two-line post-mortem in `DEAD_ENDS.md`.
11. Run at most three consecutive experiments on the same operator and number format. Then pivot track, format, multi-op sharing, or a controlled ablation.
12. Every six to eight committed experiments, run a fresh synthesizer subagent and require its three-line report.
13. Never run broad `git checkout -- .`, `git clean`, force-push, or unrelated edits. Stage only files owned by the unit.
14. Local agents may read this file instead of receiving a pasted copy. Resumes must include the original brief, later directives, and the prior report.
