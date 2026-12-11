# Single-bit example, witness quality and multi-start comparison

This folder covers three results added in the revised paper:
- the single-bit example in the introduction (Appendix H, Figure 8);
- the witness-quality check (Appendix I, Table 32);
- the multi-start comparison (Section 6, with details in Appendix D).

They run on the CPU and take about one minute in total. E1 takes about 40 s, E2 about 10 s and E3 under 1 s.

## One command

From `certify-silent-mcmc/`, with the environment of `requirements.txt`:

```
bash v3/revision/scripts/run_all.sh . python
```

The first argument is the `certify-silent-mcmc/` folder. The scripts only read it, with one exception:
- E2 calls `load_instance`, which writes a witness file into `v3/results/witness/` if one is missing.
- All 22 files are included, so nothing is written.

The command rewrites `outputs/`, `figures/` and `tables/` in this folder. It then runs `scripts/validate_values.py`, which checks 79 reported numbers against the outputs and exits non-zero on any mismatch.

## Steps

| Paper item | Script | Output |
|---|---|---|
| Single-bit example: exact sums, five TI runs, two-phase TI (Appendix H) | `scripts/e1_toy.py outputs/E1` | `outputs/E1/e1_results.json` |
| Figure 8 | `scripts/e1_figure.py outputs/E1 figures` | `figures/e1_toy.pdf` |
| Tables for the example | `scripts/e1_tables.py outputs/E1 tables` | `tables/e1_*.csv`, `e1_summary.tex` |
| Witness quality at fixed TI estimates (Appendix I) | `scripts/e2_witness_quality.py <certify-silent-mcmc> outputs/E2` | `outputs/E2/e2_results.json` |
| Table 32 | `scripts/e2_tables.py outputs/E2 tables` | `tables/e2_summary.tex`, `tables/e2_*.csv` |
| Multi-start comparison from saved chains (Section 6, Appendix D) | `scripts/e3_existing_evidence.py <certify-silent-mcmc> outputs/E3` | `outputs/E3/e3_results.json`, `e3_silent_graph_cells.csv` |
| Check of the reported numbers | `scripts/validate_values.py outputs` | PASS/FAIL per number |

## What each part uses

- **E1** is self-contained:
  - It has 40 bits, a uniform prior, and log-likelihood 56·2^(k−40), where k counts the ones.
  - Exact values are sums over the 41 possible counts. They are checked against full enumeration of 2^24 configurations of the same family.
  - Seeds 0–4 are used for the chains and 12345 for the kernel validation.
- **E2** holds the saved standard-TI outputs fixed and changes only the configuration used in the floor.
  - Variable-selection candidates are read from the saved results in `v3/results/bvs/`.
  - Protein witnesses are perturbed by random transpositions, with seed 20261203.
  - The new searches use `find_witness(..., seed=1|2)`.
- **E3** runs no new chains. It reads the saved group occupancies in `v3/results/silent_graph/` and `v3/results/summary_v1chains.json`.

Reruns give identical numbers except for wall-clock times.
