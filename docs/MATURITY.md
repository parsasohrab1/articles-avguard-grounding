# Maturity assessment

**Level:** maturity level 5 on public NTSB narratives.

| Evidence | Source |
|---|---|
| Public corpus | 27443 NTSB pre-2008 records (1974–2007) |
| Measured language-model run | `Qwen/Qwen2.5-0.5B-Instruct` on 200 narratives (seed 0); reply digest `b743d137dd01` |
| Reproducible pipeline | `scripts/run_experiment.py` rebuilds `outputs/results.json` from saved replies and support scores |
| Unit tests | Ten tests on fixtures; not used for reported numbers |
| Main measured outcome | Among answered field slots, 52.3% matched the structured field (350 of 669) |

Limits: one model, one sample, four fields, no investigator review, no operational deployment in an agency system. Numbers are copied from `outputs/results.json`.
