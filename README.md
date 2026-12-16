# AvGuard-Ground

What share of field values stated by a small language model match the stored NTSB code, and how does that compare with extractors that read the same narrative?

The public file is the NTSB pre-2008 aviation database (`Pre2008.zip` on https://data.ntsb.gov/avdata). The preparation step keeps one probable-cause narrative of at least 120 characters and four structured fields: highest injury, basic weather, light, and mid-air collision. After that filter the file has 27,443 records. Almost all of them are from 1993–2007.

## Maturity level 5 evidence

- **Data.** NTSB pre-2008 release, downloaded from https://data.ntsb.gov/avdata/FileDirectory/DownloadFile?fileID=Pre2008.zip on 2026-12-16. U.S. government public record. The zip has no separate licence file. The SHA-256 of the zip is written into `outputs/results.json`.
- **Reproduce.** `python scripts/prepare_data.py data/Pre2008.mdb` then `PYTHONPATH=src python scripts/run_study.py` then `python scripts/make_figures.py`. `scripts/run_experiment.py` is an older synthetic-claim check and writes `outputs/synthetic_claims.json`. It does not produce the manuscript rates.
- **Design.** Train on year ≤ 2004. Score extractors on every record from 2006–2007. Score `Qwen/Qwen2.5-0.5B-Instruct` on a fixed random sample of those later records (seed 20261216). Year 2005 is unused.
- **Baselines.** Training-set majority label; a keyword lexicon that abstains when the narrative has no pattern; the same lexicon filled with the majority label; a TF–IDF logistic regression trained only on the earlier narratives.
- **Statistics.** Wilson intervals for match rates, an exact McNemar test on paired slots, and a Mann–Whitney test on the support scores of matched and mismatched statements.
- **Results.** `outputs/results.json`, `outputs/llm_responses.jsonl`, and `outputs/figures/`.
- **Manuscript pack.** `AVGUARD_PACK=/path/to/pack python scripts/render_pack.py` writes the LaTeX manuscript, PDF, and checklist from `outputs/results.json`.
- **Limits.** The language-model rates are for the sample, not for every record and not for larger models. The stored code is not an investigator’s rereading. A swapped-label check in the same file is synthetic and is labelled as such. This is not a basis for accepting a summary in an investigation, and it is not a field deployment.

## Tests

```
PYTHONPATH=src python -m pytest -q tests
```

Unit tests use short strings. They are not the reported rates.
