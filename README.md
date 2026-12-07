# Telling government from opposition in the Bundestag

Term paper project, Computational Social Science (LMU Munich, WS 2026/27).
Research questions, hypotheses and measurement: see [DESIGN.md](DESIGN.md).

## Reproduce

Python 3.12 (`pip install -r requirements.txt`), R 4.5 with `partykit`.
A DIP API key (https://dip.bundestag.de/über-dip/hilfe/api) goes into `.env` as `DIP_API_KEY=...` (not in git).

```bash
python scripts/01_fetch_dip.py --start 2017-10-24 --end 2026-11-30 --snapshot dip_2026-12-07  # raw protocols, data/raw/
python scripts/02_build_speeches.py   # data/processed/speeches.csv, debates.csv
python scripts/03_classify.py         # out-of-fold classifier scores, results/scores_*.csv
python scripts/04_evaluate.py         # within-debate AUC, RQ1-RQ3 and checks, results/*.csv
python scripts/05_words.py            # weights, permutation importance, LIME
Rscript scripts/06_mob.R              # model-based recursive partitioning (RQ2, exploratory)
```

`data/` is not in the repository (raw downloads and derived tables); the scripts rebuild it.
Small result tables are in `results/`.
