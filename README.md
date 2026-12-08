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

## Data download (skip steps 01-02)

The prepared data is attached to the GitHub release
[`data-v1`](https://github.com/Eisenherz00/css-bundestag/releases/tag/data-v1):

```bash
python scripts/00_download_data.py         # data/processed/ -> run 03-06 directly
python scripts/00_download_data.py --raw   # also data/raw/dip*/ -> run 02 without an API key
```

| file | content |
|---|---|
| `speeches.csv.gz` (77 MB) | one row per speech, 19th-21st Bundestag, 24.10.2017-27.11.2026 (64,372 rows); `in_sample` marks the analysis sample |
| `debates.csv.gz` | one row per debate (agenda item of one sitting, 4,878 rows) |
| `raw_dip.tar.gz` (133 MB) | DIP snapshots `dip/` and `dip_2026-12-07/`: protocol XML, procedures, procedure positions |

Source: Deutscher Bundestag, DIP (https://dip.bundestag.de), plenary protocols and procedure data.
