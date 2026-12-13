# Seat or party? Government and opposition speech in the Bundestag

Term paper project, Computational Social Science (LMU Munich, WS 2026/27).
Research questions, hypotheses and measurement: [DESIGN.md](DESIGN.md).
Results, hypothesis by hypothesis: [RESULTS.md](RESULTS.md).

**In short:** within the same debate, government and opposition speeches are easy to tell apart (AUC 0.95). When a party changes sides, the same MPs move about half of the gap (40-70%) towards their new side; the other half stays with the party. Parties entering government move fast, starting before they take office; parties leaving move later and less clearly. External events (attacks, COVID-19, the invasion of Ukraine) do not measurably move the gap.

![Side or party](results/fig_side.png)

## Reproduce

Python 3.12 (`pip install -r requirements.txt`), R 4.5 with `partykit`.
A DIP API key (https://dip.bundestag.de/über-dip/hilfe/api) goes into `.env` as `DIP_API_KEY=...` (not in git).

```bash
python scripts/01_fetch_dip.py --start 2017-10-24 --end 2026-11-30 --snapshot dip_2026-12-07  # raw protocols, data/raw/
python scripts/02_build_speeches.py   # data/processed/speeches.csv, debates.csv
python scripts/03_classify.py         # out-of-fold classifier scores, results/scores_*.csv
python scripts/04_evaluate.py         # within-debate AUC, RQ1 and RQ3 with checks, results/*.csv
python scripts/05_words.py            # weights, permutation importance, LIME
Rscript scripts/06_mob.R              # model-based recursive partitioning (RQ1, supplementary)
python scripts/07_confirm_events.py   # events confirmed by German Wikipedia top-100 pages (Wikimedia API)
python scripts/08_role_switch.py      # side or party: changes of side (RQ2 with timing) and checks, results/role_*.csv
python scripts/08_role_switch.py masked   # the same with names and camp words removed
python scripts/08_role_switch.py settings # RQ2 with other classifier settings (C, min_df)
python scripts/09_figures.py          # figures: fig_side (RQ2), fig_speed (RQ2, timing), results/fig_*.png and .pdf
```

`data/` is not in the repository (raw downloads and derived tables); the scripts rebuild it.
Small result tables are in `results/`.
The workflow (git, README, one script per step, relative paths, fixed seeds, no API key in git) follows course lecture 1 (reproducible research).

## Data download (skip steps 01-02)

The prepared data is attached to the GitHub release
[`data-v2`](https://github.com/Eisenherz00/css-bundestag/releases/tag/data-v2):

```bash
python scripts/00_download_data.py         # data/processed/ -> run 03-08 directly
python scripts/00_download_data.py --raw   # also data/raw/dip*/ -> run 02 without an API key
```

| file | content |
|---|---|
| `speeches.csv.gz` (77 MB) | one row per speech, 19th-21st Bundestag, 24.10.2017-27.11.2026 (64,371 rows); `in_sample` marks the analysis sample |
| `debates.csv.gz` | one row per debate (agenda item of one sitting, 4,878 rows) |
| `raw_dip.tar.gz` (133 MB) | DIP snapshots `dip/` and `dip_2026-12-07/`: protocol XML, procedures, procedure positions |

Source: Deutscher Bundestag, DIP (https://dip.bundestag.de), plenary protocols and procedure data.
