"""Within-debate AUC of the classifier runs: RQ1 and the checks of the measure (DESIGN.md §4).

Input:  results/scores_<run>.csv (scripts/03_classify.py)
Output: results/rq1.csv, results/checks.csv, results/lopo.csv, results/party_pairs.csv; summary printed.

Within-debate AUC of a debate: share of (government speech, opposition speech) pairs in which the
government speech has the higher score (ties count 1/2). Groups of debates: unweighted mean of
debate AUCs; 95% interval from a bootstrap over debates.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
B = 1000
SEED = 20261207

CHECK_RUNS = [
    "nb",
    "speaker",
    "shuffled",
    "ministers",
    "masked",
    "C0.1",
    "C10",
    "mindf5",
    "mindf20",
]
LOPO = {
    "CDU/CSU": "CDUCSU",
    "SPD": "SPD",
    "AfD": "AfD",
    "BÜNDNIS 90/DIE GRÜNEN": "Greens",
    "FDP": "FDP",
    "DIE LINKE": "Linke",
}


def debate_auc(sc: pd.DataFrame) -> pd.DataFrame:
    """Computes the within-debate AUC of every debate with speeches from both sides.

    Args:
        sc: Scores with columns debate_id, period, gov (1/0) and score.

    Returns:
        One row per debate: debate_id, period, auc, n_gov, n_opp.
    """
    rows = []
    for (deb, per), g in sc.groupby(["debate_id", "period"], sort=False):
        y = g.gov.to_numpy()
        n1, n0 = y.sum(), len(y) - y.sum()
        if n1 == 0 or n0 == 0:
            continue
        r = rankdata(g.score.to_numpy())
        rows.append(
            (deb, per, (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0), n1, n0)
        )
    return pd.DataFrame(rows, columns=["debate_id", "period", "auc", "n_gov", "n_opp"])


def summary(a: pd.Series, rng: np.random.Generator) -> pd.Series:
    """Summarises debate AUCs as their mean with a 95% bootstrap interval over debates.

    Args:
        a: Debate AUCs.
        rng: Random generator for the bootstrap.

    Returns:
        auc, lo, hi and n_debates.
    """
    v = a.to_numpy()
    boot = rng.choice(v, (B, len(v))).mean(1)
    return pd.Series(
        {
            "auc": v.mean(),
            "lo": np.quantile(boot, 0.025),
            "hi": np.quantile(boot, 0.975),
            "n_debates": len(v),
        }
    )


def rq1(da: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Summarises debate AUCs over all debates and per government period.

    Args:
        da: Debate AUCs from `debate_auc`.
        rng: Random generator for the bootstrap.

    Returns:
        One row for all debates ("all") and one per period.
    """
    parts = {"all": summary(da.auc, rng)} | {
        p: summary(g.auc, rng) for p, g in da.groupby("period")
    }
    return pd.concat(parts, axis=1).T


def party_auc(sc: pd.DataFrame, party: str) -> tuple[float, int]:
    """Computes the mean within-debate AUC using only one party's speeches on its side.

    Args:
        sc: Scores of one period.
        party: Party whose speeches stand for its side.

    Returns:
        Mean debate AUC and number of debates; NaN and 0 if the party has no speeches.
    """
    side = sc[sc.party == party].gov
    if side.empty:
        return np.nan, 0
    own = int(side.iloc[0])
    da = debate_auc(sc[(sc.party == party) | (sc.gov != own)])
    return da.auc.mean(), len(da)


def lopo(sc_main: pd.DataFrame) -> pd.DataFrame:
    """Compares each party's AUC with the party in training and left out of training.

    Args:
        sc_main: Scores of the main run.

    Returns:
        One row per party and period with both AUCs; empty if no lopo run exists.
    """
    rows = []
    for party, key in LOPO.items():
        f = RES / f"scores_lopo_{key}.csv"
        if not f.exists():
            continue
        sc = pd.read_csv(f)
        for per in sorted(sc.period.unique()):
            a, n = party_auc(sc_main[sc_main.period == per], party)
            b, _ = party_auc(sc[sc.period == per], party)
            if n:
                rows.append((party, per, n, a, b))
    return pd.DataFrame(
        rows,
        columns=[
            "party",
            "period",
            "n_debates",
            "auc_party_in_training",
            "auc_party_left_out",
        ],
    )


def party_pairs(sc: pd.DataFrame) -> pd.DataFrame:
    """Computes the AUC of each (government party, opposition party) pair, averaged over debates.

    Args:
        sc: Scores of the main run.

    Returns:
        Mean pair AUC and number of debates per period, government party and opposition party.
    """
    rows = []
    for deb, g in sc.groupby("debate_id", sort=False):
        gv, op = g[g.gov == 1], g[g.gov == 0]
        for pg, a in gv.groupby("party"):
            for po, b in op.groupby("party"):
                x, y = a.score.to_numpy()[:, None], b.score.to_numpy()[None, :]
                rows.append(
                    (g.period.iloc[0], pg, po, deb, ((x > y) + 0.5 * (x == y)).mean())
                )
    t = pd.DataFrame(
        rows, columns=["period", "gov_party", "opp_party", "debate_id", "auc"]
    )
    return (
        t.groupby(["period", "gov_party", "opp_party"])
        .auc.agg(["mean", "size"])
        .round(3)
    )


def main() -> None:
    """Evaluates the main run and every check run found in results/."""
    rng = np.random.default_rng(SEED)
    pd.set_option("display.width", 200, "display.max_columns", 20)
    sc = pd.read_csv(RES / "scores_main.csv")

    print("== RQ1: within-debate AUC (logistic regression, folds by debate)")
    t1 = rq1(debate_auc(sc), rng)
    print(t1.round(3))
    t1.to_csv(RES / "rq1.csv")

    print("\n== Checks (same measure, other runs; all debates)")
    checks = {"main": t1.loc["all"]}
    for run in CHECK_RUNS:
        f = RES / f"scores_{run}.csv"
        if f.exists():
            checks[run] = rq1(debate_auc(pd.read_csv(f)), rng).loc["all"]
    ct = pd.DataFrame(checks).T
    print(ct.round(3))
    ct.to_csv(RES / "checks.csv")

    print("\n== Leave one party out of training")
    lp = lopo(sc)
    if len(lp):
        print(lp.round(3).to_string(index=False))
        lp.to_csv(RES / "lopo.csv", index=False)

    print("\n== Party pairs")
    pp = party_pairs(sc)
    print(pp.to_string())
    pp.to_csv(RES / "party_pairs.csv")


if __name__ == "__main__":
    main()
