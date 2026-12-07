"""Within-debate AUC and the analyses for RQ1-RQ3 (DESIGN.md §4-§6).

Input:  results/scores_<run>.csv (scripts/03_classify.py), data/processed/debates.csv
Output: results/*.csv tables and results/mob_input.csv (for scripts/06_mob.R); summary printed.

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
rng = np.random.default_rng(20261207)

CONTESTED = {"Migration und Aufenthaltsrecht", "Energie", "Öffentliche Finanzen, Steuern und Abgaben"}
COOPERATIVE = {"Außenpolitik und internationale Beziehungen", "Verteidigung"}
MIN_DEBATES = 100

EVENTS = [  # name, date, affected Sachgebiete (DESIGN.md §5)
    ("Chemnitz", "2018-08-26", {"Migration und Aufenthaltsrecht", "Innere Sicherheit"}),
    ("Halle", "2019-10-09", {"Innere Sicherheit"}),
    ("Hanau", "2020-02-19", {"Innere Sicherheit"}),
    ("Hamas attack", "2023-10-07", {"Außenpolitik und internationale Beziehungen", "Verteidigung",
                                    "Europapolitik und Europäische Union"}),
    ("Budget ruling", "2023-11-15", {"Öffentliche Finanzen, Steuern und Abgaben"}),
]
WEEKS = 8
# Windows must not contain an election, change of government or dissolution.
BREAKS = ["2021-09-26", "2021-12-08", "2024-11-07", "2024-12-27", "2025-02-23", "2025-05-06"]


def debate_auc(sc):
    """One row per debate: auc, n_gov, n_opp."""
    rows = []
    for deb, g in sc.groupby("debate_id", sort=False):
        y = g.gov.values
        n1, n0 = y.sum(), len(y) - y.sum()
        if n1 == 0 or n0 == 0:
            continue
        r = rankdata(g.score.values)
        rows.append((deb, (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0), n1, n0))
    return pd.DataFrame(rows, columns=["debate_id", "auc", "n_gov", "n_opp"])


def summary(a):
    a = np.asarray(a)
    boot = rng.choice(a, (B, len(a))).mean(1)
    return pd.Series({"auc": a.mean(), "lo": np.quantile(boot, .025), "hi": np.quantile(boot, .975), "n_debates": len(a)})


def diff_ci(a, b):
    a, b = np.asarray(a), np.asarray(b)
    boot = rng.choice(a, (B, len(a))).mean(1) - rng.choice(b, (B, len(b))).mean(1)
    return a.mean() - b.mean(), np.quantile(boot, .025), np.quantile(boot, .975)


def load_run(run, deb):
    sc = pd.read_csv(RES / f"scores_{run}.csv")
    da = debate_auc(sc)
    meta = sc.groupby("debate_id").agg(date=("date", "first"), period=("period", "first")).reset_index()
    da = da.merge(meta, on="debate_id").merge(deb[["debate_id", "sachgebiet", "vorgangstyp", "initiative"]],
                                               on="debate_id", how="left")
    da["topics"] = da.sachgebiet.fillna("").map(lambda s: set(s.split("; ")) - {""})
    return sc, da


def rq1(da):
    t = pd.concat({"all": summary(da.auc)} | {p: summary(g.auc) for p, g in da.groupby("period")}, axis=1).T
    return t


def rq2(da):
    ex = da[["debate_id", "auc", "topics"]].explode("topics").dropna(subset=["topics"])
    big = ex.topics.value_counts()
    big = big[big >= MIN_DEBATES].index
    ex = ex[ex.topics.isin(big)]
    t = ex.groupby("topics").auc.apply(summary).unstack().sort_values("auc", ascending=False)
    single = da[da.topics.map(len) == 1].copy()
    single["topic"] = single.topics.map(lambda s: next(iter(s)))
    t["auc_single_label"] = single.groupby("topic").auc.mean()
    t["n_single_label"] = single.groupby("topic").size()
    # Spread between topics vs label sets shuffled across debates.
    obs = t.auc.std()
    labelled = da[da.topics.map(len) > 0]
    null = []
    for _ in range(B):
        perm = labelled.assign(topics=rng.permutation(labelled.topics.values))
        e = perm[["auc", "topics"]].explode("topics")
        null.append(e[e.topics.isin(big)].groupby("topics").auc.mean().std())
    spread = {"sd_between_topics": obs, "null_mean": np.mean(null), "null_95": np.quantile(null, .95),
              "p": (np.sum(np.array(null) >= obs) + 1) / (B + 1)}
    # H2: contested vs cooperative (debates in both groups are dropped).
    con = da.topics.map(lambda s: bool(s & CONTESTED))
    coo = da.topics.map(lambda s: bool(s & COOPERATIVE))
    d, lo, hi = diff_ci(da.auc[con & ~coo], da.auc[coo & ~con])
    h2 = {"contested": da.auc[con & ~coo].mean(), "n_contested": int((con & ~coo).sum()),
          "cooperative": da.auc[coo & ~con].mean(), "n_cooperative": int((coo & ~con).sum()),
          "diff": d, "lo": lo, "hi": hi}
    return t, spread, h2


def sitting_weeks(dates):
    d = pd.to_datetime(pd.Series(sorted(set(dates))))
    return d, d.dt.to_period("W-SUN")


def window(da, date, weeks_of_day):
    """Debates in the WEEKS sitting weeks before and after `date` (sitting days strictly before/after)."""
    days, wk = weeks_of_day
    ev = pd.Timestamp(date)
    before_w = sorted(set(wk[days < ev]))[-WEEKS:]
    after_w = sorted(set(wk[days > ev]))[:WEEKS]
    if len(before_w) < WEEKS or len(after_w) < WEEKS:
        return None
    start, end = before_w[0].start_time, after_w[-1].end_time
    if any(start <= pd.Timestamp(b) <= end for b in BREAKS):
        return None
    dd = pd.to_datetime(da.date)
    w = da[(dd >= start) & (dd <= end)].copy()
    w["after"] = pd.to_datetime(w.date) > ev
    return w, (start, end)


def did(w, topics):
    aff = w.topics.map(lambda s: bool(s & topics))
    m = lambda mask: w.auc[mask].mean()
    return (m(aff & w.after) - m(aff & ~w.after)) - (m(~aff & w.after) - m(~aff & ~w.after)), aff


def rq3(da, all_dates):
    wd = sitting_weeks(all_dates)
    days, wk = wd
    rows = []
    starts = sorted(set(w.start_time for w in wk))
    for name, date, topics in EVENTS:
        res = window(da, date, wd)
        if res is None:
            rows.append({"event": name, "note": "window not valid"})
            continue
        w, (s, e) = res
        est, aff = did(w, topics)
        boot = []
        for _ in range(B):
            ids = rng.choice(len(w), len(w))
            bw = w.iloc[ids]
            boot.append(did(bw, topics)[0])
        # Placebo: same topics, every other Monday of a sitting week with a valid window
        # that contains no real event.
        plac = []
        for st in starts:
            if any(abs((st - pd.Timestamp(d)).days) <= 7 * 2 * WEEKS for _, d, _ in EVENTS):
                continue
            r = window(da, st - pd.Timedelta(days=1), wd)
            if r is not None:
                plac.append(did(r[0], topics)[0])
        plac = np.array([p for p in plac if np.isfinite(p)])
        rows.append({"event": name, "date": date, "window": f"{s.date()} to {e.date()}",
                     "aff_before": w.auc[aff & ~w.after].mean(), "aff_after": w.auc[aff & w.after].mean(),
                     "n_aff_before": int((aff & ~w.after).sum()), "n_aff_after": int((aff & w.after).sum()),
                     "oth_before": w.auc[~aff & ~w.after].mean(), "oth_after": w.auc[~aff & w.after].mean(),
                     "did": est, "lo": np.nanquantile(boot, .025), "hi": np.nanquantile(boot, .975),
                     "placebo_n": len(plac), "placebo_share_abs_ge": np.mean(np.abs(plac) >= abs(est))})
    return pd.DataFrame(rows)


def party_pairs(sc):
    """AUC for each (government party, opposition party) pair, pooled over debates."""
    rows = []
    for deb, g in sc.groupby("debate_id", sort=False):
        gv, op = g[g.gov == 1], g[g.gov == 0]
        for (pg, a), (po, b) in ((x, y) for x in gv.groupby("party") for y in op.groupby("party")):
            cmp = (a.score.values[:, None] > b.score.values[None, :]) + 0.5 * (a.score.values[:, None] == b.score.values[None, :])
            rows.append((g.period.iloc[0], pg, po, deb, cmp.mean()))
    t = pd.DataFrame(rows, columns=["period", "gov_party", "opp_party", "debate_id", "auc"])
    return t.groupby(["period", "gov_party", "opp_party"]).auc.agg(["mean", "size"]).round(3)


def party_auc(sc, party):
    """Mean within-debate AUC over debates, using only that party's speeches on its side."""
    side = sc[sc.party == party].gov
    if side.empty:
        return np.nan, 0
    own = int(side.iloc[0])
    keep = (sc.party == party) | (sc.gov != own)
    da = debate_auc(sc[keep])
    return da.auc.mean(), len(da)


LOPO = {"CDU/CSU": "CDUCSU", "SPD": "SPD", "AfD": "AfD", "BÜNDNIS 90/DIE GRÜNEN": "Greens", "FDP": "FDP",
        "DIE LINKE": "Linke"}


def lopo(sc_main):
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
    return pd.DataFrame(rows, columns=["party", "period", "n_debates", "auc_party_in_training", "auc_party_left_out"])


def main():
    deb = pd.read_csv(ROOT / "data/processed/debates.csv")
    all_dates = pd.read_csv(ROOT / "data/processed/speeches.csv", usecols=["date"]).date
    sc, da = load_run("main", deb)
    pd.set_option("display.width", 200, "display.max_columns", 20)

    print("== RQ1: within-debate AUC (logistic regression, folds by debate)")
    t1 = rq1(da); print(t1.round(3)); t1.to_csv(RES / "rq1.csv")

    print("\n== Checks (same measure, other runs)")
    checks = {}
    for run in ["nb", "speaker", "shuffled", "ministers", "masked"]:
        if (RES / f"scores_{run}.csv").exists():
            _, d2 = load_run(run, deb)
            checks[run] = rq1(d2).loc["all"]
    if checks:
        ct = pd.DataFrame(checks).T; print(ct.round(3)); ct.to_csv(RES / "checks.csv")

    print("\n== RQ2: per topic (debate counted for each label)")
    t2, spread, h2 = rq2(da)
    print(t2.round(3)); t2.to_csv(RES / "rq2_topics.csv")
    print("spread:", {k: round(v, 4) for k, v in spread.items()})
    print("H2:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in h2.items()})
    pd.Series(spread | h2).to_csv(RES / "rq2_tests.csv")

    print("\n== RQ3: events (difference in differences of debate AUC)")
    t3 = rq3(da, all_dates); print(t3.round(3).to_string()); t3.to_csv(RES / "rq3_events.csv", index=False)

    print("\n== Leave one party out of training")
    lp = lopo(sc)
    if len(lp):
        print(lp.round(3).to_string(index=False)); lp.to_csv(RES / "lopo.csv", index=False)

    print("\n== Party pairs")
    pp = party_pairs(sc); print(pp.to_string()); pp.to_csv(RES / "party_pairs.csv")

    # Input for MOB (scripts/06_mob.R): score centred within debate.
    m = sc.merge(da[["debate_id", "sachgebiet", "vorgangstyp", "initiative"]], on="debate_id")
    m["score_c"] = m.score - m.groupby("debate_id").score.transform("mean")
    m.to_csv(RES / "mob_input.csv", index=False)


if __name__ == "__main__":
    main()
