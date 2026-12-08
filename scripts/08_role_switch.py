"""Side or party: the changes of side (RQ2, RQ3) and their checks (DESIGN.md §4-§6).

Three parties changed sides in the period (Dec 2021, Nov 2024, May 2025); SPD stayed in government,
AfD and Die Linke stayed in opposition. One logistic regression (same settings as 03_classify.py)
is fitted on all sample speeches of each government period P1-P4.

transfer     (RQ2) the model of period A scores the debates of period B. Within each debate every
             government-opposition pair counts as right if the government speech scores higher.
             Pairs are split by whether each party kept or changed its side between A and B.
             "new-gov vs new-opp": both parties changed sides, so party habit points the wrong way.
within_mp    (RQ2) for each change of side, a model of a third period (neither before nor after)
             scores both sides of the change; score centred within debate; mean per MP per period
             (MPs with at least 3 speeches on each side). Change of switchers minus change of MPs whose
             party kept its side, divided by the government-opposition gap of the parties that kept
             their side before the change (0 = no move, 1 = moved the whole gap).
fdp_weekly   (RQ3) weekly mean centred score of FDP speeches around 07.11.2024, scaled so that
             0 = AfD, CDU/CSU and Die Linke and 1 = SPD and Greens before 07.11.2024.

Checks (main run only):
side_words       word weights of the P1, P2 and P4 models: words on the same side in all three
                 periods, and words that change side together with CDU/CSU or with Greens/FDP.
no_transition    transfer and within_mp with the caretaker weeks between an election and the
                 election of the new chancellor left out (models refitted).
within_mp_length within_mp with scores adjusted for speech length (residual of the score on
                 log number of words, within the scored set).
topic_2021       the December 2021 change by Sachgebiet (topics with at least 100 debates in P1-P2),
                 speeches of MPs present on both sides, scored by the P4 model; interval over debates.

BSW (few speeches, only from 2024) is left out. Intervals: bootstrap, 1000 draws, over debates
(transfer, topic_2021) or MPs (within_mp).

Input:  data/processed/speeches.csv (via 03_classify.load), data/processed/debates.csv
Output: results/role_<table>[_masked].csv, summary printed

Usage: python scripts/08_role_switch.py            (main and checks)
       python scripts/08_role_switch.py masked     (names and camp words removed, as 03_classify masked)
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
C = importlib.import_module("03_classify")
OUT = ROOT / "results"
rng = np.random.default_rng(C.SEED)
B = 1000
PERS = ["P1", "P2", "P3", "P4"]
CHANGES = [("Dec 2021", "P1", "P2"), ("Nov 2024", "P2", "P3"), ("May 2025", "P3", "P4")]
# Caretaker weeks: election day to the day before the new chancellor is elected.
TRANSITION = [("2021-09-26", "2021-12-07"), ("2025-02-23", "2025-05-05")]
GREENS = "BÜNDNIS 90/DIE GRÜNEN"


def prepare(masked=False):
    d = C.load(masked=masked)
    d["per"] = d.period.str[:2]
    d = d[d.party != "BSW"].reset_index(drop=True)
    side = d.groupby(["per", "party"]).gov.first().to_dict()  # 1 government, 0 opposition
    return d, side


def fit(d):
    models = {}
    for p in PERS:
        vec, clf = C.model("lr")
        g = d[d.per == p]
        clf.fit(vec.fit_transform(g.text), g.gov)
        models[p] = (vec, clf)
        print("  fit", p, len(g), flush=True)
    scores = {p: models[p][1].decision_function(models[p][0].transform(d.text)) for p in PERS}
    return models, scores


def boot_ratio(num, den, groups):
    """Pooled num/den with a bootstrap over groups."""
    ids = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ids}
    bs = [num[p].sum() / den[p].sum() for p in
          (np.concatenate([idx[g] for g in rng.choice(ids, len(ids))]) for _ in range(B))]
    return num.sum() / den.sum(), *np.quantile(bs, [.025, .975])


def transfer(d, S, side):
    rows = []
    for a in PERS:
        for b in PERS:
            if a == b:
                continue
            g = d[d.per == b].assign(score=S[a][(d.per == b).values])
            recs = []
            for deb, x in g.groupby("debate_id"):
                gv, op = x[x.gov == 1], x[x.gov == 0]
                for pg, xs in gv.groupby("party"):
                    for po, ys in op.groupby("party"):
                        if (a, pg) not in side or (a, po) not in side:
                            continue
                        t = ("stayed-gov" if side[(a, pg)] == 1 else "new-gov") + " vs " + \
                            ("stayed-opp" if side[(a, po)] == 0 else "new-opp")
                        diff = xs.score.values[:, None] - ys.score.values[None, :]
                        recs.append((deb, t, (diff > 0).sum() + .5 * (diff == 0).sum(), diff.size))
            r = pd.DataFrame(recs, columns=["deb", "type", "win", "n"])
            for t, x in r.groupby("type"):
                est, lo, hi = boot_ratio(x.win.values, x.n.values, x.deb.values)
                rows.append(dict(train=a, test=b, pair=t, auc=round(est, 3), lo=round(lo, 3), hi=round(hi, 3),
                                 pairs=int(x.n.sum()), debates=x.deb.nunique()))
    return pd.DataFrame(rows)


def centred(g, length=False):
    s = g.score
    if length:  # residual of the score on log speech length
        x = np.log(g.n_words.values)
        s = s - np.polyval(np.polyfit(x, s.values, 1), x)
    return s - s.groupby(g.debate_id).transform("mean")


def groups_of(a, b, side, parties):
    names = {(1, 1): "stayed-gov", (0, 0): "stayed-opp", (0, 1): "opp->gov", (1, 0): "gov->opp"}
    return {p: names[(side[(a, p)], side[(b, p)])] for p in parties if (a, p) in side and (b, p) in side}


def within_mp(d, S, side, length=False):
    rows = []
    for name, a, b in CHANGES:
        for m in PERS:
            if m in (a, b):
                continue
            g = d[d.per.isin([a, b])].assign(score=S[m][d.per.isin([a, b]).values])
            g["c"] = centred(g, length)
            grp = groups_of(a, b, side, g.party.unique())
            ga = g[(g.per == a) & g.party.map(grp).isin(["stayed-gov", "stayed-opp"])]
            gap = ga[ga.gov == 1].c.mean() - ga[ga.gov == 0].c.mean()
            sp = g.groupby(["speaker_id", "party", "per"]).c.agg(["mean", "size"]).unstack("per")
            sp = sp[(sp["size"][a] >= 3) & (sp["size"][b] >= 3)]
            sp = pd.DataFrame({"delta": sp["mean"][b] - sp["mean"][a]}).reset_index()
            sp["grp"] = sp.party.map(grp)
            for sw, ctrl in [("opp->gov", "stayed-opp"), ("gov->opp", "stayed-gov")]:
                if sw not in sp.grp.values:
                    continue
                x, y = sp[sp.grp == sw].delta.values, sp[sp.grp == ctrl].delta.values
                bs = [(rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean()) / gap for _ in range(B)]
                rows.append(dict(change=name, scored_by=m, group=sw, vs=ctrl, n_mps=len(x), n_ctrl=len(y),
                                 parties="; ".join(sorted(sp[sp.grp == sw].party.unique())),
                                 share_of_gap=round((x.mean() - y.mean()) / gap, 2),
                                 lo=round(np.quantile(bs, .025), 2), hi=round(np.quantile(bs, .975), 2)))
    return pd.DataFrame(rows)


def fdp_weekly(d, S):
    rows = []
    w = d[(d.date >= "2024-05-01") & (d.date <= "2025-03-25")].copy()
    partners, opp = ["SPD", GREENS], ["AfD", "CDU/CSU", "DIE LINKE"]
    w["week"] = pd.to_datetime(w.date).dt.to_period("W").dt.start_time.dt.date
    for m in ["P1", "P4"]:
        w["score"] = S[m][w.index]
        w["c"] = centred(w)
        pre = w[w.date < "2024-11-07"]
        gap = pre[pre.party.isin(partners)].c.mean() - pre[pre.party.isin(opp)].c.mean()
        for wk, x in w.groupby("week"):
            f = x[x.party == "FDP"].c
            if len(f) < 3:
                continue
            rows.append(dict(scored_by=m, week=wk, n_fdp=len(f),
                             fdp=round((f.mean() - x[x.party.isin(opp)].c.mean()) / gap, 2)))
    return pd.DataFrame(rows)


def side_words(models, n=25):
    w = {}
    for p in ["P1", "P2", "P4"]:  # P3 is too small for stable weights
        vec, clf = models[p]
        w[p] = pd.Series(clf.coef_[0], index=vec.get_feature_names_out())
    t = pd.DataFrame(w).dropna()
    s = np.sign(t)
    low = t.abs().min(axis=1)  # weakest of the three weights
    cats = {"government in all periods": (s == 1).all(axis=1),
            "opposition in all periods": (s == -1).all(axis=1),
            "with CDU/CSU (gov P1, P4; opp P2)": (s.P1 == 1) & (s.P2 == -1) & (s.P4 == 1),
            "with Greens/FDP (opp P1, P4; gov P2)": (s.P1 == -1) & (s.P2 == 1) & (s.P4 == -1)}
    rows = []
    for cat, mask in cats.items():
        for rank, word in enumerate(low[mask].sort_values(ascending=False).index[:n], 1):
            rows.append(dict(category=cat, rank=rank, word=word, **t.loc[word].round(2).to_dict()))
    return pd.DataFrame(rows)


def topic_2021(d, S, side, min_debates=100):
    a, b, m = "P1", "P2", "P4"
    deb = pd.read_csv(ROOT / "data/processed/debates.csv", usecols=["debate_id", "sachgebiet"])
    g = d[d.per.isin([a, b])].assign(score=S[m][d.per.isin([a, b]).values])
    g["c"] = centred(g)
    both = g.groupby("speaker_id").per.nunique()
    g = g[g.speaker_id.map(both) == 2]
    grp = groups_of(a, b, side, g.party.unique())
    g["grp"] = g.party.map(grp)
    ga = g[(g.per == a) & g.grp.isin(["stayed-gov", "stayed-opp"])]
    gap = ga[ga.gov == 1].c.mean() - ga[ga.gov == 0].c.mean()
    g = g.merge(deb, on="debate_id", how="left")
    g["topic"] = g.sachgebiet.fillna("").str.split("; ")
    g = g.explode("topic")
    g = g[g.topic != ""]
    big = g.groupby("topic").debate_id.nunique()
    big = big[big >= min_debates].index

    def est(x, sw, ctrl):
        m_ = x.groupby(["grp", "per"]).c.mean()
        try:
            return ((m_[(sw, b)] - m_[(sw, a)]) - (m_[(ctrl, b)] - m_[(ctrl, a)])) / gap
        except KeyError:
            return np.nan

    rows = []
    for topic in big:
        x = g[g.topic == topic].reset_index(drop=True)
        idx = x.groupby("debate_id").indices
        ids = np.array(list(idx))
        for sw, ctrl in [("opp->gov", "stayed-opp"), ("gov->opp", "stayed-gov")]:
            bs = [est(x.iloc[np.concatenate([idx[i] for i in rng.choice(ids, len(ids))])], sw, ctrl)
                  for _ in range(B)]
            rows.append(dict(topic=topic, group=sw, debates=len(ids), speeches_switchers=int((x.grp == sw).sum()),
                             share_of_gap=round(est(x, sw, ctrl), 2), lo=round(np.nanquantile(bs, .025), 2),
                             hi=round(np.nanquantile(bs, .975), 2)))
    t = pd.DataFrame(rows)
    order = t[t.group == "opp->gov"].sort_values("share_of_gap", ascending=False).topic
    return t.set_index("topic").loc[order].reset_index()


def show(name, t, tag=""):
    t.to_csv(OUT / f"role_{name}{tag}.csv", index=False)
    print(f"\n== {name}{tag}\n{t.to_string(index=False)}", flush=True)


def main():
    masked = "masked" in sys.argv
    tag = "_masked" if masked else ""
    pd.set_option("display.width", 250, "display.max_rows", 500)
    d, side = prepare(masked)
    models, S = fit(d)
    show("transfer", transfer(d, S, side), tag)
    show("within_mp", within_mp(d, S, side), tag)
    show("fdp_weekly", fdp_weekly(d, S), tag)
    if masked:
        return
    show("side_words", side_words(models))
    show("within_mp_length", within_mp(d, S, side, length=True))
    show("topic_2021", topic_2021(d, S, side))
    keep = np.ones(len(d), bool)
    for lo, hi in TRANSITION:
        keep &= ~((d.date >= lo) & (d.date <= hi)).values
    d2 = d[keep].reset_index(drop=True)
    print(f"\nwithout transition weeks: {len(d2)} of {len(d)} speeches")
    _, S2 = fit(d2)
    t = transfer(d2, S2, side)
    show("no_transition_transfer", t[t.pair == "new-gov vs new-opp"])
    show("no_transition_within_mp", within_mp(d2, S2, side))


if __name__ == "__main__":
    main()
