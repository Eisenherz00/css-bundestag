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
weekly       (RQ3) for each change of side and switching party: sitting week by sitting week, the
speed        level of the switchers' score (same MPs on both sides), centred within debate and scaled
             so that 0 = parties that stayed in opposition, 1 = parties that stayed in government
             (six sitting weeks before). speed: blocks before / caretaker weeks / sitting weeks 1-2 /
             sitting weeks 3-6 of the new government, and the share of the move made in weeks 1-2.

Checks (main run only):
side_words       word weights of the P1, P2 and P4 models: words on the same side in all three
                 periods, and words that change side together with CDU/CSU or with Greens/FDP.
no_transition    transfer and within_mp with the caretaker weeks between an election and the
                 election of the new chancellor left out (models refitted).
within_mp_length within_mp with scores adjusted for speech length (residual of the score on
                 log number of words, within the scored set).
settings         (separate mode) transfer on fully switched pairs and within_mp, once for the main
                 classifier settings and once for each of 03_classify.SETTINGS (other C, other min_df).
topic_2021       the December 2021 change by Sachgebiet (topics with at least 100 debates in P1-P2),
                 speeches of MPs present on both sides, scored by the P4 model; interval over debates.

BSW (few speeches, only from 2024) is left out. Intervals: bootstrap, 1000 draws, over debates
(transfer, topic_2021) or MPs (within_mp).

Input:  data/processed/speeches.csv (via 03_classify.load), data/processed/debates.csv
Output: results/role_<table>[_masked].csv, results/role_settings_*.csv, summary printed

Usage: python scripts/08_role_switch.py            (main and checks)
       python scripts/08_role_switch.py masked     (names and camp words removed, as 03_classify masked)
       python scripts/08_role_switch.py settings   (other classifier settings, RQ2 only)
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


def fit(d, c=C.LR_C, min_df=C.MIN_DF):
    models = {}
    for p in PERS:
        vec, clf = C.model("lr", c, min_df)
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


# Change of side: date of the new government, and the start of the caretaker weeks (election day)
# before it, when there was one. Weekly analysis uses scoring models of other periods except P3.
SWITCH = {"Dec 2021": ("2021-12-08", "2021-09-26"), "Nov 2024": ("2024-11-07", "2024-11-07"),
          "May 2025": ("2025-05-06", "2025-02-23")}
WEEKS_BEFORE, EARLY, LATER = 6, 2, 6  # sitting weeks: before; 1-2 after; 3-6 after


def weekly(d, S, side):
    """Per change of side, switching party, scoring model and sitting week: level of the switchers'
    centred score, scaled so that 0 = parties that stayed in opposition and 1 = parties that stayed in
    government (gap of the six sitting weeks before). Only MPs with at least 3 speeches on each side
    of the change. Blocks: before (6 sitting weeks before the election or exit), caretaker (election
    to new government), early (sitting weeks 1-2 of the new government), later (sitting weeks 3-6)."""
    rows, blocks = [], []
    for name, a, b in CHANGES:
        start, election = SWITCH[name]
        g0 = d[d.per.isin([a, b])]
        n = g0.groupby(["speaker_id", "per"]).size().unstack()
        both = set(n.index[(n[a] >= 3) & (n[b] >= 3)])
        grp = groups_of(a, b, side, g0.party.unique())
        for m in [p for p in PERS if p not in (a, b, "P3")]:
            g = g0.assign(score=S[m][d.per.isin([a, b]).values])
            g["c"] = centred(g)
            g["grp"] = g.party.map(grp)
            g["phase"] = np.where(g.date < election, "before", np.where(g.date < start, "caretaker", "after"))
            g["week"] = pd.to_datetime(g.date).dt.to_period("W").dt.start_time.dt.date
            wk_b = sorted(g[g.phase == "before"].week.unique())[-WEEKS_BEFORE:]
            wk_a = sorted(g[g.phase == "after"].week.unique())
            g = g[(g.phase == "caretaker") | ((g.phase == "before") & g.week.isin(wk_b))
                  | ((g.phase == "after") & g.week.isin(wk_a[:LATER]))].copy()
            g["n_after"] = g.week.map({w: i + 1 for i, w in enumerate(wk_a)})
            g["block"] = np.select([g.phase == "before", g.phase == "caretaker", g.n_after <= EARLY],
                                   ["before", "caretaker", "early"], "later")
            pre = g[g.phase == "before"]
            gap = pre[pre.grp == "stayed-gov"].c.mean() - pre[pre.grp == "stayed-opp"].c.mean()
            for party in sorted(p for p, v in grp.items() if v in ("opp->gov", "gov->opp")):
                sw = g.speaker_id.isin(both) & (g.party == party)

                def level(x, swx):
                    return (x[swx].c.mean() - x[x.grp == "stayed-opp"].c.mean()) / gap

                for (ph, wk), x in g.groupby(["phase", "week"]):
                    if (sw[x.index]).sum() >= 3:
                        rows.append(dict(change=name, party=party, direction=grp[party], scored_by=m, phase=ph,
                                         week=wk, after_week=x.n_after.iloc[0] if ph == "after" else np.nan,
                                         n_speeches=int(sw[x.index].sum()), level=round(level(x, sw[x.index]), 2)))
                for bl in ["before", "caretaker", "early", "later"]:
                    x = g[g.block == bl].reset_index(drop=True)
                    swx = sw[g.block == bl].reset_index(drop=True)
                    if swx.sum() < 3:
                        continue
                    idx = x.groupby("debate_id").indices
                    ids = np.array(list(idx))
                    bs = []
                    for _ in range(B):
                        pick = np.concatenate([idx[i] for i in rng.choice(ids, len(ids))])
                        bs.append(level(x.iloc[pick].reset_index(drop=True), swx.iloc[pick].reset_index(drop=True)))
                    blocks.append(dict(change=name, party=party, direction=grp[party], scored_by=m, block=bl,
                                       n_speeches=int(swx.sum()), level=round(level(x, swx), 2),
                                       lo=round(np.nanquantile(bs, .025), 2), hi=round(np.nanquantile(bs, .975), 2)))
    bl = pd.DataFrame(blocks)
    # Share of the move (before -> later) already made in sitting weeks 1-2.
    wide = bl.pivot_table(index=["change", "party", "scored_by"], columns="block", values="level")
    share = ((wide.early - wide.before) / (wide.later - wide.before)).round(2).rename("early_share_of_move")
    bl = bl.merge(share.reset_index(), on=["change", "party", "scored_by"])
    return pd.DataFrame(rows), bl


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


def settings_check(d, side):
    """RQ2 (transfer on fully switched pairs, within_mp) for the main and each other classifier setting."""
    tr, mp = [], []
    for name, kw in ({"main": {}} | C.SETTINGS).items():
        print("setting", name, flush=True)
        _, S = fit(d, **kw)
        t = transfer(d, S, side)
        tr.append(t[t.pair == "new-gov vs new-opp"].assign(setting=name))
        mp.append(within_mp(d, S, side).assign(setting=name))
    return pd.concat(tr), pd.concat(mp)


def main():
    if "settings" in sys.argv:
        pd.set_option("display.width", 250, "display.max_rows", 500)
        d, side = prepare()
        tr, mp = settings_check(d, side)
        show("settings_transfer", tr)
        show("settings_within_mp", mp)
        return
    masked = "masked" in sys.argv
    tag = "_masked" if masked else ""
    pd.set_option("display.width", 250, "display.max_rows", 500)
    d, side = prepare(masked)
    models, S = fit(d)
    show("transfer", transfer(d, S, side), tag)
    show("within_mp", within_mp(d, S, side), tag)
    wk, bl = weekly(d, S, side)
    show("weekly", wk, tag)
    show("speed", bl, tag)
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
