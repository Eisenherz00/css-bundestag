"""Out-of-fold classifier scores for every sample speech (DESIGN.md §4).

Input:  data/processed/speeches.csv
Output: results/scores_<run>.csv  one row per scored speech: speech_id, debate_id, period, gov (1/0), score

One model per government period (the set of government parties is fixed inside a period).
Cross-validation: 5 folds grouped by debate (main) or by speaker (check); a test debate or
speaker is never seen in training.

Runs:
  main        logistic regression, folds by debate
  nb          multinomial Naive Bayes, folds by debate
  speaker     logistic regression, folds by speaker
  shuffled    logistic regression, labels shuffled inside each debate (must give AUC ~0.5)
  ministers   logistic regression, ministers/chancellor added to the government side
  lopo_<party> logistic regression, one party left out of training
  masked      logistic regression, names and explicit camp words removed from the text first
              (all speaker surnames in the data, party names, government/coalition/opposition words)
  C0.1, C10   logistic regression with weaker or stronger fit than the main C = 1 (see SETTINGS)
  mindf5, mindf20  logistic regression with words in at least 5 or 20 speeches instead of 10

Usage: python scripts/03_classify.py [run ...]   (default: all)
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import MultinomialNB

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SEED = 20261207
K = 5
MIN_WORDS = 100
LR_C = 1.0  # inverse regularisation strength of the main logistic regression
MIN_DF = 10  # a word must occur in at least this many training speeches

# Government periods (start inclusive), as in DESIGN.md §3.
PERIODS = [("P1 CDU/CSU+SPD", "2017-10-24"), ("P2 SPD+Greens+FDP", "2021-12-08"),
           ("P3 SPD+Greens", "2024-11-07"), ("P4 CDU/CSU+SPD", "2025-05-06")]
TOKEN = r"(?u)\b[^\W\d_]{2,}\b"  # words of letters only, at least 2


# Words that name a camp directly; removed in the "masked" run (lower case, regex on word starts).
CAMP_WORDS = [r"\w*regierung\w*", r"\w*koalition\w*", r"ampel\w*", r"\w*minister\w*", r"\w*kanzler\w*",
              r"opposition\w*", r"spd", r"cdu", r"csu", r"union\w*", r"afd", r"fdp", r"grün\w*", r"bündnis\w*",
              r"linke\w*", r"bsw", r"\w*demokrat\w*", r"freie\w*", r"alternative\w*", r"fraktion\w*",
              r"staatssekretär\w*", r"regierungsfraktion\w*", r"ampelkoalition\w*", r"groko", r"wagenknecht\w*"]


def mask_text(s, surnames):
    words = sorted(surnames, key=len, reverse=True)
    pat = re.compile(r"\b(?:" + "|".join(CAMP_WORDS + [re.escape(w) for w in words]) + r")\b", re.I)
    return s.str.replace(pat, " ", regex=True)


def period_of(dates):
    out = pd.Series(PERIODS[0][0], index=dates.index)
    for name, start in PERIODS[1:]:
        out[dates >= start] = name
    return out


def load(ministers=False, masked=False):
    cols = ["speech_id", "debate_id", "date", "speaker_id", "speaker", "party", "position", "speaker_type",
            "n_words", "in_sample", "text"]
    s = pd.read_csv(ROOT / "data/processed/speeches.csv", usecols=cols, dtype={"speaker_id": str})
    if not ministers:
        d = s[s.in_sample].copy()
        d["gov"] = (d.position == "government").astype(int)
    else:
        # Ministers/chancellor count as government; rebuild the both-sides rule with them.
        mem = (s.speaker_type == "member") & s.position.notna()
        mins = s.speaker_type == "government_member"
        d = s[(mem | mins) & (s.n_words >= MIN_WORDS)].copy()
        d["gov"] = ((d.position == "government") | (d.speaker_type == "government_member")).astype(int)
        both = d.groupby("debate_id").gov.agg(lambda g: g.nunique() == 2)
        d = d[d.debate_id.map(both)]
    d["period"] = period_of(d.date)
    if masked:
        names = s.speaker.dropna().str.split().str[-1].str.lower()
        surnames = {n for n in names.unique() if len(n) >= 3 and n.isalpha()}
        d["text"] = mask_text(d.text, surnames)
    return d.reset_index(drop=True)


def model(kind, c=LR_C, min_df=MIN_DF):
    if kind == "nb":
        return CountVectorizer(token_pattern=TOKEN, min_df=min_df, max_df=0.5), MultinomialNB(alpha=1.0)
    return (TfidfVectorizer(token_pattern=TOKEN, min_df=min_df, max_df=0.5, sublinear_tf=True),
            LogisticRegression(C=c, max_iter=2000, class_weight="balanced"))


def oof_scores(d, kind="lr", group="debate_id", shuffle=False, leave_out=None, c=LR_C, min_df=MIN_DF):
    rng = np.random.default_rng(SEED)
    out = []
    for per, g in d.groupby("period"):
        g = g.copy()
        if shuffle:
            g["gov"] = g.groupby("debate_id").gov.transform(lambda x: rng.permutation(x.values))
        g["score"] = np.nan
        for tr, te in GroupKFold(n_splits=K).split(g, groups=g[group]):
            if leave_out:  # party never seen in training
                tr = tr[(g.party.iloc[tr] != leave_out).values]
            vec, clf = model(kind, c, min_df)
            X = vec.fit_transform(g.text.iloc[tr])
            clf.fit(X, g.gov.iloc[tr])
            Xt = vec.transform(g.text.iloc[te])
            sc = clf.predict_log_proba(Xt) if kind == "nb" else None
            g.iloc[te, g.columns.get_loc("score")] = (sc[:, 1] - sc[:, 0]) if kind == "nb" else clf.decision_function(Xt)
        out.append(g)
        print(f"  {per}: {len(g)} speeches", flush=True)
    return pd.concat(out)[["speech_id", "debate_id", "date", "period", "party", "speaker_type", "gov", "score"]]


RUNS = {
    "main": dict(kind="lr"),
    "nb": dict(kind="nb"),
    "speaker": dict(kind="lr", group="speaker_id"),
    "shuffled": dict(kind="lr", shuffle=True),
    "ministers": dict(kind="lr", ministers=True),
    "masked": dict(kind="lr", masked=True),
}
# Classifier settings other than the main one (DESIGN.md §6): separability depends on them.
SETTINGS = {"C0.1": {"c": 0.1}, "C10": {"c": 10.0}, "mindf5": {"min_df": 5}, "mindf20": {"min_df": 20}}
for _k, _s in SETTINGS.items():
    RUNS[_k] = dict(kind="lr", **_s)
# Leave one party out of training (DESIGN.md §6); evaluated on pairs involving that party.
LOPO = {"CDUCSU": "CDU/CSU", "SPD": "SPD", "AfD": "AfD", "Greens": "BÜNDNIS 90/DIE GRÜNEN", "FDP": "FDP",
        "Linke": "DIE LINKE"}
for _k, _p in LOPO.items():
    RUNS["lopo_" + _k] = dict(kind="lr", leave_out=_p)


def main():
    RES.mkdir(exist_ok=True)
    runs = sys.argv[1:] or list(RUNS)
    cache = {}
    for r in runs:
        opts = dict(RUNS[r])
        key = (opts.pop("ministers", False), opts.pop("masked", False))
        if key not in cache:
            cache[key] = load(*key)
        print(f"run {r}", flush=True)
        oof_scores(cache[key], **opts).to_csv(RES / f"scores_{r}.csv", index=False)


if __name__ == "__main__":
    main()
