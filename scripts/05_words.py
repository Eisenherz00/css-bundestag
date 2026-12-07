"""What the classifier uses (DESIGN.md §6): weights, permutation importance, LIME.

Input:  data/processed/speeches.csv
Output: results/top_words.csv          largest logistic-regression weights per period (model on all data)
        results/perm_importance.csv    drop in within-debate AUC when a word is permuted (held-out folds)
        results/lime_examples.csv      LIME word weights for a random sample of held-out speeches

Usage: python scripts/05_words.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from importlib import import_module

c = import_module("03_classify")
e = import_module("04_evaluate")

RES = c.RES
N_PERM_WORDS = 60   # words with the largest |weight| tested per fold
N_LIME = 8          # speeches per period


def within_auc(debates, y, s):
    d = pd.DataFrame({"debate_id": debates, "gov": y, "score": s})
    return e.debate_auc(d).auc.mean()


def main():
    rng = np.random.default_rng(c.SEED)
    d = c.load()
    top, perm, lime_rows = [], [], []
    from lime.lime_text import LimeTextExplainer
    expl = LimeTextExplainer(class_names=["opposition", "government"], random_state=c.SEED)
    for per, g in d.groupby("period"):
        vec, clf = c.model("lr")
        X = vec.fit_transform(g.text)
        clf.fit(X, g.gov)
        voc = np.array(vec.get_feature_names_out())
        w = clf.coef_[0]
        o = np.argsort(w)
        for side, idx in (("government", o[::-1][:40]), ("opposition", o[:40])):
            top += [(per, side, rank + 1, voc[i], w[i]) for rank, i in enumerate(idx)]
        # Permutation importance on held-out debates.
        for fold, (tr, te) in enumerate(c.GroupKFold(n_splits=c.K).split(g, groups=g.debate_id)):
            vec, clf = c.model("lr")
            Xtr = vec.fit_transform(g.text.iloc[tr]); clf.fit(Xtr, g.gov.iloc[tr])
            Xte = vec.transform(g.text.iloc[te]).tocsc()
            gte = g.iloc[te]
            s0 = clf.decision_function(Xte)
            base = within_auc(gte.debate_id.values, gte.gov.values, s0)
            v = np.array(vec.get_feature_names_out())
            for j in np.argsort(-np.abs(clf.coef_[0]))[:N_PERM_WORDS]:
                col = Xte[:, j].toarray().ravel()
                # Linear model: permuting column j shifts each score by w_j * (new - old).
                s = s0 + clf.coef_[0][j] * (rng.permutation(col) - col)
                perm.append((per, fold, v[j], clf.coef_[0][j], base - within_auc(gte.debate_id.values, gte.gov.values, s)))
            if fold == 0:
                pipe = lambda texts: clf.predict_proba(vec.transform(texts))
                for i in rng.choice(len(gte), N_LIME, replace=False):
                    r = gte.iloc[i]
                    ex = expl.explain_instance(r.text, pipe, num_features=10, num_samples=1000)
                    p = pipe([r.text])[0, 1]
                    lime_rows.append((per, r.speech_id, r.party, r.gov, round(p, 3),
                                      "; ".join(f"{t} {wt:+.3f}" for t, wt in ex.as_list())))
        print(per, "done", flush=True)
    pd.DataFrame(top, columns=["period", "side", "rank", "word", "weight"]).to_csv(RES / "top_words.csv", index=False)
    pi = pd.DataFrame(perm, columns=["period", "fold", "word", "weight", "auc_drop"])
    pi.groupby(["period", "word"]).agg(weight=("weight", "mean"), auc_drop=("auc_drop", "mean"),
                                       folds=("fold", "size")).reset_index() \
      .sort_values(["period", "auc_drop"], ascending=[True, False]).to_csv(RES / "perm_importance.csv", index=False)
    pd.DataFrame(lime_rows, columns=["period", "speech_id", "party", "gov", "p_gov", "lime"]).to_csv(
        RES / "lime_examples.csv", index=False)


if __name__ == "__main__":
    main()
