"""Figures for the paper and talk.

fig_speed   (RQ3) how a party's language moves around a change of side, in two panels: parties
            entering government and parties leaving it. y = change in how government-like the
            switchers' speeches are, relative to the six sitting weeks before (0 = no change;
            1 = the whole gap between the parties that kept their side). One scoring model per
            change: P4 for Dec 2021 (the only large period outside it), P4 for Nov 2024 (no FDP in
            it), P2 for May 2025 (its party habits point against the new roles). Bars: 95% interval
            of the block level (bootstrap over debates), shifted by the same "before" value.

Input:  results/role_speed.csv (scripts/08_role_switch.py)
Output: results/fig_speed.png, results/fig_speed.pdf

Usage: python scripts/09_figures.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

MODEL = {"Dec 2021": "P4", "Nov 2024": "P4", "May 2025": "P2"}
BLOCKS = ["before", "caretaker", "early", "later"]
XLAB = ["6 sitting weeks\nbefore", "election to\nnew government", "sitting weeks\n1–2 after", "sitting weeks\n3–6 after"]
# Categorical slots 1-3 of the validated default palette (all-pairs pass); direct labels relieve contrast.
COLOR = {"CDU/CSU": "#257de0", "FDP": "#f47230", "BÜNDNIS 90/DIE GRÜNEN": "#00b894"}
MARKER = {"CDU/CSU": "o", "FDP": "s", "BÜNDNIS 90/DIE GRÜNEN": "D"}
SHORT = {"CDU/CSU": "CDU/CSU", "FDP": "FDP", "BÜNDNIS 90/DIE GRÜNEN": "Greens"}
DODGE = {"CDU/CSU": -0.07, "FDP": 0.0, "BÜNDNIS 90/DIE GRÜNEN": 0.07}  # keep interval bars apart
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def spread(ys, gap=0.11):
    """Label positions: same order as ys, at least `gap` apart."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for k in range(1, len(order)):
        a, b = order[k - 1], order[k]
        out[b] = max(out[b], out[a] + gap)
    shift = (sum(out) - sum(ys)) / len(ys)  # recentre around the data
    return [y - shift for y in out]


def fig_speed():
    t = pd.read_csv(RES / "role_speed.csv")
    t = t[t.scored_by == t.change.map(MODEL)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    panels = [("opp->gov", "Into government"), ("gov->opp", "Out of government")]
    for ax, (direction, title) in zip(axes, panels):
        labels = []
        for (change, party), x in t[t.direction == direction].groupby(["change", "party"]):
            x = x.set_index("block").reindex([b for b in BLOCKS if b in set(x.block)])
            base = x.level["before"]
            pos = [BLOCKS.index(b) + DODGE[party] for b in x.index]
            y, lo, hi = x.level - base, x.lo - base, x.hi - base
            c = COLOR[party]
            ax.vlines(pos, lo, hi, color=c, lw=1.2, alpha=0.45, zorder=2)
            ax.plot(pos, y, color=c, lw=2, marker=MARKER[party], ms=7, mec="white", mew=1.5, zorder=3)
            labels.append((y.iloc[-1], pos[-1], f"{SHORT[party]} {change[-4:]}", c))
        for (y0, x0, txt, c), yl in zip(labels, spread([l[0] for l in labels])):
            ax.annotate(txt, (x0, y0), xytext=(x0 + 0.22, yl), va="center", fontsize=9.5, color=TEXT,
                        arrowprops=dict(arrowstyle="-", color=c, lw=0.8, shrinkA=0, shrinkB=4))
        ax.axhline(0, color=MUTED, lw=1, zorder=1)
        ax.set_title(title, loc="left", fontsize=12, color=TEXT, fontweight="bold")
        ax.set_xticks(range(4), XLAB, fontsize=8.5, color=MUTED)
        ax.set_xlim(-0.3, 4.45)
        ax.set_ylim(-0.85, 1.3)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(axis="y", colors=MUTED, labelsize=9, length=0)
        ax.tick_params(axis="x", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Change in how government-like they sound\n(1 = the whole government–opposition gap)",
                       fontsize=9.5, color=MUTED)
    handles = [plt.Line2D([], [], color=COLOR[p], marker=MARKER[p], lw=2, ms=7, mec="white", label=SHORT[p])
               for p in COLOR]
    fig.legend(handles=handles, loc="upper left", ncol=3, frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.005, 0.955))
    fig.suptitle("Parties entering government change their language at once; parties leaving it, slowly",
                 x=0.01, ha="left", fontsize=12.5, color=TEXT)
    fig.text(0.01, 0.005, "Same MPs before and after. Bars: 95% intervals. FDP 2024 had no election in between.",
             fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    for ext in ["png", "pdf"]:
        fig.savefig(RES / f"fig_speed.{ext}", dpi=200)
    print("results/fig_speed.png, results/fig_speed.pdf")


if __name__ == "__main__":
    fig_speed()
