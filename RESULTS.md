# Results

Design, measures and hypotheses: [DESIGN.md](DESIGN.md). All numbers come from the tables in `results/`
(file names in brackets). Intervals are 95% bootstrap intervals.

## Verdict on each hypothesis

| Research question | Hypothesis | Verdict | Key number |
|---|---|---|---|
| **RQ1** How well can the two sides be told apart within a debate? | **H1** clearly above chance | supported | within-debate AUC 0.949 [0.947, 0.952]; shuffled labels 0.506 |
| **RQ2** Does a party's language move to its new side? | **H2** the same MPs move towards the new side | supported in part: about half of the gap follows the side, half stays with the party | same MPs move 40–70% of the gap (FDP 2024: 30–40%); transfer AUC on fully switched pairs 0.58–0.69, not ~0.95 (pure side) and not ~0.05 (pure party) |
| **RQ3** Do external events move the gap? | **H3** rally effect: the gap falls on affected topics | not supported; no detectable effect in either direction | pooled difference in differences −0.002 [−0.039, 0.031] |

Described without a hypothesis: contested topics are slightly more separable than cooperative ones
(RQ1, difference 0.036 [0.028, 0.043] AUC); parties entering government move fast, before taking
office, parties leaving move later and less clearly (RQ2, timing).

## RQ1: How large is the gap, and where?

- Within the same debate, a government speech is rated more government-like than an opposition speech
  in 95 of 100 pairs (`rq1.csv`). Per period 0.95–0.96, except the short P3 (0.88, 98 debates).
- The measure is robust to the obvious shortcuts (`checks.csv`): Naive Bayes 0.932, folds by speaker
  0.925, names and camp words removed 0.937, ministers added 0.951.
- **Read with care:** within one period the government parties are fixed, so this AUC mixes the side
  with party habit. The pairs that involve the AfD are almost perfectly separated (0.97–0.99); pairs
  of two centre parties are lower (e.g. SPD vs FDP in P1 0.92, FDP vs CDU/CSU in P2 0.90;
  `party_pairs.csv`). The 0.95 is therefore an upper bound for the role effect, and RQ2 is needed
  to separate the two.
- Topics (`rq1_topics.csv`): from 0.98 (Energie) to 0.90 (Politisches Leben, Parteien). The spread
  between topics is larger than with shuffled topic labels (SD 0.017 vs 0.007 at the 95th percentile,
  p = 0.001). Contested topics are 0.036 above cooperative ones. The difference is real but
  small compared with the overall level; the contested group is dominated by budget and tax debates
  (892 of 1,387 debates).

## RQ2: Does the language follow the side?

![Side or party](results/fig_side.png)

- **Same MPs before and after** (`role_within_mp.csv`): every one of the five moves goes towards the
  new side, in every scoring model, with intervals away from 0 and from 1.
  - Dec 2021: Greens and FDP into government 0.57–0.58 of the gap (92 MPs); CDU/CSU out 0.63–0.70 (129 MPs).
  - Nov 2024, FDP out, same parliament and no election: 0.32–0.39 (19 MPs, intervals 0.15–0.61).
  - May 2025: CDU/CSU into government 0.58–0.65 (20 MPs); Greens out 0.43–0.46 (17 MPs).
  - Unchanged with names and camp words removed (`_masked`), with speech length adjusted (`_length`)
    and without the caretaker weeks (`role_no_transition_within_mp.csv`).
- **Transfer** (`role_transfer.csv`): a model trained in one period scores another; on pairs where both
  parties changed sides, party habit and side point in opposite directions. Between the three large
  periods (P1, P2, P4) the AUC is 0.58–0.69: the side wins, but far less clearly than on pairs that
  kept their side (0.93–0.97).
- **A counter-case:** with P3 involved, the same comparison gives 0.37–0.48 (P1→P3 0.37 [0.31, 0.44],
  P4→P3 0.42 [0.34, 0.49]): here party habit wins. P3 is short (98 debates), is an election campaign,
  and its only fully switched pair is Greens vs CDU/CSU. It is reported, not discarded: the side
  effect is not universal across all period pairs.
- **Reading:** roughly half of the gap belongs to the side and half to the party. The smallest move is
  the FDP in 2024, the one change without an election, and also the party that was in open conflict
  with its partners (DESIGN.md §7).
- **On the scale:** "1 = the whole gap" is the gap between the parties that kept their side before
  the change: always SPD on the government side, and AfD and Die Linke on the opposition side. The
  opposition reference is two parties at the edge of the spectrum, so the gap is large, and a move
  of 0.5 is half of a large gap. The share depends on this reference; the direction of the move does not.

### RQ2, timing: how fast?

![Speed](results/fig_speed.png)

- **Parties entering government** (Greens and FDP 2021, CDU/CSU 2025) make most of their move in the
  weeks between the election and the new government, before they hold office, and reach or overshoot
  their later level in sitting weeks 1–2 (share of the move made by weeks 1–2: 1.25–1.44;
  `role_speed.csv`). The move starting **before** taking office was not expected. Possible
  reasons are coalition talks, anticipating the new role, or the agenda of those weeks; the data
  cannot tell these apart.
- **Parties leaving government** move later and less clearly: CDU/CSU 2021 has made 0.19 of its move by
  weeks 1–2; FDP 2024 0.41 (P4 model) or 1.13 (P1 model); Greens 2025 0.57–0.84.
- **Limits:** the caretaker and weeks 1–2 blocks rest on 5–42 speeches per party, and the intervals are
  wide (often ±0.3–0.5 of the gap). The speed for parties leaving depends on the scoring model. The
  asymmetry between entering and leaving is a pattern across six moves, not a firm estimate for any
  single one.

## RQ3: Do external events move the gap?

- All six events were confirmed by public attention (top 10 on German Wikipedia within a week;
  `event_check.csv`).
- Pooled over all events: −0.002 [−0.039, 0.031] (`rq4_pooled.csv`), stable when leaving out any one
  event. Effects larger than about 0.04 AUC on the affected topics can be ruled out on average.
- Single events rest on 6–28 debates per topic group. Halle (+0.16 [0.04, 0.32], 6 debates before
  and after) is the only clear single result, it is one of six tests, and it is not significant at
  eight sitting weeks (0.05 [−0.02, 0.13]). It is not read as evidence.
- Each side against itself: government speeches on affected topics become slightly more
  government-like after events (pooled +0.14 SD [0.00, 0.29]); opposition speeches do not change.
- **Reading, as contrast to RQ2:** changing sides moves the same MPs by half of the gap; the events
  studied here move it by less than can be detected. The gap is mainly a feature of the parliamentary
  roles and the parties, not of the news situation.

## What the model uses

Words with a government weight in all three large periods although the government parties change
(`role_side_words.csv`): *wichtig, gemeinsam, vereinbart, dankbar, freue, stärken, schaffen,
Herausforderungen*: having agreed, being glad, and building. Words with an opposition weight in all
three: *Bundesregierung, Regierung, doch, fehlt, wäre, statt, leider, endlich, zustimmen*: addressing
the government, what is missing, and what should be done instead. This fits a defend/question role
more than policy content (DESIGN.md §6, check 1).

## Main limits

1. The 0.95 of RQ1 is not a pure role measure (see RQ1); the role share comes from RQ2.
2. Only one change of side without an election (FDP 2024, 19 MPs); the two others come with a new
   parliament and agenda.
3. The share of the gap depends on the reference parties (see RQ2).
4. The timing analysis (RQ2) rests on few speeches per block; RQ3 has low power per event.
5. Word counts cannot separate a change of role from a change of policy view (DESIGN.md §6–§7).
