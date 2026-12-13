# Study design

**Working title:** Seat or party? How the government–opposition divide shapes speech in the Bundestag

## Abstract (draft)

In parliamentary systems, votes split mainly along the line between government and opposition. Do speeches split the same way, and if so, is that because of who the speakers are or because of where they sit? This paper uses Bundestag plenary transcripts from October 2017 to November 2026. The language gap between government and opposition is measured by how well a classifier can tell their speeches apart from word use alone, comparing speeches only within the same debate. The period contains three changes of side: in December 2021 the Greens and the FDP entered government and the CDU/CSU left it; in November 2024 the FDP left; in May 2025 the CDU/CSU returned and the Greens left. The same members of parliament can therefore be observed on both sides. The paper asks how large the gap is, how much of it follows the side rather than the party, how fast a party's language changes after it switches, and whether external events move the gap.

Results and the verdict on each hypothesis: [RESULTS.md](RESULTS.md).

## 1. Research questions

**Background.** Roll-call votes in most legislatures split mainly between government and opposition, not along left and right (Hix & Noury 2016). Votes, however, are tightly controlled by the party groups, while access to the floor and the content of speeches leave more room (Proksch & Slapin 2015). Peterson & Spirling (2018) treat classification accuracy as a measure of polarisation, predicting MPs' party from their speeches in the UK House of Commons. For the Bundestag, Biessmann (2016, preprint) separated government from opposition speeches of the 17th and 18th terms with an F1 of about 0.85 to 0.87, on a random split of speeches, without holding debate or topic fixed, and without being able to tell side from party. A government party defends what has been decided; an opposition party questions it and asks for more. If this role shapes speech, a party's language should change when it changes sides, even though its members, its programme and its topics stay largely the same.

**Setting:** ordinary members of the Bundestag, plenary speeches, 24.10.2017 to 30.11.2026, compared within the same debate (same agenda item, same day).

- **RQ1 (descriptive):** Within the same debate, how well can speeches by government and opposition members be told apart from their words alone?
- **RQ2 (comparative, core):** When a party changes sides, does its members' language move to the new side?
- **RQ3 (relationship, contrast):** Does the gap on a topic change after a major external event affecting that topic?

The question types (descriptive, comparative, relationship) follow the course exercise on research questions, hypotheses and measures; each RQ has one hypothesis. RQ2 uses the changes of side as natural comparisons; RQ2 and RQ3 show associations in time, not proven causal effects.

## 2. Hypotheses

Within one government period, "government" is always the same set of parties, so a gap could be party habit rather than the government–opposition divide. RQ2 separates the two with the changes of side.

- **H1.** Within the same debate, separability is clearly above chance (within-debate AUC above 0.5).
- **H2.** When a party changes sides, its members' language moves towards the new side: a model trained in one period rates the party's speeches as belonging to its *new* side, and the same MPs move towards it. If H2 fails, the language belongs to the party: speeches are rated as belonging to the *old* side and the same MPs do not move.
- **H3 (rally effect, Mueller 1970).** After an event that threatens the country, the camps move closer together, so separability falls on the affected topic. The opposite, a conflict effect (the opposition uses the event to attack the government), would show as a rise.

Described without a hypothesis:
- **Topics (part of RQ1):** on which official policy topics (Sachgebiete) the gap is largest and smallest, and whether topics where government and opposition disagree on basic goals are more separable than topics where the parliament often acts together. *Contested* = Migration und Aufenthaltsrecht; Energie; Öffentliche Finanzen, Steuern und Abgaben. *Cooperative* = Außenpolitik und internationale Beziehungen; Verteidigung.
- **Timing (part of RQ2):** how quickly the language moves after a change of side, at once or over the following months, for parties entering and parties leaving government.

In the scripts and result file names, the topic comparison is labelled H1b, the timing analysis RQ3 (`role_weekly*.csv`, `role_speed*.csv`, `fig_speed`) and the event analysis RQ4 (`rq4_*.csv`, `event_check.csv`).

## 3. Data

- Official plenary protocols (DIP), 24.10.2017 to 30.11.2026 (first sitting of the 19th term to the last sitting before 30.11.2026, on 27.11.2026). Built by `scripts/01_fetch_dip.py` (download into dated snapshots under `data/raw/`) and `scripts/02_build_speeches.py` (tables in `data/processed/`). API requests, JSON and XML handling and pauses between requests follow the course API lab and web scraping exercise. Earlier data from the 18th term is left out: its protocols are not split into speeches and agenda items.
- `speeches.csv`: 64,371 spoken speeches; `text` holds only the speaker's own words (chair, interposed questions by others and comments removed). Speeches only handed in for the record (Anlagen) are left out. `debates.csv`: 4,878 debates.
- **Unit:** one speech. **Debate:** one agenda item of one sitting. It is linked to every procedure whose listed speeches it contains (same page and speaker).
- **Included (main analysis):** ordinary members (`speaker_type == member`) with a government/opposition position and at least 100 own words.
- **Excluded from the main analysis:** ministers, state secretaries and the chancellor (no position in the data; they speak in an executive role); chairs; representatives of the federal states; the parliamentary commissioner for the armed forces.
- **Robustness:** ministers and the chancellor added to the government side (see §6).
- **Main sample (`in_sample`):** 50,213 speeches in 4,712 debates that have at least one included speech from each side.
- **Government periods** (by sitting date): P1 CDU/CSU and SPD until 07.12.2021, including the caretaker weeks after the 2021 election; P2 SPD, Greens and FDP from 08.12.2021 (Scholz elected); P3 SPD and Greens from 07.11.2024 (Scholz announced Lindner's dismissal on 06.11.2024; the FDP ministers left office on 07.11.2024); P4 CDU/CSU and SPD from 06.05.2025 (Merz elected). All other groups (incl. BSW and Die Linke as groups) are opposition; members without a group have no position.
- **Changes of side:**

  | Date | Into government | Out of government | Kept their side |
  |---|---|---|---|
  | 08.12.2021 | Greens, FDP | CDU/CSU | SPD (government); AfD, Die Linke (opposition) |
  | 07.11.2024 | – | FDP | SPD, Greens (government); AfD, CDU/CSU, Die Linke (opposition) |
  | 06.05.2025 | CDU/CSU | Greens | SPD (government); AfD, Die Linke (opposition) |

  The 2021 and 2025 changes follow an election (new members, new agenda); the 2024 change happens within one parliament with the same members. BSW (few speeches, only from 2024) is left out of RQ2.
- **Topic:** the 28 official Sachgebiet labels, unchanged, taken from all procedures of the debate. A debate can have several (66% of sample debates do); 200 sample debates have no linked procedure and no topic.

## 4. Measurement

Following the four levels of Adcock & Collier (2001), as in the course exercise on research questions, hypotheses and measures. Classification performance as a substantive measure of how different two groups' language is follows Peterson & Spirling (2018); the course exercise gives an applied example, Ball (2022):

| Level | In this study |
|---|---|
| Background concept | Language difference between government and opposition |
| Systematised concept | How well speeches by the two sides in the same debate can be told apart from their words; split into a part that follows the side and a part that stays with the party |
| Indicators | (a) within-debate AUC on held-out debates (RQ1, RQ3); (b) transfer AUC on pairs of parties that both changed sides (RQ2); (c) shift of the same MPs as a share of the gap (RQ2) |
| Score | One value per period and topic (RQ1), per change of side and per sitting week (RQ2), per event and topic (RQ3) |

- **Classifier:** logistic regression on tf-idf weighted word counts (sublinear), words of at least two letters in at least 10 speeches; Naive Bayes on raw counts as a second model (bag of words, document-term matrix, supervised text classification: course lecture 9). One model per government period, because inside a period the government parties are fixed.
- **(a) Within-debate AUC:** for each test debate, take every pair of one government and one opposition speech, and count how often the classifier rates the government speech as more "government-like" (ties ½). 0.5 = chance, 1 = perfect. Averaged over the debates of a group. Test debates are held out completely (5-fold cross-validation grouped by debate); grouped by speaker as a check.
- **(b) Transfer AUC (side or party):** the model of period A scores the debates of period B, with the sides of period B. Pairs are split by whether each party kept or changed its side. On pairs where *both* parties changed sides (e.g. Greens/FDP in government against CDU/CSU in opposition, scored by the P1 model), party habit and side point in opposite directions: H2 predicts an AUC above 0.5; if the language belongs to the party, the AUC is well below 0.5 (close to 1 − the usual AUC). Pairs where both parties kept their side serve as the reference.
- **(c) Same MPs before and after:** for a change of side from period A to B, a model of a third period (neither A nor B, so both sides are held out) scores all speeches; each score is centred on its debate mean, so the comparison stays within debates. For each MP with at least three speeches on each side, the change of their mean score from A to B. The change of switchers minus the change of MPs whose party kept the side (difference in differences, as in the course lecture 1 example, Brodeur et al. 2021), divided by the government–opposition gap of the parties that kept their side in period A. 0 = no move, 1 = moved the whole gap.
- **Uncertainty:** bootstrap over debates (a, b) or MPs (c).

## 5. Analysis

- **RQ1:** within-debate AUC over all debates and per period. Per Sachgebiet: only topics with at least 100 sample debates (26 of 28; Sport and Deutsche Einheit drop out). A debate counts for each of its labels; check with single-label debates only. Is the spread between topics larger than when topic labels are shuffled across debates (permutation test, course lecture 5)? Contested against cooperative topics. Results also as "x in 100 pairs wrong".
  - **Supplementary (MOB, Zeileis et al. 2008; course lecture 5):** a model-based tree on the held-out scores, splitting by topic labels, period, procedure type and initiator, as exploration (`scripts/06_mob.R`). Speeches in one debate are not independent, so the split tests are too liberal; read as exploration only.
- **RQ2** (`scripts/08_role_switch.py`): (b) for every ordered pair of periods, focusing on pairs where both parties changed sides; (c) for each change of side, scored by each model that is neither before nor after. Main evidence: the 2024 FDP change (same parliament); the 2021 and 2025 changes as further cases, restricted to MPs present on both sides.
- **RQ2, timing** (`scripts/08_role_switch.py`): all six moves of a party (three changes of side), MPs with at least three speeches on each side. Per sitting week, the switchers' score centred within debate, scaled so that 0 = the parties that stayed in opposition in the same week and 1 = the parties that stayed in government (gap of the six sitting weeks before). Scored by the models of the other large periods (Dec 2021: P4; Nov 2024: P1, P4; May 2025: P1, P2). Four blocks: the six sitting weeks before the election (2021, 2025) or the exit (2024); the caretaker weeks between election and new government; sitting weeks 1–2 of the new government; sitting weeks 3–6. Speed = share of the move from "before" to "weeks 3–6" already made in weeks 1–2. Main evidence: the 2024 FDP exit (no election in between); in 2021 and 2025 the caretaker weeks also show whether the move starts before the new government takes office.
- **RQ3 (contrast):** compare the change in separability (after minus before) on affected topics with the change on all other topics (difference in differences).
  - **Events:** Chemnitz (26.08.2018), Halle (09.10.2019), Hanau (19.02.2020), Hamas attack (07.10.2023), COVID-19 (11.03.2020, declared a pandemic by the WHO), invasion of Ukraine (24.02.2022). Chosen from external sources only.
  - **Confirmation by public attention** (`scripts/07_confirm_events.py`): on the event day or one of the 7 days after it, an article about the event is among the 100 most-viewed articles of German Wikipedia. Ranks rather than raw views, because total traffic changes over the years.
  - **Affected topics:** Chemnitz: migration, domestic security. Halle, Hanau: domestic security. Hamas: foreign policy, defence, Europe. COVID-19: health. Ukraine: foreign policy, defence.
  - **Window:** four sitting weeks before and after, with no change of government, election or dissolution inside (about two calendar months each; the Bundestag sits about 22 weeks a year). Eight sitting weeks as a check, for the events where such a window fits.
  - **Judging the size:** against ordinary dates without an event (placebo dates). **Pooled:** one difference in differences over the stacked windows of all events, also leaving out one event at a time. **Each side against itself:** the same comparison on the score of government and of opposition speeches separately.
  - **Reading:** RQ3 is the contrast to RQ2. If a change of side moves language a lot and external events barely move it, the gap is mainly a feature of the parliamentary roles.
  - Kabul and Solingen do not fit the window and are left out.

## 6. Validity checks

Reliability and validity of the measure follow course lecture 1 and the course exercise on research questions, hypotheses and measures.

- **Shuffled labels:** with government/opposition labels shuffled inside each debate, AUC must be close to 0.5.
- **Names and camp words:** rerun RQ1 and RQ2 (with timing) with all speaker surnames, party names and words such as Regierung, Koalition, Ampel, Minister, Kanzler, Opposition removed from the text; the conclusions should not depend on them.
- **Party, not side:** leave one party out of training and test on it; results per pair of parties. RQ2 addresses this directly.
- **What the model uses** (interpretable machine learning, course lecture 6): largest logistic-regression weights per period; permutation importance (Fisher et al. 2018) on held-out debates; LIME (Ribeiro et al. 2016) for a sample of single speeches. The author reads the top words and a sample of correctly and wrongly classified speeches to judge whether the model picks up policy content, the defend/question role, or noise.
- **Ministers:** rerun with ministers and the chancellor included; the conclusions should not change.
- **Classifier settings:** rerun RQ1 (within-debate AUC) and RQ2 (transfer on fully switched pairs, same MPs) with C = 0.1 and 10 instead of 1, and with words in at least 5 or 20 speeches instead of 10; the conclusions should not change.
- **Further checks:**
  1. *Side words across periods:* words with a government weight in each of the P1, P2 and P4 models (P3 is too small for stable weights) although the government parties change (e.g. words of having decided and agreed) against words whose weight flips with a party. Expectation under H2: the stable side words are about defending decisions and questioning or demanding, not about policy content.
  2. *Transition weeks out:* RQ2 without the sitting weeks between an election and the election of the new chancellor (26.09.–07.12.2021; 23.02.–05.05.2025), where the old government only governs as caretaker.
  3. *Speech length:* RQ1 (overall, topics, contested against cooperative) and RQ2 (c) with scores adjusted for the number of words of a speech (residual of the score on its log number of words).
  4. *Per topic:* the 2021 change (the largest) by Sachgebiet, speeches of MPs present on both sides, scored by the P4 model: on which topics does the language of switchers move most?
- **Role, not policy view:** the government side defends, the opposition questions. RQ2 treats this role as the object of study; whether a part of the side gap is also a change of policy view cannot be separated with word counts alone (see §7).

## 7. Limits

- Separability depends on the classifier, its settings and the amount of data, not only on real language differences (as noted by Ball 2022). P3 is short (about 1,100 speeches) and falls in an election campaign; models trained on it and tests on it are weak and are reported as such.
- Word counts ignore negation, quotation and irony.
- The 2021 and 2025 changes of side come with an election: new members and a new agenda. The same-MP comparison and the comparison with parties that kept their side remove much of this, but not differences between topics that only the new government brings up.
- The FDP was in government in an unusually open conflict with its partners, so its shift in 2024 may be smaller than for a typical change of side; only one change of side within a parliament is available. In 2021 and 2025 the months between election and new government contain few sittings, so the caretaker block is small, and "after" also means a new parliament.
- Topics overlap (several labels per debate) and differ in who speaks and what is tabled.
- RQ3: few debates per event and topic; the Hanau and COVID-19 windows overlap; after COVID-19 and the invasion of Ukraine many debates on other topics (health, energy, public finance) also dealt with the event, so the comparison group is affected too.

## 8. Open questions

- Whether ministers, scored by the same models, sound more "government-like" than their own party's MPs (a further role comparison inside the government side).

## 9. Paper structure

1. Introduction: government vs opposition in votes and in words; side or party?
2. Data: protocols, debates, topics, three changes of side
3. Measuring the gap: within-debate classification, transfer, same MPs
4. RQ1: how large is the gap, and on which topics
5. RQ2: does the language follow the side, and how fast?
6. RQ3: external events as contrast
7. Discussion and limits
8. Conclusion

## References

- Adcock, R., & Collier, D. (2001). Measurement validity: A shared standard for qualitative and quantitative research. *American Political Science Review*, 95(3), 529–546. https://doi.org/10.1017/S0003055401003100
- Ball, S. (2022). *Language differences and accommodation in Amazon book reviews* (course paper, University of Oxford, 22 April 2022). https://github.com/s-ball-10/nlp-gender-project
- Biessmann, F. (2016). Automating political bias prediction. arXiv:1608.02195 (preprint, not peer-reviewed).
- Brodeur, A., Clark, A. E., Fleche, S., & Powdthavee, N. (2021). COVID-19, lockdowns and well-being: Evidence from Google Trends. *Journal of Public Economics*, 193.
- Fisher, A., Rudin, C., & Dominici, F. (2018). Model class reliance: Variable importance measures for any machine learning model class, from the "Rashomon" perspective. arXiv:1801.01489 (preprint).
- Hix, S., & Noury, A. (2016). Government-opposition or left-right? The institutional determinants of voting in legislatures. *Political Science Research and Methods*, 4(2), 249–273. https://doi.org/10.1017/psrm.2015.9
- Mueller, J. E. (1970). Presidential popularity from Truman to Johnson. *American Political Science Review*, 64(1), 18–34. https://doi.org/10.2307/1955610
- Peterson, A., & Spirling, A. (2018). Classification accuracy as a substantive quantity of interest: Measuring polarization in Westminster systems. *Political Analysis*, 26(1), 120–128. https://doi.org/10.1017/pan.2017.39
- Proksch, S.-O., & Slapin, J. B. (2015). *The politics of parliamentary debate: Parties, rebels and representation*. Cambridge University Press. https://doi.org/10.1017/CBO9781139680752
- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 1135–1144. https://doi.org/10.1145/2939672.2939778
- Zeileis, A., Hothorn, T., & Hornik, K. (2008). Model-based recursive partitioning. *Journal of Computational and Graphical Statistics*, 17(2), 492–514. https://doi.org/10.1198/106186008X319331
