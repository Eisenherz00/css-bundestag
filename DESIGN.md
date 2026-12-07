# Study design

**Working title:** Telling government from opposition: how topic and external events shape the language gap in the Bundestag

## Abstract (draft, no results)

In parliamentary systems, votes split mainly along the line between government and opposition. Do speeches split the same way? This paper uses Bundestag plenary transcripts from October 2017 to November 2026. The language gap between government and opposition is measured by how well a classifier can tell their speeches apart from word use alone. Speeches are compared only within the same debate, so both sides talk about the same bill on the same day. The paper asks whether such a gap exists, how large it is on different policy topics, and how it changes after major external events.

## 1. Research questions

**Background.** Roll-call votes in most legislatures split mainly between government and opposition, not along left and right (Hix & Noury 2016). Votes, however, are tightly controlled by the party groups, while access to the floor and the content of speeches leave more room (Proksch & Slapin 2015). It is therefore open how strongly the same division shows in the words used. Peterson & Spirling (2018) treat classification accuracy as a measure of polarisation, predicting MPs' party from their speeches in the UK House of Commons. For the Bundestag, Biessmann (2016, preprint) separated government from opposition speeches of the 17th and 18th terms with an F1 of about 0.85 to 0.87, but on a random split of speeches, without holding debate or topic fixed. A high value may then partly reflect which topics each side talks about. This study compares the two sides within the same debate, and asks how the gap varies across topics and after events.

**Setting for all three questions:** ordinary members of the Bundestag, plenary speeches, 24.10.2017 to 30.11.2026, compared within the same debate (same agenda item, same day).

- **RQ1 (comparative):** Within the same debate, can speeches by government members be told apart from speeches by opposition members from their words alone, and how well?
- **RQ2 (comparative):** How does this separability differ between official policy topics (Sachgebiete)?
- **RQ3 (relationship):** How does separability on a topic change in the weeks after a major external event affecting that topic, compared with topics the event does not affect?

All three are descriptive or comparative. RQ3 compares before and after with a control group, but its result is an association in time, not a proven causal effect.

## 2. Hypotheses

- **H1.** Within the same debate, separability is clearly above chance (within-debate AUC above 0.5, see §4).
- **H2.** Separability differs between topics. Directional expectation: it is higher on topics where the camps disagree on basic goals (e.g. migration, energy, public finance) than on topics where the parliament often acts together (e.g. foreign policy, defence). The groups were fixed on 07.12.2026, before any classifier result was computed, from the examples above: *contested* = Migration und Aufenthaltsrecht; Energie; Öffentliche Finanzen, Steuern und Abgaben. *Cooperative* = Außenpolitik und internationale Beziehungen; Verteidigung.
- **RQ3, competing hypotheses** (they predict opposite directions, which makes the data informative):
  - **H3a, rally effect:** after an event that threatens the country, the camps move closer together, so separability falls on the affected topic (Mueller 1970).
  - **H3b, conflict effect:** the event raises the stakes of the topic, the opposition uses it to attack the government, so separability rises on the affected topic.

## 3. Data

- Official plenary protocols (DIP), 24.10.2017 to 30.11.2026 (first sitting of the 19th term to the last sitting before 30.11.2026, on 27.11.2026). Built by `scripts/01_fetch_dip.py` (download into dated snapshots under `data/raw/`) and `scripts/02_build_speeches.py` (tables in `data/processed/`). Earlier data from the 18th term is left out: its protocols are not split into speeches and agenda items.
- `speeches.csv`: 64,372 spoken speeches; `text` holds only the speaker's own words (chair, interposed questions by others and comments removed). Speeches only handed in for the record (Anlagen) are left out. `debates.csv`: 4,878 debates.
- **Unit:** one speech. **Debate:** one agenda item of one sitting. It is linked to every procedure whose listed speeches it contains (same page and speaker).
- **Included (main analysis):** ordinary members (`speaker_type == member`) with a government/opposition position and at least 100 own words.
- **Excluded from the main analysis:** ministers, state secretaries and the chancellor (no position in the data; they speak in an executive role); chairs; representatives of the federal states; the parliamentary commissioner for the armed forces.
- **Robustness:** ministers and the chancellor added to the government side (see §6).
- **Main sample (`in_sample`):** 50,203 speeches in 4,712 debates that have at least one included speech from each side.
- **Government** (by sitting date): CDU/CSU and SPD until 07.12.2021, including the caretaker weeks after the 2021 election; SPD, Greens and FDP from 08.12.2021 (Scholz elected); SPD and Greens from 07.11.2024 (Lindner dismissed 06.11.2024, FDP ministers out 07.11.2024); CDU/CSU and SPD from 06.05.2025 (Merz elected). All other groups (incl. BSW and Die Linke as groups) are opposition; members without a group have no position.
- **Topic:** the 28 official Sachgebiet labels, unchanged, taken from all procedures of the debate. A debate can have several (66% of sample debates do); 200 sample debates have no linked procedure and no topic.

## 4. Measurement

Following the four levels of Adcock & Collier (2001):

| Level | In this study |
|---|---|
| Background concept | Language difference between government and opposition |
| Systematised concept | How well speeches by the two camps in the same debate can be told apart from their words |
| Indicator | Within-debate AUC of a text classifier, on speeches it has not seen in training |
| Score | One value per topic (RQ2) and per topic and time window (RQ3) |

- **Classifier:** logistic regression on word counts (simple and interpretable); Naive Bayes as a second model.
- **Within-debate AUC:** for each test debate, take every pair of one government and one opposition speech, and count how often the classifier rates the government speech as more "government-like". 0.5 = chance, 1 = perfect. Averaged over the debates of a group. This keeps topic, bill and day fixed by design.
- **No leakage:** test debates are held out completely (cross-validation by debate). Grouped by speaker as a check, so the model cannot just recognise a person.
- **Uncertainty:** bootstrap over debates.

## 5. Analysis

- **RQ1:** within-debate AUC over all debates, and per term (the government changes between terms).
- **RQ2:** within-debate AUC per Sachgebiet. Only topics with at least 100 sample debates (26 of 28; Sport and Deutsche Einheit drop out; set after counting, before results). A debate counts for each of its labels; check with single-label debates only. Is the spread between topics larger than when topic labels are shuffled across debates?
  - **Supplementary, data-driven (MOB, Zeileis et al. 2008; course lecture 5):** instead of only comparing topics fixed in advance, let a model-based tree find the debate features under which separability differs. On held-out speeches, fit a logistic regression of the true side (government = 1) on the classifier score, centred within each debate so the comparison stays within-debate. The slope is the separability. MOB splits the speeches where this slope changes, using topic labels, term, procedure type and initiator as candidate split variables. The tree is read as exploration, not as a test of H2.
- **RQ3:** compare the change in separability (after minus before) on affected topics with the change on all other topics.
  - **Events:** Chemnitz (26.08.2018), Halle (09.10.2019), Hanau (19.02.2020), Hamas attack (07.10.2023), budget ruling (15.11.2023) (dates checked against external sources, 07.12.2026). Chosen from external sources only; confirmation by Wikipedia page views is still to be done.
  - **Affected topics:** Chemnitz: migration, domestic security. Halle, Hanau: domestic security. Hamas: foreign policy, defence, Europe. Budget ruling: public finance.
  - **Window:** eight sitting weeks before and after, with no change of government, election or dissolution inside.
  - **Judging the size:** against ordinary dates without an event.
  - The invasion of Ukraine (24.02.2022) does not fit the window (change of government eleven weeks before); possible separate case study. Kabul and Solingen do not fit either and are left out.

## 6. Validity checks

- **Shuffled labels:** with government/opposition labels shuffled inside each debate, AUC must be close to 0.5.
- **What the model uses** (interpretable machine learning, course lecture 6):
  - **Global:** permutation importance (Fisher et al. 2018) on held-out debates: shuffle one word (or a group of related words) across speeches and measure how much the within-debate AUC drops. Model-agnostic, so it works for both classifiers; compared with the largest logistic-regression weights.
  - **Local:** LIME (Ribeiro et al. 2016) for a sample of single speeches: which words pushed this speech towards government or opposition.
  - The author reads the top words, and a sample of correctly and wrongly classified speeches with their LIME explanations, to judge whether the model picks up policy content, the defend/attack role, or noise (names, procedural phrases).
- **Role, not camp:** the government side defends, the opposition attacks. Part of the gap may be this role, not a difference in policy views. Reported as part of the concept, and discussed.
- **Party, not camp:** one party (e.g. AfD) may drive the result. Check: leave one party out of training and test on it; report results per pair of parties.
- **Names and camp words:** rerun with all speaker surnames, party names and words such as Regierung, Koalition, Ampel, Minister, Kanzler, Opposition removed from the text; the gap should not depend on them.
- **Ministers:** rerun with ministers and the chancellor included; the conclusions should not change.

## 7. Limits

- Separability depends on the classifier, its settings and the amount of data, not only on real language differences (as noted by Ball 2022).
- Word counts ignore negation, quotation and irony.
- Topics overlap (several labels per debate) and differ in who speaks and what is tabled.
- Few debates per event and topic, so RQ3 estimates are uncertain; the Halle, Hanau and early COVID-19 windows overlap in time.
- Parties change sides between terms, so "government" is not the same set of parties over time.
- An exploratory pilot on the same data preceded this design, so the hypotheses are not blind predictions.

## 8. Open questions

- Exact cross-validation scheme (by debate, by speaker, or both) and the minimum number of debates per topic.
- MOB has no mature Python version; it would run in R (`partykit::glmtree`, as in the course) on the held-out scores exported from Python.
- Whether to use the change of government (2021, 2025) as an extra analysis: does a party's language move when it changes sides?

## 9. Paper structure

1. Introduction: government vs opposition in votes and in words
2. Data: protocols, debates, topics
3. Measuring the gap: within-debate classification
4. RQ1: is there a gap?
5. RQ2: the gap across topics
6. RQ3: the gap after events
7. Discussion and limits
8. Conclusion

## References

- Adcock, R., & Collier, D. (2001). Measurement validity: A shared standard for qualitative and quantitative research. *American Political Science Review*, 95(3), 529–546. https://doi.org/10.1017/S0003055401003100
- Ball, S. (2022). *Language differences and accommodation in Amazon book reviews* (course paper, University of Oxford, 22 April 2022). https://github.com/s-ball-10/nlp-gender-project
- Biessmann, F. (2016). Automating political bias prediction. arXiv:1608.02195 (preprint, not peer-reviewed).
- Fisher, A., Rudin, C., & Dominici, F. (2018). Model class reliance: Variable importance measures for any machine learning model class, from the "Rashomon" perspective. arXiv:1801.01489 (preprint).
- Hix, S., & Noury, A. (2016). Government-opposition or left-right? The institutional determinants of voting in legislatures. *Political Science Research and Methods*, 4(2), 249–273. https://doi.org/10.1017/psrm.2015.9
- Mueller, J. E. (1970). Presidential popularity from Truman to Johnson. *American Political Science Review*, 64(1), 18–34. https://doi.org/10.2307/1955610
- Peterson, A., & Spirling, A. (2018). Classification accuracy as a substantive quantity of interest: Measuring polarization in Westminster systems. *Political Analysis*, 26(1), 120–128. https://doi.org/10.1017/pan.2017.39
- Proksch, S.-O., & Slapin, J. B. (2015). *The politics of parliamentary debate: Parties, rebels and representation*. Cambridge University Press. https://doi.org/10.1017/CBO9781139680752
- Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 1135–1144. https://doi.org/10.1145/2939672.2939778
- Zeileis, A., Hothorn, T., & Hornik, K. (2008). Model-based recursive partitioning. *Journal of Computational and Graphical Statistics*, 17(2), 492–514. https://doi.org/10.1198/106186008X319331
