# Study design

**Working title:** Seat or party? How the government–opposition divide shapes speech in the Bundestag

## Abstract (draft)

In parliamentary systems, votes split mainly along the line between government and opposition. Do speeches split the same way, and if so, is that because of who the speakers are or because of where they sit? This paper uses Bundestag plenary transcripts from October 2017 to November 2026. The language gap between government and opposition is measured by how well a classifier can tell their speeches apart from word use alone, comparing speeches only within the same debate. The period contains three changes of side: in December 2021 the Greens and the FDP entered government and the CDU/CSU left it; in November 2024 the FDP left; in May 2025 the CDU/CSU returned and the Greens left. The same members of parliament can therefore be observed on both sides. The paper asks how large the gap is, how much of it follows the side rather than the party, how fast a party's language changes after it switches, and whether external events move the gap.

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

## 3. Data

- Official plenary protocols (DIP), 24.10.2017 to 30.11.2026 (first sitting of the 19th term to the last sitting before 30.11.2026, on 27.11.2026). Built by `scripts/01_fetch_dip.py` (download into dated snapshots under `data/raw/`) and `scripts/02_build_speeches.py` (tables in `data/processed/`). API requests, JSON and XML handling and pauses between requests follow the course API lab and web scraping exercise. Earlier data from the 18th term is left out: its protocols are not split into speeches and agenda items.
- `speeches.csv`: 64,371 spoken speeches; `text` holds only the speaker's own words (chair, interposed questions by others and comments removed). Speeches only handed in for the record (Anlagen) are left out. `debates.csv`: 4,878 debates.
- **Unit:** one speech. **Debate:** one agenda item of one sitting. It is linked to every procedure whose listed speeches it contains (same page and speaker).
- **Included (main analysis):** ordinary members (`speaker_type == member`) with a government/opposition position and at least 100 own words.
- **Excluded from the main analysis:** ministers, state secretaries and the chancellor (no position in the data; they speak in an executive role); chairs; representatives of the federal states; the parliamentary commissioner for the armed forces.
- **Robustness:** ministers and the chancellor added to the government side, as a check.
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
- **Text the classifier sees:** pronouns and names are removed before counting words, in every indicator below.
  - *Pronouns:* all personal and possessive pronouns of every person (e.g. *ich, wir, uns, unser, Sie, Ihnen, Ihre, er, es*). They mark the side almost by definition: the government says "we decided", the opposition addresses "you".
  - *Names:* surnames of every speaker in the data (members, ministers, the chancellor), and party and group names with their word forms (*CDU, CSU, Union* except in *Europäische Union*, *SPD, Grüne, FDP, AfD, Linke, BSW*). Names identify people and parties, not the way they speak. Surnames that are also ordinary German words (e.g. *Klein, Lange*) are kept.
  - The unmasked text is run as a check, to show how much of the separability the removed words carry.
- **(a) Within-debate AUC:** for each test debate, take every pair of one government and one opposition speech, and count how often the classifier rates the government speech as more "government-like" (ties ½). 0.5 = chance, 1 = perfect. Averaged over the debates of a group. Test debates are held out completely (5-fold cross-validation grouped by debate); grouped by speaker as a check.
- **(b) Transfer AUC (side or party):** the model of period A scores the debates of period B, with the sides of period B. Pairs are split by whether each party kept or changed its side. On pairs where *both* parties changed sides (e.g. Greens/FDP in government against CDU/CSU in opposition, scored by the P1 model), party habit and side point in opposite directions: H2 predicts an AUC above 0.5; if the language belongs to the party, the AUC is well below 0.5 (close to 1 − the usual AUC). Pairs where both parties kept their side serve as the reference.
- **(c) Same MPs before and after:** for a change of side from period A to B, a model of a third period (neither A nor B, so both sides are held out) scores all speeches; each score is centred on its debate mean, so the comparison stays within debates. For each MP with at least three speeches on each side, the change of their mean score from A to B. The change of switchers minus the change of MPs whose party kept the side (difference in differences, as in the course lecture 1 example, Brodeur et al. 2021), divided by the government–opposition gap of the parties that kept their side in period A. 0 = no move, 1 = moved the whole gap.
- **Uncertainty:** bootstrap over debates (a, b) or MPs (c).

## References

- Adcock, R., & Collier, D. (2001). Measurement validity: A shared standard for qualitative and quantitative research. *American Political Science Review*, 95(3), 529–546. https://doi.org/10.1017/S0003055401003100
- Ball, S. (2022). *Language differences and accommodation in Amazon book reviews* (course paper, University of Oxford, 22 April 2022). https://github.com/s-ball-10/nlp-gender-project
- Biessmann, F. (2016). Automating political bias prediction. arXiv:1608.02195 (preprint, not peer-reviewed).
- Brodeur, A., Clark, A. E., Fleche, S., & Powdthavee, N. (2021). COVID-19, lockdowns and well-being: Evidence from Google Trends. *Journal of Public Economics*, 193.
- Hix, S., & Noury, A. (2016). Government-opposition or left-right? The institutional determinants of voting in legislatures. *Political Science Research and Methods*, 4(2), 249–273. https://doi.org/10.1017/psrm.2015.9
- Mueller, J. E. (1970). Presidential popularity from Truman to Johnson. *American Political Science Review*, 64(1), 18–34. https://doi.org/10.2307/1955610
- Peterson, A., & Spirling, A. (2018). Classification accuracy as a substantive quantity of interest: Measuring polarization in Westminster systems. *Political Analysis*, 26(1), 120–128. https://doi.org/10.1017/pan.2017.39
- Proksch, S.-O., & Slapin, J. B. (2015). *The politics of parliamentary debate: Parties, rebels and representation*. Cambridge University Press. https://doi.org/10.1017/CBO9781139680752
