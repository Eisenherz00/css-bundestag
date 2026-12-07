# Model-based recursive partitioning (MOB) for RQ2, supplementary and exploratory (DESIGN.md §5).
#
# Input:  results/mob_input.csv (scripts/04_evaluate.py): held-out score per speech, centred within debate
# Output: results/mob_tree.txt, results/mob_tree.pdf
#
# Model in each node: logistic regression gov ~ score_c. Its slope is the separability.
# MOB splits where the slope changes, over topic labels, period, procedure type and initiator.
# Speeches in one debate are not independent, so split tests are too liberal: a strict alpha,
# a large minimum node size and a depth limit are used, and the tree is read as exploration only.
#
# Usage: Rscript scripts/06_mob.R

library(partykit, lib.loc = Sys.getenv("R_LIBS_USER"))

d <- read.csv("results/mob_input.csv", stringsAsFactors = FALSE)
topics <- c("Öffentliche Finanzen, Steuern und Abgaben", "Wirtschaft",
            "Außenpolitik und internationale Beziehungen", "Recht", "Gesellschaftspolitik, soziale Gruppen",
            "Gesundheit", "Verteidigung", "Umwelt", "Arbeit und Beschäftigung", "Staat und Verwaltung",
            "Energie", "Europapolitik und Europäische Union", "Innere Sicherheit", "Soziale Sicherung",
            "Migration und Aufenthaltsrecht", "Bundestag", "Politisches Leben, Parteien")
short <- c("finance", "economy", "foreign", "law", "society", "health", "defence", "environment", "labour",
           "state", "energy", "europe", "security", "welfare", "migration", "bundestag", "parties")
sg <- ifelse(is.na(d$sachgebiet), "", d$sachgebiet)
for (i in seq_along(topics)) {
  d[[short[i]]] <- factor(ifelse(grepl(topics[i], sg, fixed = TRUE), "yes", "no"))
}
vt <- ifelse(is.na(d$vorgangstyp), "", d$vorgangstyp)
d$type <- factor(ifelse(grepl("Gesetzgebung", vt), "bill",
                 ifelse(grepl("Aktuelle Stunde", vt), "topical hour",
                 ifelse(grepl("Antrag", vt), "motion", "other"))))
ini <- ifelse(is.na(d$initiative), "", d$initiative)
d$initiator <- factor(ifelse(grepl("Bundesregierung", ini), "federal government",
                      ifelse(ini == "", "none", "parliament or Bundesrat")))
d$period <- factor(d$period)

f <- as.formula(paste("gov ~ score_c |", paste(c(short, "type", "initiator", "period"), collapse = " + ")))
tr <- glmtree(f, data = d, family = binomial, alpha = 0.001, minsize = 2000, maxdepth = 4)

sink("results/mob_tree.txt")
print(tr)
cat("\nSlope of score_c per terminal node (higher = sides easier to separate):\n")
print(round(coef(tr), 3))
sink()
pdf("results/mob_tree.pdf", width = 16, height = 9)
plot(tr, terminal_panel = NULL)
dev.off()
cat("done\n")
