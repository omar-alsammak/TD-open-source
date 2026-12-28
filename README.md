# Technical Debt and Open-Source Project Success: Triangulated Causal Inference on Cross-Sectional Data

Replication package for the paper *"Technical Debt and Open-Source Project Success: Triangulated Causal Inference on Cross-Sectional Data"*
(author: Omar Raad alsammak; paper link/DOI: to be added after publication).

The study asks whether higher technical-debt density is associated with lower odds of project success in
**266 mature GitHub repositories (132 Java, 134 Python; 229 successful, 37 failed)**, after adjusting for observed
confounders, using three estimators that rely on the same assumption of no unobserved confounding:

1. **Propensity-score matching (PSM)**: ATT on the matched high-debt repositories.
2. **Double machine learning (DoubleML)**: partially linear model with cross-fitting.
3. **Doubly robust forest learner**: cross-fitted AIPW scores with a random-forest second stage (a DR-learner; *not* a Wager-Athey causal forest). An honest causal forest (EconML) is reported as a robustness check.

> **Read this before interpreting anything.** The data are observational and the sample is selected on popularity (>= 9,000 stars),
> so the results are *associations conditional on three observed covariates*, not established causal effects. The design is also **cross-sectional**: debt was measured on the latest commit of each repository and the outcome from recent activity, so temporal order is not established and reverse causation cannot be excluded (see `tools/snapshot_check/` and `docs/DATA.md`).
> The adjustment set was **revised after seeing the first results** (post hoc, disclosed in the paper); see "Specification history" below.

## Headline results (reproduced by this repository)

| Estimator | Result |
|---|---|
| Raw within-language gap in success rate | 13.0 pp, bootstrap 95% CI [4.9, 21.3] |
| PSM (112 of 132 high-debt repositories matched) | ATT = -0.125, 95% CI [-0.233, -0.049]; max post-match SMD 0.032; E-value 4.94 (2.24 for the CI bound) |
| DoubleML, debt ratio (per within-language SD) | theta = -0.056, p = 0.017, 95% CI [-0.101, -0.010] |
| DoubleML, absolute debt minutes | theta = -0.011, p = 0.51 |
| Doubly robust forest learner (full sample) | ATE = -0.093, 95% CI [-0.175, -0.011], p = 0.027 |
| Same, across 6 outcome x propensity learner combinations | -0.044 to -0.162, all negative, 4 of 6 intervals exclude zero |
| Honest causal forest (EconML) | ATE = -0.119, 95% CI [-0.273, 0.034] |
| Within-language permutation placebo | p = 0.0025 (10,000 permutations) |
| Subgroup differences (small vs large projects) | not statistically established (p = 0.56) |
| Cap indicator added (161 of 266 repositories hit the 300-file cap) | PSM -0.088; DoubleML -0.056 (p = 0.005); AIPW -0.088, 95% CI [-0.169, -0.007] |
| Eight alternative adjustment sets | AIPW -0.088 to -0.137 and logistic AME -0.131 to -0.166, all intervals exclude 0; DoubleML -0.037 to -0.056 (2 of 8 intervals include 0) |
| PSM paired inference (112 pairs) | paired 95% CI [-0.215, -0.035]; exact McNemar p = 0.013; sign-flip randomization p = 0.012 |

The sign is stable across estimators, learners and capping choices; the magnitude (about 4-16 percentage points for the binary contrast) and the
statistical significance of the forest estimate depend on the nuisance models.

## Repository layout

```
data/final_dataset_clean.csv        the analysed dataset (266 x 16); see docs/DATA.md
src/td_common.py                    paths, treatment definition, derived covariates
src/01_primary_analysis.py          PSM, DoubleML, forest learner, placebo, cutoff sweep, AUC; saves results/figure_data.npz
src/02_adjustment_set_diagnostics.py  PSM/DoubleML/forest under alternative adjustment sets (incl. the over-adjusted one)
src/03_capping_sensitivity.py       re-runs 01 after 3xIQR capping (pooled and within language)
src/04_learner_sensitivity.py       honest causal forest, AIPW learner grid, DoubleML nuisance learners
src/05_make_fig1_pipeline.py        study-pipeline schematic (Figure 1)
src/07_additional_robustness.py     censored-LOC checks (cap indicator, uncapped subsample), alternative adjustment sets (Table 4), PSM paired/randomization inference, caliper sensitivity
src/06_make_figures.py              Figures 2-7 at their printed size (needs 01 and 04 to have run first)
src/08_make_dag.py                  Figure 8, assumed causal structure (DAG; drawn after the analysis)
results/                            JSON outputs of every script
figures/                            Figures 1-8 as 600-dpi PNG and vector PDF
tools/snapshot_check/               check showing which commit was analysed (latest default-branch commit, not the first release)
legacy/                             original, unmodified scripts (see below)
docs/DATA.md                        data dictionary, labeling rule, sample construction, known limitations
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/01_primary_analysis.py             # ~5-10 min (5,000 PSM bootstraps); writes results/
python src/02_adjustment_set_diagnostics.py
python src/03_capping_sensitivity.py
python src/04_learner_sensitivity.py
python src/05_make_fig1_pipeline.py            # Figure 1
python src/06_make_figures.py                  # Figures 2-7 (reads results/ written by 01 and 04)
python src/07_additional_robustness.py         # Table 4 and Section 7.1 additional checks (a few minutes)
python src/08_make_dag.py                      # Figure 8
```

All scripts are run from anywhere (paths are relative to the repository root), use fixed seeds (`42`), and write only to `results/`, `figures/` and `data/derived/`.
**Use the pinned versions in `requirements.txt`.** The numbers in the paper were produced with scikit-learn 1.6.1 (identical results with 1.5.2); newer scikit-learn releases (e.g. 1.9) change the gradient-boosting / random-forest internals slightly and move the forest estimates in the third decimal (for example ATE -0.0917 instead of -0.0927), without changing any conclusion. PSM and DoubleML are unaffected.
Tested with Python 3.13, NumPy 2.5.3, pandas 3.0.6, SciPy 1.18, scikit-learn 1.6.1, matplotlib 3.11, EconML 0.17.0.

## Methods in brief

* **Treatment**: `debt_ratio` above the *within-language* median (66 + 66 = 132 treated). A pooled median would put 119/132 Java and only 14/134 Python repositories in the high-debt group, because PMD (Java) and Pylint/Radon (Python) report very different violation densities.
* **Outcome**: success vs failure (activity-based labels; see `docs/DATA.md`).
* **Primary adjustment set**: lines of code, average cyclomatic complexity, project age (PSM); the same plus a Java indicator (DoubleML, forest).
* **Why bugs/smells per KLOC are *not* adjusted for**: `debt_ratio` is a fixed multiple (1/3,000) of total violations per KLOC (correlation 1.000), so they are components of the treatment, not confounders. Adjusting for them leaves 0.6% of the treatment variance, the propensity model separates the groups almost perfectly (AUC 0.87), and only 63 of 132 treated repositories find a match.
* **PSM**: logistic propensity, greedy 1:1 matching without replacement, caliper 0.2 SD of the logit, 5,000 bootstrap resamples; failure risk ratio and E-value.
* **DoubleML**: partially linear model, Ridge (alpha = 1) nuisance models, 5-fold shuffled cross-fitting, heteroskedasticity-robust inference.
* **Forest learner**: cross-fitted gradient-boosting outcome models, logistic propensity clipped to [0.05, 0.95], random-forest second stage; AIPW inference; subgroup ATEs by LOC terciles and language.
* **Robustness**: within-language permutation placebo, cutoff sweep, cross-validated AUC with bootstrap CIs, leave-one-out on the most influential observation, 3xIQR capping (two variants), alternative learners, alternative adjustment sets.

## Specification history (please read)

* The study was first planned as a difference-in-differences design; the available data are cross-sectional, so the first layer became PSM. The original script is kept in `legacy/causal_analysis_did_original.py`.
* The first analysis adjusted for bugs/smells per KLOC as well. After seeing that this over-adjusts (see above), the adjustment set was changed. **This change is post hoc.** The original specification is reported as a diagnostic (`src/01_primary_analysis.py` -> `overadjusted` entries; `src/02_adjustment_set_diagnostics.py`): PSM ATT = -0.032 (63/132 matched), DoubleML debt-ratio theta = -0.376 (p = 0.24), debt-minutes theta = +0.107 (p = 0.045), forest ATE = -0.066.
* Extreme values were **not** capped in the analysed data. A 3xIQR capping step exists only in the separate predictive pipelines in `legacy/`; `src/03_capping_sensitivity.py` shows the conclusions do not change when it is applied (PSM ATT -0.134 / -0.126; DoubleML theta -0.057 / -0.082; forest ATE -0.092 / -0.092 for pooled / within-language capping).

## What is *not* in this repository

* **The data-collection and labeling scripts** (GitHub API sampling, the four-indicator labeling, PMD/Pylint/Radon extraction). They were not preserved with the project; `docs/DATA.md` describes what they did as reported by the pipeline documentation. Consequently the issue-close-rate window, the manual-review count, and the sampling seed for the 300-file cap cannot be reproduced.
* Per-repository star counts and the raw activity indicators behind the labels.
* The manuscript.

## `legacy/`

| File | What it is |
|---|---|
| `causal_analysis_did_original.py` | First version of the causal pipeline (DiD + DoubleML + causal forest, with the over-adjusted set). Superseded. |
| `causal_analysis_full_reconstructed.py` | Reconstruction of the intermediate PSM version that produced the over-adjusted diagnostics (run with `--data data/final_dataset_clean.csv`). Superseded by `src/`; written against scikit-learn 1.5/1.6 and matplotlib 3.9, so it may need those versions. |
| `ml_pipeline.py`, `ml_complete_pipeline.py` | Predictive (non-causal) pipelines; they contain the 3xIQR capping step. Written for Google Colab (`/content/...` paths), kept unmodified. |

## Citation

```
[Authors]. Technical Debt and Open-Source Project Success: A Triangulated Causal Analysis. [Venue], [Year]. [DOI]
```

## License

Code: MIT (see `LICENSE`; fill in the copyright holder). The dataset consists of public repository metadata and static-analysis measurements; choose a data license (for example CC BY 4.0) before publishing.
