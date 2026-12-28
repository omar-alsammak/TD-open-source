# Data dictionary: `data/final_dataset_clean.csv`

266 repositories (132 Java, 134 Python; 229 `success`, 37 `failure`), one row per repository, 16 columns.
Public-repository metadata and static-analysis measurements; no personal data beyond public repository names.

| Column | Meaning |
|---|---|
| `repo_id` | GitHub repository id |
| `full_name` | `owner/name` |
| `language` | `Java` or `Python` |
| `label` | Outcome: `success` / `failure` (activity-based, see "Labeling" below) |
| `first_release_date` | Date of the first official release (`m/d/yyyy`), metadata only. **The static analysis was NOT run at this release**: each repository was cloned at depth 1 from its default branch, so the metrics describe the latest commit at analysis time (after October 2025, before March 2026); see `tools/snapshot_check/` |
| `bugs_count`, `code_smells_count` | Violations classified as bugs / code smells (PMD for Java; Pylint E vs W/C/R for Python) |
| `loc` | Lines of code **over the analyzed files only** (at most 300 source files per repository; 161 of 266 reached the cap), so it is a censored proxy of project size |
| `files_analyzed` | Number of files analyzed (max 300) |
| `complexity_avg` | Average cyclomatic complexity (Radon for Python; the Java tool is not documented in the paper) |
| `bugs_per_kloc`, `smells_per_kloc`, `total_issues_per_kloc` | Violation densities per 1,000 LOC |
| `technical_debt_minutes` | Estimated remediation time: 10 minutes per violation (a heuristic constant, so this is just a rescaling of the violation count) |
| `debt_ratio` | `technical_debt_minutes / (loc * 30)`; numerically about `total_issues_per_kloc / 3000` (correlation 1.000, ratio 1.000 +/- 0.002; the residual is rounding of the stored values) |
| `maintainability_rating` | A-E rating assigned from `total_issues_per_kloc` (A < 50; B 50-99; C 100-199; D 200-399; E >= 400), modeled on SQALE; a deterministic function of violation density |

## Variables derived in `src/td_common.py`

| Variable | Definition |
|---|---|
| `outcome` | 1 if `label == success` |
| `lang_java` | 1 if Java |
| `project_age` | `2024 - year(first_release_date)` (negative for the 6 repositories first released in 2025; a reference-year artifact that shifts the variable without affecting adjustment) |
| `treated` | 1 if `debt_ratio` is above the **within-language** median (a pooled split would put 119/132 Java and 14/134 Python repositories in the high-debt group, i.e. confound language with treatment) |
| `debt_ratio_z`, `td_minutes_z` | within-language z-scores used as continuous treatments in DoubleML |

## Labeling (as reported by the data pipeline)

Four activity indicators per repository: months since last commit; distinct contributors active in the preceding 6 months;
releases in the preceding 2 years; proportion of issues closed among issues opened.

* **success**: at least 3 of 4 - commit within 6 months, more than 5 active contributors, at least 2 releases in 2 years, issue-close rate >= 40%.
* **failure**: at least 3 of 4 - no commit for >= 24 months, zero active contributors (6 months), zero releases (2 years), issue-close rate < 10%.
* Other repositories were reviewed manually on the four indicators only (technical-debt metrics were computed later, so the review could not depend on them) or excluded as ambiguous (28 excluded; the number reclassified is not recorded).
* The observation window of the issue-close rate and the handling of repositories without issues are not documented.
* "Success"/"failure" therefore mean *ongoing activity vs. prolonged inactivity*, not commercial success or adoption.

## Sample

Repositories were collected through the GitHub REST API (Java and Python, descending star count) with: at least 9,000 stars (observed range 9,780-157,042),
age of at least three years, at least one official release, presence of tests, not a fork, not archived. 300 candidates (150 per language) -> 272 labeled
(234 success, 38 failure; 28 ambiguous excluded) -> 266 analyzed (6 removed at the final data-quality screen: 5 with zero extracted LOC, 1 other).
The star count of each repository is **not** included in this file.

## Known limitations of the data

* Selection on popularity: the star-ranked frame under-represents failure (37 failure cases).
* **Cross-sectional measurement:** technical-debt metrics and the activity-based outcome are measured in the same period (latest commit at analysis time vs. recent activity), so temporal precedence is not established.
* `loc` is censored at 300 analyzed files; a full-repository `cloc` count is not available.
* PMD and Pylint/Radon are different tools and disagree systematically on violation density; this is why the treatment is defined within language.
* The analyzed data are **not** capped or winsorized; six repositories exceed 3 IQR on bugs/KLOC, LOC and debt minutes (see `src/03_capping_sensitivity.py`).
* The stratification variable and random seed of the 300-file sampling, and the exact data-collection date (before March 2026), were not recorded.
