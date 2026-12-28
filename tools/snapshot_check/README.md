# Which commit was analysed? A snapshot check

The paper's static-analysis metrics come from a `git clone --depth=1 --single-branch` of each repository (seen in the original
Colab log, `final_dataset_v7`), i.e. from the **latest commit of the default branch at analysis time**, not from the first release.
This folder reproduces the check that confirms it, on 45 small repositories (`files_analyzed < 150`, `loc < 30,000`).

1. `pick.py` selects the 45 repositories (`results/sample_45.csv`); clone them into `clones/` (`git clone --depth=1`).
2. `count.py` counts non-test `.java`/`.py` files and lines at today's HEAD (`results/head_counts.csv`).
3. `tagtest2.py` fetches every tag, checks out the earliest one and counts again (`results/first_tag_vs_head.csv`).

Result: at HEAD the file counts match the dataset exactly for 12 of 45 repositories and within a few files for most others
(median ratio 1.0); at the first-release tag none match (e.g. HikariCP: dataset 49 files / 9,677 lines; first tag 21 / 3,310; HEAD 49 / 9,709).
The test-file rule here is an approximation of the original path-based rule, so exact equality is not expected everywhere.
Repositories change after the analysis date, so small drifts are expected.
