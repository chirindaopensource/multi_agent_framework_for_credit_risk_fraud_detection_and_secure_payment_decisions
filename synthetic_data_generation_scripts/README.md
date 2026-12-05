# **`README.md`**

# Synthetic Input Generators for the Trusted Financial Data (TFD) Multi-Agent Framework Study

<!-- PROJECT SHIELDS -->
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat)](https://opensource.org/licenses/MIT)
[![Year](https://img.shields.io/badge/Year-2026-blue?style=flat)](https://github.com/chirindaopensource/multi_agent_framework_for_credit_risk_fraud_detection_and_secure_payment_decisions)
[![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Code Style](https://img.shields.io/badge/Code%20Style-PEP%208-blue?style=flat)](https://peps.python.org/pep-0008/)
[![Typing](https://img.shields.io/badge/Typing-PEP%20484%20Type%20Hints-blue?style=flat)](https://peps.python.org/pep-0484/)
[![Docstrings](https://img.shields.io/badge/Docstrings-NumPy%20Style-blue?style=flat)](https://numpydoc.readthedocs.io/en/latest/format.html)
[![arXiv](https://img.shields.io/badge/arXiv-2611.18651-B31B1B?style=flat&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.18651)
[![Journal](https://img.shields.io/badge/Journal-WJARR%2031(01)%201317--1331-B31B1B?style=flat)](https://doi.org/10.30574/wjarr.2026.31.1.1935)
[![Status](https://img.shields.io/badge/Data-SYNTHETIC%20FIXTURES-critical?style=flat)](#scope-and-status)
[![Scope](https://img.shields.io/badge/Scope-Data%20Generation%20Only-lightgrey?style=flat)](#scope-and-status)
[![Discipline](https://img.shields.io/badge/Discipline-Credit%20Risk-00529B?style=flat)](https://github.com/chirindaopensource/multi_agent_framework_for_credit_risk_fraud_detection_and_secure_payment_decisions)
[![Discipline](https://img.shields.io/badge/Discipline-Fraud%20Detection-00529B?style=flat)](https://github.com/chirindaopensource/multi_agent_framework_for_credit_risk_fraud_detection_and_secure_payment_decisions)
[![Discipline](https://img.shields.io/badge/Discipline-Reproducible%20Research-00529B?style=flat)](https://github.com/chirindaopensource/multi_agent_framework_for_credit_risk_fraud_detection_and_secure_payment_decisions)
[![Method](https://img.shields.io/badge/Method-Exact--Count%20Allocation-orange?style=flat)](#11-exact-count-allocation)
[![Method](https://img.shields.io/badge/Method-Latent%20Logistic%20Labels-orange?style=flat)](#13-the-label-model)
[![Method](https://img.shields.io/badge/Method-Gaussian%20Copula-orange?style=flat)](#28-external-bureau-scores-a-gaussian-copula)
[![Method](https://img.shields.io/badge/Method-Gumbel--Max%20Choice-orange?style=flat)](#14-tilted-categorical-choice-gumbel-max)
[![Schema](https://img.shields.io/badge/Schema-Home%20Credit%20application__train-red?style=flat)](https://www.kaggle.com/c/home-credit-default-risk)
[![Schema](https://img.shields.io/badge/Schema-IEEE--CIS%20train__transaction%20%2B%20train__identity-red?style=flat)](https://www.kaggle.com/c/ieee-fraud-detection)
[![NumPy](https://img.shields.io/badge/NumPy-%23013243.svg?style=flat&logo=numpy&logoColor=white)](https://numpy.org/)
[![pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=flat&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![SciPy](https://img.shields.io/badge/SciPy-%230C55A5.svg?style=flat&logo=scipy&logoColor=white)](https://scipy.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Calibration%20Aid-lightgrey?style=flat)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Calibration%20Aid-lightgrey?style=flat)](https://lightgbm.readthedocs.io/)

**Repository:** `https://github.com/chirindaopensource/multi_agent_framework_for_credit_risk_fraud_detection_and_secure_payment_decisions`

**Folder:** [`synthetic_data_generation_scripts/`](https://github.com/chirindaopensource/multi_agent_framework_for_credit_risk_fraud_detection_and_secure_payment_decisions/tree/main/synthetic_data_generation_scripts)

**Owner:** 2026 Craig Chirinda (Open Source Projects)

> **SYNTHETIC FIXTURES. These are not the Kaggle data.** Every value these scripts produce is generated. The tables reproduce the schema, the counts and the missingness that `study_revised_inputs_20261118_132748.md` specifies, so that the TFD reproduction pipeline can be exercised end to end before, or without, the licensed Kaggle files. Per `AGENTS.md` §1.3 they must **never** be used to validate R2 (protocol-faithful) reproduction targets. Any result obtained from them is a fixture result and must be reported as one.

This folder belongs to an **independent** implementation of the research article "*Trusted financial data for agentic commerce: A multi-agent framework for credit risk, fraud detection, and secure payment decisions*" (*World Journal of Advanced Research and Reviews*, 2026, 31(01), 1317–1331; arXiv:2611.18651 [q-fin.RM]), by:

*   **Kayode Lateef Ogunsusi** (Credit and Fraud Risk, American Express, Phoenix, Arizona, USA)
*   **Mary Nwaife Mezue** (Monetization Ads Department, Meta, Washington, USA)
*   **Kazeem Busayo Ogunsusi** (Department of Statistics, Iowa State University, Iowa, USA)
*   **Adeniyi Paul Phillips** (Computer Science, Austin Peay State University, Tennessee, USA)

The authors have no part in this repository. This README is **not** the project-level README: it documents only the data-generation scripts in this folder. The study pipeline itself is still being written.

> **What is in this folder, and what is not.**
>
> - **In the folder:** the six Python scripts that generate and validate the fixtures, `requirements.txt` with the pinned package versions, this README, and `data.txt`, a one-byte placeholder (a single newline) that was created with the folder on GitHub and plays no part in generation.
> - **Not in the folder:** the generated data. The `synthetic_csv/` sub-folder, the three CSV files, `SYNTHETIC_MANIFEST.json` and `validation_report.json` are **not** in the repository. They are too large for GitHub: a rebuild on 2026-12-05 wrote `application_train.csv` at 159,950,172 bytes (about 160 MB), `train_transaction.csv` at 690,166,626 bytes (about 690 MB) and `train_identity.csv` at 23,531,286 bytes (about 23.5 MB), about 874 MB in all. Two of the three files are far above GitHub's 25 MB browser-upload limit, and both also exceed the 100 MB limit that GitHub enforces on any single file pushed with git.
> - **Kept out of git:** the repository's root `.gitignore` ignores every `synthetic_csv/` folder (including the default output folder of the build), `__pycache__/`, the `*.tmp` files written during an atomic replace and the `.venv/` of the [Installation](#installation) steps, so a build inside the clone cannot be committed by accident. The [Usage Example](#usage-example) writes outside the clone altogether.
> - **How to get the data:** regenerate it. The build is deterministic and takes a few minutes on a desktop; see [Usage](#usage).

## Table of Contents

- [Scope and Status](#scope-and-status)
- [Introduction](#introduction)
- [Design Principles](#design-principles)
- [Mathematical Building Blocks](#mathematical-building-blocks)
- [Recipe I: Home Credit (`application_train.csv`)](#recipe-i-home-credit-application_traincsv)
- [Recipe II: IEEE-CIS (`train_transaction.csv`, `train_identity.csv`)](#recipe-ii-ieee-cis-train_transactioncsv-train_identitycsv)
- [Writing the Files and the Manifest](#writing-the-files-and-the-manifest)
- [Validation](#validation)
- [Results of the Last Recorded Build](#results-of-the-last-recorded-build)
- [Known Departures and Specification Conflicts](#known-departures-and-specification-conflicts)
- [Folder Contents and Key Callables](#folder-contents-and-key-callables)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
- [Output Structure](#output-structure)
- [Customization](#customization)
- [Reproducibility](#reproducibility)
- [Contributing](#contributing)
- [Recommended Extensions](#recommended-extensions)
- [License](#license)
- [Citation](#citation)
- [Acknowledgments](#acknowledgments)

## Scope and Status

| Item | Status |
| --- | --- |
| Generator and validator code | In this folder (six scripts, 188,393 bytes in all) |
| Code conventions | PEP 8; PEP 484 type hints on every function and method, including the nested ones; NumPy-style docstrings; a comment above every statement. Checked with `pycodestyle`, `pydocstyle --convention=numpy` and `mypy` (no issues) |
| Package versions | Pinned in this folder's [`requirements.txt`](requirements.txt) (Python 3.13.18) |
| Generated CSVs, manifest, validation report | **Not committed**; regenerate them locally (about 874 MB) |
| Last recorded build | 2026-12-04, 20:41 CAT; Python 3.14.6, NumPy 2.4.6, pandas 3.0.3 |
| Last recorded validation | `validate_synthetic_inputs.py --learnability`: **102 of 102** structural checks passed; 5 of 12 target checks missed, all explained [below](#results-of-the-last-recorded-build) |
| Independent re-run for this README | 2026-12-05, Linux, Python 3.13.18, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1: build re-run, then `validate_synthetic_inputs.py` without `--learnability`: **100 of 100** structural checks passed, with the 3 expected target misses; see [Reproducibility](#reproducibility) |
| Use for R2 reproduction targets | **Forbidden** (`AGENTS.md` §1.3) |

Two documents that this README cites, `study_revised_inputs_20261118_132748.md` (the input specification) and `reproduction_task_list_20261118_132748.md` (the task list whose Task numbers are cited below), and the project's `AGENTS.md`, are not yet in this repository.

## Introduction

The study evaluates its TFD framework on two public Kaggle datasets:

- **Home Credit Default Risk.** The application table `application_train.csv` has 307,511 loan applications, 122 columns and 24,825 defaults (8.07%).
- **IEEE-CIS Fraud Detection.** The transaction table `train_transaction.csv` has 590,540 transactions, 394 columns and 20,663 frauds (3.499%). The identity table `train_identity.csv` has 144,233 rows and 41 columns. Their left join on `TransactionID` is 590,540 × 434.

Both datasets are distributed under Kaggle competition rules and cannot be redistributed. A reproduction pipeline nonetheless needs inputs on which its ingestion gates, its cleansing rules, its feature audit, its encoders and its models can be run and tested. These scripts provide such inputs: three synthetic tables with **the same file names, column names, column order, dtypes, row counts, class counts, missing-cell counts, distinct-level counts and on-disk encodings** as the specification states, filled with values drawn from a documented generative model rather than copied from the source.

The generative model has a second purpose. A table with the right schema but no signal would let the pipeline run while saying nothing about whether its models behave sensibly. The labels are therefore drawn from a latent logistic model whose drivers resemble the study's own findings (the Home Credit drivers are taken from the paper's Figure 9 SHAP ranking). One signal-strength multiplier per dataset was calibrated so that the study's baselines score near the paper's published values. These scores show that the signal is calibrated. They are **not** reproduction results.

## Design Principles

1. **Exact, not approximate.** Every count the specification states is hard-coded as a module constant and reproduced exactly: row and column counts, class counts, the 55,374 `DAYS_EMPLOYED` sentinel rows, the 9,152,465 missing Home Credit cells, every per-column missing count, and every distinct-level count. Exactness comes from allocation by rank (`top_k`, `allocate_by_score`, `largest_remainder`), not from sampling and hoping.
2. **Structure through latent factors.** Columns that are correlated in the source are generated from shared latent variables (socio-economic status, stability, region, mobility and dwelling size in Home Credit; card-holder risk, fraud-ring membership, activity and device family in IEEE-CIS), so that the tables have plausible joint structure and not just plausible marginals.
3. **Deterministic, with separated random streams.** One master seed (42) feeds named PCG64 streams. Features and labels draw from different streams, so changing a signal scale changes the labels and nothing else.
4. **Read back exactly as the study reads.** The validator re-reads the files from disk with the study's Task 3 reader settings, so it checks the files as the pipeline will see them, not the in-memory frames.
5. **Conflicts are recorded, not hidden.** Where the specification contradicts itself, or cannot be satisfied, the chosen resolution is written into the manifest under `spec_resolutions` and listed [below](#known-departures-and-specification-conflicts).
6. **Labelled as synthetic everywhere.** The manifest carries `"SYNTHETIC": true` and the "SYNTHETIC FIXTURE" `tag` string. The module docstrings of the two generators and of the build script state that every value is synthetic, and so does this README.

The flow of one build is:

```text
tfd_synthetic_common.py  (seeded streams, exact-count helpers, label model, atomic writer)
        │
        ├── tfd_synthetic_home_credit.generate_home_credit(0.50) ──► 307,511 × 122 frame
        │
        └── tfd_synthetic_ieee.generate_ieee(1.45) ──────────────► 590,540 × 394 frame
                                                                    144,233 × 41 frame
        │
build_synthetic_inputs.py ──► write_csv_atomic ×3 ──► SHA-256 (file and frame) ──► SYNTHETIC_MANIFEST.json
        │
validate_synthetic_inputs.py ──► re-read with Task 3 settings ──► 100 hard checks
        │                       └► regenerate in memory, compare frame hashes (determinism)
        └── --learnability ──► tfd_synthetic_learnability.evaluate ──► 2 hard + 10 target checks
                               └► validation_report.json; manifest gains "validation" and "learnability"
```

## Mathematical Building Blocks

All helpers live in `tfd_synthetic_common.py`, except `_gumbel_choice`, `_zipf_weights`, `_assign_with_coverage` and `_mask_exact`, which live in `tfd_synthetic_ieee.py`.

### 1.0 Random streams

Every stream is

$$
\mathrm{rng}(s, u)=\texttt{default\_rng}\left(\texttt{SeedSequence}(42,\ \texttt{spawn\_key}=(s,u))\right),
$$

a PCG64 generator. The streams in use are:

| Stream `(s, u)` | Used for |
| --- | --- |
| `(0, 0)` | Home Credit features |
| `(0, 1)` | Home Credit labels |
| `(1, 0)` | IEEE-CIS features |
| `(1, 1)` | IEEE-CIS labels |
| `(1, 2)` | IEEE-CIS device vocabularies (`id_30`, `id_31`, `id_33`, `DeviceInfo`) |

Because no feature is drawn from a label stream, and the signal scale enters only the label draw, **changing a signal scale changes only the labels**. This was confirmed for this README: generating Home Credit at scales 0.50 and 0.25 gives identical feature columns, while 9,388 labels change and the positive count stays at 24,825.

### 1.1 Exact-count allocation

- **`largest_remainder(total, weights)`.** Splits an integer total in proportion to non-negative weights: $r_k=w_k T/\sum_j w_j$, each part is $\lfloor r_k\rfloor$, and the $T-\sum_k\lfloor r_k\rfloor$ leftover units go to the largest fractional remainders, ties broken by a stable sort. The parts always sum to $T$.
- **`top_k(score, k, eligible)`.** A Boolean mask of exactly $k$ rows: the $k$ highest scores among the eligible rows, by a stable sort. It raises `ValueError` if $k$ exceeds the eligible count.
- **`allocate_by_score(score, labels, counts, eligible, fill)`.** Ranks the eligible rows by descending score. The first `counts[0]` rows get `labels[0]`, the next `counts[1]` get `labels[1]`, and so on; non-eligible rows get `fill`. The counts must sum to the eligible count. The noise added to the score sets how closely the labels follow the latent ordering: with no noise the allocation is a deterministic function of the latent variable, and with much noise it is close to random.
- **`exact_shuffle(rng, labels, counts)`.** Repeats each label to its exact count and shuffles the result. It gives exact counts with no structure.
- **`ensure_level_coverage(values, levels, rng)`.** If a required level is absent, it overwrites a randomly chosen non-null row whose current level occurs at least twice. No null is filled and no present level is lost; the number of rewritten rows is returned. It raises `RuntimeError` if donors run out.

### 1.2 Exact missing masks

`_mask_exact(rng, n, share, score)` returns `top_k(score, round(share × n))`. With no score the mask is uniformly random. With a score, the rows with the highest score go missing first, which is how missingness is made to depend on product, identity presence or a latent variable while its count stays exact.

### 1.3 The label model

`logistic_labels(logit, n_pos, rng)` adds standard logistic noise and labels the `n_pos` largest perturbed values:

$$
y_i=\mathbf{1}\left\lbrace\eta_i+\varepsilon_i\ge t\right\rbrace,\qquad \varepsilon_i\overset{\mathrm{iid}}{\sim}\mathrm{Logistic}(0,1),
$$

where $t$ is the `n_pos`-th largest value of $\eta_i+\varepsilon_i$. Conditional on $t$,

$$
\Pr\left(y_i=1\mid\eta_i\right)=\sigma\left(\eta_i-t\right),\qquad \sigma(z)=\frac{1}{1+e^{-z}},
$$

so this is a logistic Bernoulli model whose intercept $-t$ is fixed by the exact class count (24,825 or 20,663). The latent logit $\eta$ is the dataset's logit multiplied by its signal scale ($c=0.50$ for Home Credit and $c=1.45$ for IEEE-CIS).

### 1.4 Tilted categorical choice (Gumbel-max)

`_gumbel_choice(rng, log_w, tilt, x)` draws one category per row as

$$
k_i=\arg\max_{k}\left(\ln w_k+\tau_k x_i+G_{ik}\right),\qquad G_{ik}\overset{\mathrm{iid}}{\sim}\mathrm{Gumbel}(0,1),
$$

which is a softmax choice with $\Pr(k_i=k)\propto w_k e^{\tau_k x_i}$. A positive tilt $\tau_k$ makes category $k$ more likely for rows with a high covariate $x_i$ (in IEEE-CIS, the card holder's fraud propensity). Rows are processed in blocks of 20,000.

### 1.5 Popularity weights and coverage

- `_zipf_weights(rng, k, a)` returns weights $\propto 1/r^{a}$ for ranks $r=1,\dots,k$, randomly permuted over the levels and normalised.
- `_assign_with_coverage(rng, n, levels, weights)` places every level once, fills the other $n-k$ slots from the weights, and shuffles. Every level is therefore present before any masking.

### 1.6 Other helpers

`round_half` rounds to the nearest 0.5; `standardise` z-scores a vector, ignoring NaN in the moments ($z(\cdot)$ below); `sha256_file` streams a file through SHA-256 in 8 MiB blocks; `list_levels` builds level strings (defined but not used by the current generators).

## Recipe I: Home Credit (`application_train.csv`)

Module: `tfd_synthetic_home_credit.py`. Entry point: `generate_home_credit(signal_scale=0.50)`. Output: 307,511 × 122, in the canonical column order.

### 2.1 Pre-flight assertions (`_assert_block_sums`)

- Every category-count table in `COUNTS` sums to 307,511.
- Occupation: 211,120 non-null rows plus 96,391 missing rows sum to 307,511.
- Each building categorical: its missing count plus its level counts sum to 307,511.
- There are 122 unique column names, 16 object columns, 32 binary flags and 57 employer types.

### 2.2 Latent factors

Six independent N(0, 1) factors are drawn for every row on stream `(0, 0)`:

| Factor | Meaning | Drives |
| --- | --- | --- |
| `z_soc` | Socio-economic status | Income type, education, car, income, loan rate, revolving limit, `FLAG_EMAIL`, occupation, `EXT_SOURCE_1`, `EXT_SOURCE_2` |
| `z_stab` | Stability | Family status, employment length, `EXT_SOURCE_3` |
| `z_reg` | Region | Region ratings, `REGION_POPULATION_RELATIVE`, building-data presence |
| `z_mob` | Mobility | The six address-mismatch flags |
| `z_bld` | Building data exists | Building-block missingness |
| `z_size` | Dwelling size | Building-block values |

### 2.3 Key

`SK_ID_CURR`: 307,511 distinct integers drawn without replacement from 100,002 to 456,255, then sorted. The key is unique and non-contiguous.

### 2.4 Age and the employment sentinel

- **Age in days:** $\mathrm{rint}\left(7{,}489+17{,}740\times\mathrm{Beta}(1.7,\,1.8)\right)$, which spans about 20.5 to 69.1 years.
- **The 55,374 sentinel rows** are `top_k((age_years − 58) / 2.5 + logistic noise, 55,374)`. They are mostly older applicants, as pensioners are in the real data, and they receive `DAYS_EMPLOYED = 365243` (§2.7).

### 2.5 Demographics, all with exact counts

**Gender.** Allocated on the score $0.6\cdot\mathrm{sentinel}+N(0,1)$ in the order F (202,448), M (105,059), XNA (4), so pensioners lean female.

**Income type.**

| Income type | Rows | How they are chosen |
| --- | ---: | --- |
| Unemployed | 22 | Random sentinel rows |
| Pensioner | 55,362 | The other 55,352 sentinel rows, plus the 10 oldest non-sentinel rows |
| Student | 18 | The youngest remaining rows |
| Maternity leave | 5 | Random remaining women |
| Businessman | 10 | Highest `z_soc` among the remaining rows |
| Commercial associate | 71,617 | The remaining 252,094 rows, allocated in this order by $0.5\,z_{\mathrm{soc}}+N(0,1)$ |
| State servant | 21,703 | (as above) |
| Working | 158,774 | (as above) |

**Education.** Allocated by $z_{\mathrm{soc}}+0.6\,N(0,1)$, highest scores first, in the order Academic degree (164), Higher education (74,863), Incomplete higher (10,277), Secondary / secondary special (218,391), Lower secondary (3,816).

**Family status.** Assigned in sequence from life-stage scores, each step choosing among the rows not yet assigned:

| Step | Status | Rows | Score |
| --- | --- | ---: | --- |
| 1 | Unknown | 2 | Uniform random |
| 2 | Widow | 16,088 | $1.5\,z(\mathrm{age})+1.0\cdot\mathrm{female}+N(0,1)$ |
| 3 | Single / not married | 45,444 | $-1.2\,z(\mathrm{age})-0.5\,z_{\mathrm{stab}}+N(0,1)$ |
| 4 | Separated | 19,770 | $-z_{\mathrm{stab}}+N(0,1)$ |
| 5 | Civil marriage | 29,775 | $-0.3\,z_{\mathrm{stab}}+N(0,1)$ |
| 6 | Married | 196,432 | All remaining rows; an assertion checks the remainder |

**Children.** `CNT_CHILDREN` is allocated at its 15 exact counts (from 19 children for 2 rows down to 0 children for 215,371 rows), the highest scores getting the most children, by $1.0\cdot\mathrm{partnered}-\lvert\mathrm{age}-37\rvert/10-1.5\cdot\mathrm{sentinel}+N(0,1)$, where partnered means Married or Civil marriage.

**Family size.** `CNT_FAM_MEMBERS` = children + 1 + partnered, with 2 random nulls.

**Car.** `FLAG_OWN_CAR` = Y for 104,587 rows, allocated by $0.6\,z_{\mathrm{soc}}+0.6\cdot\mathrm{male}+N(0,1)$. `OWN_CAR_AGE` is $\lfloor\mathrm{Gamma}(1.8,\ \mathrm{scale}\ 6)\rfloor$; 2.4% of rows are replaced by 64 or 65 (a spike), then the values are clipped to 0–91. It is null for the 202,924 non-owners plus 5 random owners, 202,929 rows (0.6599 missing, so it survives the Task 11 0.95 filter).

**Realty.** `FLAG_OWN_REALTY` = Y for 213,312 rows, allocated by $0.5\,z(\mathrm{age})+N(0,1)$.

**Contract type.** 29,279 revolving loans, allocated by $-0.3\,z(\mathrm{age})+N(0,1)$ (leaning young); the other 278,232 are cash loans.

### 2.6 Money amounts

- **Income:** $\max\left(2{,}250\cdot\mathrm{round}\left(e^{\ell}/2{,}250\right),\ 25{,}650\right)$ with $\ell=11.9+0.35\,z_{\mathrm{soc}}+0.15\cdot\mathrm{male}-0.2\cdot\mathrm{sentinel}+0.35\,N(0,1)$.
- **Cash loans:**
  - *Goods price:* $4{,}500\cdot\mathrm{round}\left(\exp\left(12.9+0.5(\ln\mathrm{income}-11.9)+0.5\,N(0,1)\right)/4{,}500\right)$, clipped to 40,500–4,050,000.
  - *Credit:* goods × ratio, where the ratio is 1 for 30% of loans and otherwise $1+\min(\mathrm{Gamma}(2,\ \mathrm{scale}\ 0.06),\ 0.6)$. Credit is rounded to 0.5, clipped to 45,000–4,050,000, and never below the goods price.
  - *Annuity:* the annuity formula $C\,r/\left(1-(1+r)^{-n}\right)$ with a term $n$ of 12, 18, 24, 30, 36, 48 or 60 months (probabilities 0.12, 0.08, 0.22, 0.08, 0.20, 0.15, 0.15) and a monthly rate $r=\mathrm{clip}(0.20-0.03\,z_{\mathrm{soc}}+0.03\,N(0,1),\ 0.08,\ 0.36)/12$, which falls as `z_soc` rises.
- **Revolving loans:** one of 19 fixed limits from 135,000 to 1,350,000, chosen by mapping $\Phi(0.8\,z_{\mathrm{soc}}+0.6\,N(0,1))$ linearly onto the limit index. Credit = goods = the limit, and annuity = 5% of the limit.
- **All loans:** annuity is rounded to 0.5 and clipped to 1,615.5–258,025.5.
- **Nulls:** the 278 null goods prices fall only on revolving loans, and the 12 null annuities only on cash loans.

### 2.7 Other attributes

- **No-structure columns.** `NAME_TYPE_SUITE` (including its 1,292 nulls) and `WEEKDAY_APPR_PROCESS_START` are exact-count shuffles and carry no structure.
- **Housing.** Allocated by $0.8\,z(\mathrm{age})+N(0,1)$; House / apartment goes to the highest scores.
- **Region ratings.** `REGION_RATING_CLIENT` is allocated by `z_reg` alone, and `REGION_RATING_CLIENT_W_CITY` by $z_{\mathrm{reg}}+0.35\,N(0,1)$; rating 1 goes to the highest `z_reg`.
- **`REGION_POPULATION_RELATIVE`.** 81 geometrically spaced values from 0.00029 to 0.072508, rounded to 6 decimal places. The bin sizes are 1 plus a largest-remainder split of the other 307,430 rows under Dirichlet(0.6, …, 0.6) weights, and values are allocated by $z_{\mathrm{reg}}+0.5\,N(0,1)$, the largest values to the highest scores.
- **Day offsets.**
  - `DAYS_BIRTH` = −age in days.
  - `DAYS_EMPLOYED` = $-\lfloor 365.25\,Y\rfloor$, where employment years $Y=\mathrm{Gamma}(1.3,\ \mathrm{scale}\ 4.2)\cdot e^{0.3 z_{\mathrm{stab}}}$, capped at $0.95\times(\mathrm{age}-18)$, and the result is clipped to −17,912–0. **365243 is then written into the 55,374 sentinel rows.**
  - `DAYS_REGISTRATION` = $\max\left(-\lfloor\mathrm{Beta}(1.1,2.2)\cdot\max(\mathrm{age\ days}-16\cdot365,0)\rfloor,\ -24{,}672\right)$ (float64).
  - `DAYS_ID_PUBLISH` = $-\lfloor\mathrm{Beta}(1.6,1.3)\cdot\min\left(7{,}197,\ \max(\mathrm{age\ days}-14\cdot365,\ 1)\right)\rfloor$ (int64).
  - `DAYS_LAST_PHONE_CHANGE` is 0 with probability 0.12 and otherwise $-\min(\lfloor\mathrm{Gamma}(1.1,\ \mathrm{scale}\ 870)\rfloor,\ 4{,}292)$, with 1 random null.
- **Contact flags.**
  - `FLAG_MOBIL` (307,510 ones) and `FLAG_CONT_MOBILE` (306,937 ones) are random with exact counts.
  - `FLAG_EMP_PHONE` = 0 on all 55,374 sentinel rows plus 12 random others (55,386 zeros).
  - `FLAG_WORK_PHONE` (61,308 ones) can be 1 only where the employer phone exists.
  - `FLAG_PHONE` (86,360 ones) is allocated by $0.5\,z(\mathrm{age})+N(0,1)$, and `FLAG_EMAIL` (17,442 ones) by $0.5\,z_{\mathrm{soc}}-0.3\,z(\mathrm{age})+N(0,1)$.
- **Occupation.**
  - Missing on all sentinel rows plus 41,017 random others (96,391 in total).
  - The other 211,120 rows are allocated by $z_{\mathrm{soc}}+0.7\,N(0,1)$ across 18 occupations in descending skill order (Managers, IT staff, High skill tech staff, Accountants, HR staff, Core staff, Medicine staff, Realty agents, Secretaries, Sales staff, Private service staff, Security staff, Drivers, Cooking staff, Waiters/barmen staff, Laborers, Cleaning staff, Low-skill Laborers), at exact counts.
- **Employer type.** `ORGANIZATION_TYPE` = `XNA` on exactly the sentinel rows. The other 252,137 rows are split across 57 types by largest remainder on the source's frequencies, then shuffled.
- **Application hour.** $\mathrm{clip}(\mathrm{rint}(N(12.06,\ 3.27^2)),\ 0,\ 23)$.
- **Six address-mismatch flags.** Each is `top_k` of $z_{\mathrm{mob}}+0.8\,N(0,1)$ at its exact count of ones. The four work-related flags (`REG_REGION_NOT_WORK_REGION`, `LIVE_REGION_NOT_WORK_REGION`, `REG_CITY_NOT_WORK_CITY`, `LIVE_CITY_NOT_WORK_CITY`) can be 1 only on non-sentinel rows.

### 2.8 External bureau scores (a Gaussian copula)

Three correlated latent variables $(e_1,e_2,e_3)$ are drawn from a trivariate normal with unit variances and correlations $\rho_{12}=0.20$, $\rho_{13}=0.20$, $\rho_{23}=0.15$. Each is mixed with other factors, passed through $\Phi$, mapped through an inverse Beta CDF and scaled to the source's range:

| Column | Argument of $\Phi$ | Beta | Range | Rounding | Missing rows | Coverage |
| --- | --- | --- | --- | --- | ---: | ---: |
| `EXT_SOURCE_1` | $0.75\,e_1+0.55\,z(\mathrm{age})+0.25\,z_{\mathrm{soc}}$ | (2, 2) | 0.0146–0.963 | 12 d.p. | 173,378 | 43.6% |
| `EXT_SOURCE_2` | $0.90\,e_2+0.30\,z_{\mathrm{soc}}$ | (3, 2) | 0–0.855 | 6 d.p. | 660 | 99.8% |
| `EXT_SOURCE_3` | $0.92\,e_3+0.20\,z(\mathrm{age})+0.10\,z_{\mathrm{stab}}$ | (2.4, 1.8) | 0.0005–0.896 | 6 d.p. | 60,965 | 80.2% |

Missingness is uniformly random, with exact counts. The arguments of $\Phi$ have variances 0.9275, 0.90 and 0.8964 rather than 1, so the marginals are slightly more concentrated than the named Beta distributions.

### 2.9 Building block

The block has 42 numeric columns (14 statistics × `_AVG`, `_MODE`, `_MEDI`), `TOTALAREA_MODE` and 4 categoricals.

- **Missingness.** One score, $-(0.9\,z_{\mathrm{bld}}+0.3\,z_{\mathrm{reg}})$, plus fresh $0.15\,N(0,1)$ noise per column group, drives every missing mask, so the masks overlap heavily, as they do in the source. Each statistic has its own exact missing count (from 150,007 for `YEARS_BEGINEXPLUATATION` to 214,865 for `COMMONAREA`), shared by its AVG, MODE and MEDI columns. `TOTALAREA_MODE` (148,431 missing) and each categorical have their own masks drawn the same way.
- **Values (the AVG column).**

| Statistic | Generator |
| --- | --- |
| `APARTMENTS`, `BASEMENTAREA`, `COMMONAREA`, `LANDAREA`, `LIVINGAPARTMENTS`, `LIVINGAREA`, `NONLIVINGAPARTMENTS`, `NONLIVINGAREA` | $m\cdot\exp(0.55\,z_{\mathrm{size}}+0.45\,N(0,1)-0.25)$, with base means $m$ from 0.009 to 0.117 |
| `YEARS_BEGINEXPLUATATION` | $0.995-\lvert N(0,\ 0.025^2)\rvert$ |
| `YEARS_BUILD` | Beta(15, 5) |
| `FLOORSMAX` | $f/24$ with $f=\mathrm{clip}(\mathrm{rint}(e^{1.6+0.45 z_{\mathrm{size}}+0.35 N(0,1)}),\ 0,\ 24)$ |
| `FLOORSMIN` | $\max(f-U\lbrace 0,1,2\rbrace,\ 0)/24$, with the same $f$ |
| `ELEVATORS` | $\mathrm{clip}(\mathrm{rint}(2\,e^{0.6+0.6 z_{\mathrm{size}}}\cdot U(0,1)),\ 0,\ 25)/25$ |
| `ENTRANCES` | $\mathrm{clip}(\mathrm{rint}(e^{1.2+0.4 z_{\mathrm{size}}+0.3 N(0,1)}),\ 1,\ 29)/29$ |

  All values are clipped to [0, 1] and rounded to 4 decimal places.
- **MEDI and MODE.** MEDI equals AVG in 70% of rows and is otherwise AVG × $e^{0.08 N(0,1)}$; MODE = AVG + N(0, 0.01²). Both are clipped and rounded the same way.
- **`TOTALAREA_MODE`.** $0.103\cdot\exp(0.55\,z_{\mathrm{size}}+0.4\,N(0,1)-0.2)$, clipped and rounded.
- **Categoricals.** `FONDKAPREMONT_MODE`, `HOUSETYPE_MODE`, `WALLSMATERIAL_MODE` and `EMERGENCYSTATE_MODE` are exact-count shuffles on their non-missing rows.

### 2.10 Social circle and bureau enquiries

- **Social circle.** `OBS_30` ~ NegBin(0.7, 0.33); `OBS_60` = `OBS_30` + a change of −1, 0 or +1 on 0.5% of rows, floored at 0; `DEF_30` ~ Binomial(`OBS_30`, 0.10); `DEF_60` ~ Binomial(`DEF_30`, 0.70). The four columns share one random mask of 1,021 rows.
- **Bureau enquiries.** `HOUR` ~ Bin(1, 0.0053), `DAY` ~ Bin(1, 0.0048), `WEEK` ~ Bin(2, 0.016), `MON` ~ NegBin(0.25, 0.48), `QRT` ~ NegBin(0.45, 0.62), `YEAR` ~ NegBin(1.2, 0.39). The six columns share one random mask of 41,519 rows.

### 2.11 Document flags

Each of the 20 `FLAG_DOCUMENT_k` columns has its exact number of ones on random rows. `FLAG_DOCUMENT_3` (218,340 ones) can appear only on cash loans.

### 2.12 The default label

The latent logit is built from the generated features; the weights are in `LOGIT_WEIGHTS`, and $z(\cdot)$ is the z-score of §1.6. Write $E_k$ for `EXT_SOURCE_k`, $\tilde G$ for the goods price with nulls replaced by the credit amount, $C$ for credit, $\tilde A$ for the annuity with nulls replaced by $0.05\,C$, $I$ for income, $S$ for the sentinel indicator and $Y$ for the employment years of §2.7.

$$
\begin{aligned}
\eta^{\mathrm{HC}} ={}& -0.95\cdot1.4\tanh\left(1.2\,z(E_3)\right)-0.80\cdot1.4\tanh\left(1.2\,z(E_2)\right)-0.52\,z(E_1)\\
&-2.20\,z(\ln\tilde G)+2.20\,z(\ln C)+0.90\cdot\mathbf{1}\left\lbrace C/\tilde G>1.25\right\rbrace-0.60\,\mathrm{clip}\left(z(\ln\tilde G+\ln C)^2,0,6\right)\\
&-0.30\,(1-S)\,z\left(\ln(1+Y)\right)-0.35\,S-0.10\,z(\mathrm{age})+\textstyle\sum_j\beta_j x_j\\
&+0.25\cdot\mathbf{1}\left\lbrace z(E_3)<-1\right\rbrace+0.25\cdot\mathbf{1}\left\lbrace\mathrm{male}\wedge\mathrm{age}<30\right\rbrace+0.55\,\mathrm{clip}\left(z(E_3)\,z(E_2),-3,3\right)\\
&+0.18\,\mathrm{clip}\left(z(\ln I)^2,0,6\right)+0.10\,\mathrm{clip}\left(z(\tilde A/C)^2,0,6\right).
\end{aligned}
$$

The goods and credit terms together mainly encode the credit-to-goods mark-up; the clipped square makes risk peak at medium loan sizes. The other main effects $\sum_j\beta_j x_j$ are:

| Term $x_j$ | Weight $\beta_j$ |
| --- | ---: |
| Male | +0.28 |
| $z$(`DAYS_ID_PUBLISH`) | +0.13 |
| Higher education | −0.30 |
| Married | −0.15 |
| No car | +0.14 |
| `FLAG_DOCUMENT_3` | +0.20 |
| $z$(`DAYS_LAST_PHONE_CHANGE`), the null set to the median | +0.12 |
| Car owners only: $z$(`OWN_CAR_AGE`), nulls set to 9 before standardising | +0.10 |
| Cash loan | +0.28 |
| min(`AMT_REQ_CREDIT_BUREAU_QRT`, 5), nulls set to 0 | +0.09 |
| `REGION_RATING_CLIENT_W_CITY` − 2 | +0.18 |
| min(`DEF_30_CNT_SOCIAL_CIRCLE`, 3), nulls set to 0 | +0.10 |
| Manual occupation (Laborers, Drivers, Low-skill Laborers, Cleaning staff, Cooking staff, Waiters/barmen staff, Security staff) | +0.12 |
| $z(\tilde A/C)$ (`annuity_ratio`) | 0.00 |
| Intercept | 0.00 |

The label is then drawn on stream `(0, 1)` by §1.3 from $0.50\,\eta^{\mathrm{HC}}$, whose standard deviation is 1.033, giving exactly **24,825** positives. The non-linear terms (saturating `tanh`, thresholds, the `EXT` interaction and the clipped squares) are what let gradient-boosted trees outperform logistic regression by roughly the paper's margin.

### 2.13 Types

| Group | Count | dtype |
| --- | ---: | --- |
| Key `SK_ID_CURR` and label `TARGET` | 2 | int64 |
| Integer numeric (`CNT_CHILDREN`, `DAYS_BIRTH`, `DAYS_EMPLOYED`, `DAYS_ID_PUBLISH`, both region ratings, `HOUR_APPR_PROCESS_START`) | 7 | int64 |
| Other numeric | 65 | float64 |
| Binary flags (6 contact, 6 address-mismatch, 20 document) | 32 | int64 |
| Text | 16 | object |
| **Total** | **122** | 72 numeric + 16 object + 32 flags + key + label |

## Recipe II: IEEE-CIS (`train_transaction.csv`, `train_identity.csv`)

Module: `tfd_synthetic_ieee.py`. Entry point: `generate_ieee(signal_scale=1.45)`, which returns `(tx, ident, info)`.

### 3.1 Assertions

- 394 unique transaction columns, in the block order 5 + 6 + 2 + 2 + 2 + 14 + 15 + 9 + 339 (`TransactionID`, `isFraud`, `TransactionDT`, `TransactionAmt`, `ProductCD`; `card1`–`card6`; `addr1`–`addr2`; `dist1`–`dist2`; `P_emaildomain`, `R_emaildomain`; `C1`–`C14`; `D1`–`D15`; `M1`–`M9`; `V1`–`V339`).
- 41 identity columns: 23 float64, 17 object and 1 int64 (`TransactionID`).
- The 12 Vesta groups together cover exactly 339 columns.

### 3.2 Card holders

There are 200,000 synthetic card holders ("users"). Each has:

| Attribute | Definition |
| --- | --- |
| Risk `u_risk` | N(0, 1) |
| Fraud-ring member `ring` | Bernoulli(0.015) |
| Fraud propensity `f_user` | `u_risk` + 2·`ring` |
| Card-not-present tendency `u_cnp` | 2.5 with probability 0.13 (else 0), plus N(0, 1) |
| Product tendency `u_prod` | N(0, 1) |
| Identity tendency `u_idp` | N(0, 1) + 0.25·`f_user` |
| Activity | $\exp(0.6\,N(0,1)+0.25\,f)$ |
| Account age (days) | 0 with probability 0.20 (0.30 if $f>1$), otherwise $\lfloor\mathrm{Gamma}(1.1,\ \mathrm{scale}\ 120)\rfloor$; shrunk to $\lfloor 0.15\times\rfloor$ when $f>1.5$ |
| Device family | windows, ios, mac, android or other: a Gumbel choice (§1.4) with base shares 0.47, 0.22, 0.12, 0.17, 0.02 and tilts −0.3, +0.25, −0.3, +0.45, +0.2 on $f$ |

### 3.3 Card and address attributes (fixed per user)

| Column | Levels | Construction |
| --- | ---: | --- |
| `card1` | 13,553 | Distinct integers from 1,000–18,396; every level placed once, the rest Zipf(1.05) |
| `card2` | 500 | Distinct values from 100–600; every level placed once, the rest Zipf(0.9) |
| `card3` | 118 | 150 by default; users with `u_cnp` > 1.5 get 185 (70%) or 150 (30%); a further 2.2% of users draw from the other 116 values, Zipf(1.0) |
| `card5` | 233 | 10 main values with fixed shares (226: 0.50, 224: 0.14, 166: 0.097, 102: 0.049, 117: 0.044, 138: 0.032, 195: 0.030, 137: 0.020, 126: 0.017, 219: 0.016) plus 223 values sharing 0.155 by Zipf(1.0) |
| `card4` | 4 | visa 0.652, mastercard 0.321, amex 0.0145, discover 0.0125 |
| `card6` | 4 | credit with probability $\sigma(\ln(0.253/0.747)+0.55\,f)$, which is 25.3% at $f=0$ and rises with $f$; otherwise debit; then 30 users get "deferred debit" and 15 get "charge card" |
| `addr1` | 331 | Distinct values from 100–540; every level placed once, the rest Zipf(1.1) |
| `addr2` | 74 | 87 with probability 0.88, plus 73 other values sharing 0.12 by Zipf(1.3) |
| `P_emaildomain` | 60 | A Gumbel choice over 60 domains, with log-weights from fixed popularity counts and tilts on $f$: protonmail.com +2.2, mail.com +1.6, outlook.es +1.3, anonymous.com +0.9, outlook.com +0.9, hotmail.com +0.5, gmail.com +0.2, yahoo.com −0.2, aol.com −0.3, all others 0 |
| `R_emaildomain` | 60 | Equal to the purchaser's domain with probability $0.80-0.15\tanh(f)$, otherwise an independent draw from the same tilted choice |

### 3.4 Transactions

- **Assigning users.** The first 200,000 slots go one to each user, so every user and every `card1` level appears. The other 390,540 slots are drawn in proportion to activity × Lomax(1.6) (NumPy's `pareto`), and all 590,540 slots are then shuffled.
- **`TransactionDT`.** Sorted uniform integers, with the two ends forced to exactly 86,400 and 15,811,131.
- **`TransactionID`.** The contiguous range 2,987,000–3,577,539 (see [departure 1](#known-departures-and-specification-conflicts)).

### 3.5 `ProductCD`

- W gets exactly round(0.889 × 590,540) = 524,990 rows.
- The 65,550 non-W rows are `top_k` of $u_{\mathrm{cnp}}+0.35\,N(0,1)$.
- They are split into C, R, H and S by largest remainder on the source's proportions (68,519 : 37,699 : 33,024 : 11,628), giving 29,770, 16,380, 14,348 and 5,052 rows, allocated in that order by $u_{\mathrm{prod}}+0.3\,N(0,1)+0.4\,f$.

### 3.6 Which transactions have identity rows

- `has_id` = `top_k`($u_{\mathrm{idp}}+0.5\,N(0,1)+10\cdot\mathrm{nonW}$, 144,233).
- The +10 offset guarantees in practice that every non-W row gets an identity row; the remaining 78,683 go to the W rows with the highest identity tendency.
- Because the identity tendency rises with $f$, rows with identity end up with a fraud rate of 5.56%, against 2.83% for rows without.

### 3.7 `TransactionAmt`

| Product | Amount |
| --- | --- |
| W | $\exp\left(N(4.3,\ 0.9^2)+0.15\,f\right)$, to 2 d.p. |
| C | $\exp\left(N(3.4,\ 0.8^2)\right)$, to 3 d.p. |
| H | Uniform choice from 25, 35, 50, 75, 100, 150, 200, 250 |
| R | Uniform choice from 25, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500 |
| S | Uniform choice from 20, 25, 30, 35, 50, 100, 150, 200, 300 |

- **Ring fingerprint.** 85% of ring members' W transactions are redrawn uniformly in [117, 121], to 2 d.p.
- **Range.** Values are clipped to the source's range, and the largest and smallest values are overwritten with exactly 31,937.391 and 0.251.

### 3.8 Card, address and e-mail nulls

All masks have exact counts of round(share × 590,540).

| Column(s) | Share | Rows | Mask |
| --- | ---: | ---: | --- |
| `card2` / `card3` / `card5` | 1.51% / 0.27% / 0.72% | 8,917 / 1,594 / 4,252 | Independent random masks |
| `card4`, `card6` | 0.27% | 1,594 | One shared random mask |
| `addr1`, `addr2` | 11.1% | 65,550 | One shared mask, score $2\cdot\mathrm{nonW}+N(0,1)$: mostly non-W rows |
| `P_emaildomain` | 16.0% | 94,486 | Score $0.5\,N_{\mathrm{user}}+N(0,1)$: a user-level component |
| `R_emaildomain` | 65.0% | 383,851 | Score $-3\cdot\mathrm{nonW}-0.3\,f+N(0,1)$: non-W and high-propensity rows are less often missing |

Coverage repair (§1.1) then restores every declared level among the non-null values of `card2`, `card3`, `card5`, `addr1`, `addr2`, `card4`, `card6` and both e-mail columns.

### 3.9 Distance and count columns

- **`dist1`.** A far draw, $\lfloor e^{N(5.5,1)}\rfloor$, with probability $0.08+0.08\tanh(\max(f,0))$, otherwise a near draw, $\lfloor e^{N(1.8,\ 1.3^2)}\rfloor$; clipped to 0–10,286. 59.3% missing, by the score $3\cdot\mathrm{nonW}+N(0,1)$, so mostly on non-W rows.
- **`dist2`.** $\lfloor e^{N(3.5,\ 1.6^2)}\rfloor$, clipped to 0–11,623. 93.6% missing, by the score $-3\cdot\mathrm{nonW}+N(0,1)$, so mostly on W rows.
- **`C1`–`C14`.** With rate $\lambda=\mathrm{activity}\times(0.8+0.6\max(f,0))$ and a heavy-tail multiplier $h=e^{N(2.5,\ 1.2^2)}$ on 3% of rows (1 otherwise), `C1` = 1 + Poisson(min($\lambda h$, 4,000)). The others follow structural rules:

| Column | Rule | Missing |
| --- | --- | ---: |
| `C1` | 1 + Poisson(min(λh, 4,000)) | 0% |
| `C2` | `C1` + Poisson(0.3) | 0% |
| `C3` | Bernoulli(0.004) | 0% |
| `C4` | Poisson(λ) on non-W rows, else 0 | 0.8% |
| `C5` | Poisson(0.8 · activity) | 99.5% |
| `C6` | max(`C1` − Poisson(0.3), 0) | 1.4% |
| `C7` | Poisson(0.6λ) on non-W rows, else 0 | 2.1% |
| `C8` | Poisson(λ) on non-W rows, else 0 | 2.9% |
| `C9` | Poisson(activity) on W rows, else 0 | 4.7% |
| `C10` | Poisson(0.8λ) on non-W rows, else 0 | 3.3% |
| `C11` | max(`C1` − Poisson(0.2), 1) | 0.4% |
| `C12` | Poisson(0.5λ) on non-W rows, else 0 | 3.8% |
| `C13` | 1 + Poisson(3λ) | 89.5% |
| `C14` | 1 + Poisson(1.2λ) | 89.8% |

  All are capped at 4,685; the masks are uniformly random with exact counts.

### 3.10 `D1`–`D15`

| Column | Definition | Missing |
| --- | --- | ---: |
| `D1` | Account age + days since the user's first transaction, floored, clipped to 0–640 | 5.9% (random) |
| `D2` | Equal to `D1`; its mask has score $2\cdot\mathrm{D1\ missing}+1\cdot\mathbf{1}\lbrace D1=0\rbrace+U(0,1)$, so it contains every `D1`-missing row | 10.7% |
| `D3` | Days since the same user's previous transaction (via a lexicographic sort by user, then time), floored; a user's first transaction gets 0; clipped to 0–819 | 10.7% |
| `D4` | clip(`D1` + round(N(0, 30²)), −122, 869) | 17.4% |
| `D5` | clip(`D3` + Poisson(2), 0, 819) | 17.4% |
| `D6` | clip(round(Gamma(0.6, scale 80)), −83, 873) | 23.5% |
| `D7` | clip(round(Gamma(0.5, scale 60)), 0, 843) | 16.1% |
| `D8` | round(24 · clip(Gamma(0.9, scale 140), 0, 1,707.79)) / 24, on a 1/24 grid | 51.6% |
| `D9` | The fractional part of `D8`, to 6 d.p.; its mask has score $2\cdot\mathrm{D8\ missing}+U(0,1)$, so it contains every `D8`-missing row | 90.2% |
| `D10` | clip(`D1` − Poisson(5), 0, 876) | 4.7% |
| `D11` | clip(`D1` + round(N(0, 20²)), −53, 671) | 50.9% |
| `D12` | clip(round(Gamma(0.5, scale 60)), −83, 879) | 86.0% |
| `D13` | clip(round(Gamma(0.5, scale 30)), 0, 819) | 87.5% |
| `D14` | clip(round(Gamma(0.5, scale 60)), −193, 878) | 89.0% |
| `D15` | clip(`D1` + Poisson(10), 0, 879) | 76.4% |

Masks not described in the table are uniformly random with exact counts. `D9` at 90.2% survives the Task 11 0.95 filter. The negative lower clips of `D6`, `D12` and `D14` are inert, because rounded Gamma draws are non-negative.

### 3.11 `M1`–`M9`

- Each is T with probability $\sigma\left(\mathrm{logit}(p_k)+s_k\tanh(f)\right)$, else F, where $p_k$ is 0.995, 0.88, 0.78, 0.40, 0.45, 0.50, 0.13, 0.37 and 0.84 for `M1` to `M9`, and the shifts $s_k$ are −0.5 for `M4`, +0.3 for `M5`, −0.35 for `M6` and 0 otherwise.
- Missing shares are exact: `M1`–`M3` 0%, `M4` 77.3%, `M5` 77.3%, `M6` 87.0%, `M7` 89.0%, `M8` 90.0%, `M9` 92.0%. The mask score is $-1\cdot\mathrm{nonW}+N(0,1)$, so W rows go missing first; in the re-run for this README, `M4` was missing on 81.3% of W rows and 45.4% of non-W rows.
- Nulls are written as the **literal `NaN` token** (see [Writing the Files](#writing-the-files-and-the-manifest)).

### 3.12 `V1`–`V339` (the Vesta block)

Two row-level drivers are shared by all groups: $g_{\mathrm{fraud}}=0.85\,f+0.55\,N(0,1)$ and $g_{\mathrm{act}}=z(\ln\mathrm{activity})+0.3\,N(0,1)$. Each group has a factor

$$
g=L\,g_{\mathrm{fraud}}+(1-L)\,g_{\mathrm{act}}+0.5\,N(0,1)+\mathbf{1}\lbrace L\ge0.7\rbrace\cdot2.0\cdot\mathrm{ring}\cdot(+1\ \text{on W rows},\ -1\ \text{otherwise}),
$$

where $L$ is the group's fraud loading.

| Group | Columns | Missing share | Missing rows | Identity-linked | Loading $L$ | Amount-type columns | Ring shift |
| --- | ---: | ---: | ---: | :---: | ---: | --- | :---: |
| V1–V11 | 11 | 0.0% | 0 | no | 0.10 | none (binary) | no |
| V12–V34 | 23 | 0.2% | 1,181 | no | 0.45 | none | no |
| V35–V52 | 18 | 28.6% | 168,894 | no | 0.35 | none | no |
| V53–V74 | 22 | 13.1% | 77,361 | no | 0.55 | none | no |
| V75–V94 | 20 | 15.1% | 89,172 | no | 0.55 | none | no |
| V95–V137 | 43 | 0.05% | 295 | no | 0.15 | V126–V137 | no |
| V138–V166 | 29 | 86.1% | 508,455 | yes | 0.30 | V159–V166 | no |
| V167–V216 | 50 | 76.4% | 451,173 | yes | 0.70 | V202–V216 | **yes** |
| V217–V278 | 62 | 77.9% | 460,031 | yes | 0.80 | V263–V278 | **yes** |
| V279–V306 | 28 | 0.003% | 18 | no | 0.60 | V306 | no |
| V307–V321 | 15 | 82.0% | 484,243 | yes | 0.40 | V307–V321 | no |
| V322–V339 | 18 | 86.1% | 508,455 | yes | 0.30 | V331–V339 | no |

- **Missingness.** One exact-count mask per group, shared by its columns. In the identity-linked groups the score is $-4\cdot\mathrm{has\_id}+U(0,1)$, so rows without identity go missing first; because every identity-linked share exceeds the 75.575% of rows without identity, all of those rows are missing in these groups, plus some rows with identity.
- **Column values.**
  - *Amount-type columns (76 in all):* zero with a probability drawn once per column from U(0.5, 0.9); otherwise $\mathrm{amount}\times e^{0.8g+N(0,1)}\times m_j$, with $m_j\sim U(0.5,3)$ drawn once per column, to 4 d.p.
  - *V1–V11:* binary, $\mathbf{1}\lbrace g+N(0,1)>c_j\rbrace$ with $c_j\sim U(-2.5,-0.5)$ drawn once per column.
  - *All other columns:* Poisson($\lambda_j\,e^{\mathrm{clip}(0.6g+0.4N(0,1),\ -6,\ 6)}$) with $\lambda_j\sim U(0.08,2.5)$ drawn once per column.
- **What the trees learn.** The ring shift in V167–V216 and V217–V278 (+2.0 on ring members' W rows, −2.0 on their non-W rows) is the main fingerprint the tree ensembles pick up.

### 3.13 Device vocabularies (stream `(1, 2)`)

The vocabularies are built deterministically so that each column's number of distinct levels is exact; each total is checked by an assertion.

| Column | Levels | Composition |
| --- | ---: | --- |
| `id_30` (operating system) | 132 | windows 6, ios 45 (`iOS 9.x.y`–`iOS 12.x.y`), mac 40 (34 `Mac OS X 10_x_y` plus 6 `Mac OS X 10.x`), android 38 (de-duplicated), other 3 (`Linux`, `other`, `func`) |
| `id_31` (browser) | 164 | Chrome, Edge, IE, Firefox, Opera and minor browsers for windows; Safari for mac; mobile Safari, Chrome for iOS and in-app browsers for ios; Chrome for Android, Samsung and vendor browsers for android; 5 for other. Duplicates are removed and the windows list is trimmed to the exact total |
| `id_33` (screen resolution) | 260 | 120 desktop and 140 mobile `WxH` strings with width > height, from shuffled width and height grids, with no string shared between the two lists |
| `DeviceInfo` | 1,786 | 6 fixed (`Windows`, `Trident/7.0`, `rv:11.0` for windows; `MacOS`; `iOS Device`; `Linux`) and 1,780 generated Android strings of the form `<brand><series><code><suffix> Build/<build>` |

### 3.14 Identity table

The identity table holds the 144,233 `has_id` rows, in transaction order.

- **Device columns.** Each user's `DeviceInfo`, `id_30`, `id_31` and `id_33` are drawn from their device family's vocabulary with shuffled Zipf weights (exponents 1.05, 1.1, 1.2 and 1.0), then copied to all their identity rows. For `id_33`, ios and android users draw from the mobile list and all others from the desktop list.
- **Rings.** Ring members' identity rows are overwritten with a shared fingerprint: one of **3 Android devices** (drawn per row from a fixed pool), the OS string `Android 5.0.2`, the browser `chrome generic for android`, and one mobile resolution.
- **Masks.** Exact within-table shares, uniformly random, followed by coverage repair for `DeviceInfo`, `id_30`, `id_31` and `id_33`.
- **`DeviceType`.** mobile for the ios and android families and desktop otherwise, with **32.45%** missing within the table, so that the joined-frame share is $0.75575+0.24425\times0.3245=0.835$.
- **Categorical id fields** (Gumbel choices, §1.4, with tilts on $f$):

| Column | Levels (base shares) | Tilts | Missing |
| --- | --- | --- | ---: |
| `id_12` | NotFound 0.76, Found 0.24 | +0.2, −0.2 | 0% |
| `id_15` | Found 0.62, New 0.30, Unknown 0.08 | −0.3, +0.5, +0.1 | 2.3% |
| `id_16` | Found 0.85, NotFound 0.15 | −0.1, +0.2 | 10.3% |
| `id_23` | IP_PROXY:TRANSPARENT 0.70, IP_PROXY:ANONYMOUS 0.18, IP_PROXY:HIDDEN 0.12 | 0, +0.6, +0.3 | 96.5% |
| `id_27` | Found 0.98, NotFound 0.02 | none | 96.5% |
| `id_28` | New where `id_15` = New, else Found | derived | 2.3% (own mask) |
| `id_29` | Found 0.52, NotFound 0.48 | −0.2, +0.2 | 2.3% |
| `id_34` | match_status:2 0.85, match_status:1 0.15 | 0, +0.3 | 46.1% |
| `id_35`–`id_38` | T with share 0.55, 0.15, 0.80, 0.47; else F | F: +0.25 | 0% |

- **Numeric id fields** (23 float64 columns, drawn independently within the source's ranges). Only `id_02` carries a fraud tilt:

| Column | Generator | Missing |
| --- | --- | ---: |
| `id_01` | −5 with probability 0.8, else −5 × U{0,…,20} | 0% |
| `id_02` | clip(⌊exp(N(11.6, 1.5²) − 0.3 f)⌋, 1, 999,595) | 2.3% |
| `id_03` | 0 with probability 0.9, else U{−13,…,10} | 99.3% |
| `id_04` | 0 with probability 0.95, else U{−28,…,−1} | 99.3% |
| `id_05` | U{−72,…,52} with probability 0.4, else 0 | 99.3% |
| `id_06` | −U{0,…,99} with probability 0.5, else 0 | 99.3% |
| `id_07`, `id_08` | U{−46,…,52}; −U{0,…,100} | 99.3% |
| `id_09`, `id_10` | 0 with probability 0.85, else U{−36,…,25}; −U{1,…,100} | 48.0% |
| `id_11` | 100 with probability 0.9, else U(90, 100) to 2 d.p. | 75.0% |
| `id_13`, `id_14`, `id_18` | U{10,…,64}; 60 × a Zipf(1.4) draw from {−11,…,12}; U{10,…,29} | 75.0% |
| `id_17`, `id_19`, `id_20` | 166 with probability 0.6, else U{100,…,229}; U{100,…,671}; U{100,…,661} | 3.4% |
| `id_21`, `id_22`, `id_24`, `id_25`, `id_26` | U{100,…,854}; U{10,…,44}; U{11,…,26}; U{100,…,548}; U{100,…,216} | 96.5% |
| `id_32` | 24, 32, 16, 0 with probabilities 0.55, 0.43, 0.019, 0.001 | 75.0% |

### 3.15 The fraud label

$$
\eta^{\mathrm{IEEE}}=\sum_j\beta_j x_j,\qquad y=\text{top-}20{,}663\ \text{of}\ 1.45\,\eta^{\mathrm{IEEE}}+\varepsilon\quad(\text{stream }(1,1)).
$$

**Strongest terms:**

| Term $x_j$ | Weight $\beta_j$ |
| --- | ---: |
| `u_risk` of the card holder | 0.5 |
| Ring member | **7.0** |
| Account age ≤ 1 day (`D1` before masking) | 1.6 |
| Burst: `C1` ≥ 4 and `D1` ≤ 30 (both before masking and capping) | 1.6 |
| $(\ln\mathrm{amount}-4.3)^2$ | 0.5 |
| Product C | 0.4 |

**Weaker terms:**

| Term $x_j$ | Weight $\beta_j$ |
| --- | ---: |
| Product S or H | 0.3 |
| Product R | 0.2 |
| `card6` = credit | 0.3 |
| Risky purchaser e-mail (anonymous.com, protonmail.com, mail.com, outlook.es) | 0.3 |
| Purchaser and recipient domains both present and different | 0.3 |
| `id_15` = New | 0.3 |
| Risky browser (`id_31` contains generic, samsung, android or webview) | 0.3 |
| `dist1` > 100 (nulls count as 0) | 0.3 |
| Fractional cents in the amount | 0.3 |
| `M4` = F | 0.2 |
| `DeviceType` = mobile | 0.15 |
| Intercept | 0.0 |

The scaled logit has standard deviation 2.257. The labels are drawn on stream `(1, 1)`, giving exactly **20,663** frauds and 569,877 non-frauds. Apart from the two "before masking" terms, every term reads the column as written, after masking, so a null never adds risk.

### 3.16 Types

| Table | int64 | float64 | object | Total |
| --- | ---: | ---: | ---: | ---: |
| Transactions | 4 (`TransactionID`, `isFraud`, `TransactionDT`, `card1`) | 376 | 14 (`ProductCD`, `card4`, `card6`, both e-mail domains, `M1`–`M9`) | 394 |
| Identity | 1 (`TransactionID`) | 23 | 17 | 41 |
| Left join on `TransactionID` | | | | 434 (432 predictive) |

## Writing the Files and the Manifest

Module: `build_synthetic_inputs.py`. Entry point: `build(out_dir)`.

`write_csv_atomic` writes 50,000 rows per chunk to `<name>.tmp`, then calls `os.replace`, so a reader never sees a half-written file. It uses LF line endings and no index.

| File | Shape | Encoding | How nulls are written |
| --- | --- | --- | --- |
| `application_train.csv` | 307,511 × 122 | UTF-8 **with BOM** | Empty field |
| `train_transaction.csv` | 590,540 × 394 | UTF-8 | Numeric: empty field. The 14 object columns (`ProductCD`, `card4`, `card6`, `P_emaildomain`, `R_emaildomain`, `M1`–`M9`): the literal token **`NaN`** |
| `train_identity.csv` | 144,233 × 41 | UTF-8 | Empty field |

The `NaN` token matches the study's Task 3 reader for the transaction file (`keep_default_na=False, na_values=['', 'NA']`): the token is not in that list, so `M1`–`M9` keep `NaN` as a string until Task 5 maps it to the explicit level `NOT_APPLICABLE`. In the other object columns a literal `NaN` means an ordinary null; the validator's learnability check maps it back to null before modelling, noting in its code that the study does the same.

`SYNTHETIC_MANIFEST.json` records:

| Key | Content |
| --- | --- |
| `SYNTHETIC`, `tag` | `true`, and the SYNTHETIC FIXTURE statement |
| `built_utc`, `guideline` | Build time, and the specification file the build follows |
| `master_seed`, `rng`, `signal_scale` | 42, the stream scheme, and the scales {home_credit: 0.50, ieee_cis: 1.45} |
| `generator_info` | Latent-logit standard deviations, dtype counts, and the IEEE-CIS fraud rates with and without identity |
| `environment` | Python, NumPy and pandas versions, and the platform |
| `files` | For each file: rows, columns, bytes, the **SHA-256 of the file**, the **SHA-256 of the in-memory frame** (column names, dtypes and `pandas.util.hash_pandas_object` row hashes, so it does not depend on CSV formatting), encoding and null convention |
| `reader_settings` | The `read_csv` settings for each file |
| `spec_resolutions` | The thirteen specification resolutions and departures in `SPEC_RESOLUTIONS`: departures 1–9 and 11–14 [below](#known-departures-and-specification-conflicts) |
| `timings` | Seconds spent generating and writing each file |
| `validation`, `learnability` | Added by the validator (see below) |

The last recorded build also carries an `amendments` entry, added by hand on 2026-12-05 when departures 11 to 14 below were documented. No script writes that key, and no data was regenerated for it. The same four departures were then added to `SPEC_RESOLUTIONS` in `build_synthetic_inputs.py`, so every new build writes them under `spec_resolutions`. These entries change only the manifest; the CSVs and their hashes are unaffected.

## Validation

Module: `validate_synthetic_inputs.py`. Entry point: `main()`. The validator:

1. **Re-reads the files from disk** with the study's Task 3 settings:

| File | `read_csv` settings |
| --- | --- |
| `application_train.csv` | `encoding='utf-8-sig'`, `na_values=['', 'NA', 'NaN']`, `keep_default_na=False` |
| `train_transaction.csv` | `keep_default_na=False`, `na_values=['', 'NA']` |
| `train_identity.csv` | pandas defaults |

2. **Runs the structural ("hard") checks.** There are 100 without `--learnability` and 102 with it:

| Group | Checks | What is checked |
| --- | ---: | --- |
| Home Credit | 22 | Shape; column order; unique key; `TARGET` sum (24,825) and base rate (0.080729 ± 10⁻⁴); the 16 object columns; 32 int64 0/1 flags; 72 numeric predictive columns; 55,374 sentinel rows; **9,152,465** missing cells; predictive width 120; `EXT_SOURCE_1`–`3` coverage (± 2 × 10⁻³); `OWN_CAR_AGE` missing share (± 10⁻³); `REGION_RATING_CLIENT_W_CITY` levels {1, 2, 3}; positive amounts; F and M present; "Higher education" present; `FLAG_OWN_CAR` is text |
| Transactions | 52 | Shape; column order; `isFraud` counts (20,663 and 569,877) and base rate; key unique and in range; `TransactionDT` and `TransactionAmt` ranges; W share; for each of `M1`–`M9`: the number of `NaN` tokens, zero genuine nulls and only allowed levels; missing shares of `card4`, `card6` and both e-mail columns (± 10⁻⁴); distinct levels of `card1`, `card2`, `card3`, `card5`, `addr1`, `addr2`; missing shares of `C5`, `D9`, `dist2`; the Task 11 survive and drop checks |
| Identity | 14 | Shape; column order; unique key; the 23/17/1 dtype partition; keys ⊆ transaction keys; coverage κ = 0.24425 (± 10⁻⁴); `id_35`–`id_38` levels {F, T}; distinct levels of `DeviceInfo`, `id_30`, `id_31`, `id_33` |
| Join | 5 | 590,540 × 434 with `validate="one_to_one"`; no `_x`/`_y` suffixes; `isFraud` sum; `DeviceType` joined missing share 0.835 (± 10⁻³); predictive width 432 |
| Files | 7 | Each file's SHA-256 matches the manifest; each table, **regenerated in memory**, has the manifest's frame hash (determinism); `application_train.csv` starts with the UTF-8 BOM |
| Learnability (`--learnability` only) | 2 | Encoded width $p$ in [200, 260] for Home Credit and [400, 650] for IEEE-CIS |

3. **Records diagnostic ("target") checks**, which are reported but do not fail the run: the mean row missingness $U$ of each dataset against the specification's bands, `TransactionID` non-contiguity, and, with `--learnability`, the two SHAP overlaps and the seven baseline scores.

4. **Writes the results.** A check group that raises counts as a failure. Every check is written to `validation_report.json` with its expected value, observed value, pass flag and kind; the summary (`hard_checks`, `hard_failed`, `target_checks`, `target_missed`, `seconds`) is merged into the manifest under `validation`, and the learnability results under `learnability`. The exit code is 0 when no hard check failed and 1 otherwise.

**The learnability check** (`tfd_synthetic_learnability.evaluate`) is a light reconstruction of the study's preprocessing, not the study pipeline:

- a stratified 80/20 split with seed 42, then a stratified 10% validation fold carved from the training part;
- columns over 95% missing in training dropped;
- numeric columns imputed with the training median; text columns one-hot encoded with a `MISSING` level; the high-cardinality columns `card1`, `card2`, `card3`, `card5`, `addr1`, `id_30`, `id_31`, `id_33` and `DeviceInfo` frequency-encoded (IEEE-CIS only; Home Credit passes no high-cardinality list, so all its text columns are one-hot encoded);
- the Task 17 XGBoost and Task 18 LightGBM hyperparameters (2,000 rounds with early stopping after 50 on validation AUC, learning rate 0.05; XGBoost depth 6 with `scale_pos_weight` equal to the class ratio; LightGBM 64 leaves with `is_unbalance`), and a class-balanced, standard-scaled logistic regression;
- for Home Credit, XGBoost's path-dependent TreeSHAP on 20,000 seeded test rows, ranked by mean absolute contribution and compared with the paper's Figure 9 top 5 and top 20.

The scores therefore show that the signal is calibrated. They are **not** reproduction results.

## Results of the Last Recorded Build

The last recorded build and validation ran on 2026-12-04 (build at 20:41 CAT) on Python 3.14.6, NumPy 2.4.6 and pandas 3.0.3. Generation took 38 s; writing took 20 s for Home Credit, 142 s for transactions and 3 s for identity.

- **Structural checks: 102 of 102 passed.** Rebuilding gave byte-identical transaction and identity files, and the SHA-256 hashes matched across two separate builds.
- **Scores** (from the validator's own preprocessing, not from the study pipeline):

| Quantity | Synthetic | Paper target | Within ±0.005 |
| --- | ---: | ---: | :---: |
| HC XGBoost ROC-AUC | 0.7594 | 0.7607 | yes |
| HC LightGBM ROC-AUC | 0.7599 | 0.7606 | yes |
| HC LightGBM AP | 0.2556 | 0.2522 | yes |
| HC logistic regression ROC-AUC | 0.7456 | 0.7487 | yes |
| HC encoded width $p$ | 250 | 200–260 | yes |
| HC SHAP top-5 / top-20 overlap with Fig. 9 | 4/5, 16/20 | ≥ 4/5, ≥ 12/20 | yes |
| IEEE logistic regression ROC-AUC | 0.8636 | 0.8596 | yes |
| IEEE XGBoost PR-AUC (AP) | 0.7079 | 0.6962 | no (+0.012) |
| IEEE LightGBM ROC-AUC | 0.9542 | 0.9486 | no (+0.006) |
| IEEE encoded width $p$ | 588 | 400–650 | yes |

- **Target checks missed: 5 of 12.** Three miss by design: `TransactionID` non-contiguity, which cannot be satisfied (departure 1), and the two $U$-band diagnostics (departures 4 and 5). The other two are the IEEE scores above, which sit just outside tolerance; calibration was stopped there on purpose (departure 10).
- **SHAP ranking.** The synthetic top 5 is `EXT_SOURCE_2`, `EXT_SOURCE_3`, `AMT_GOODS_PRICE`, `AMT_CREDIT`, `DAYS_BIRTH`, against the paper's `EXT_SOURCE_3`, `EXT_SOURCE_2`, `AMT_GOODS_PRICE`, `AMT_CREDIT`, `EXT_SOURCE_1`. The overlap uses path-dependent TreeSHAP on 20,000 test rows; Task 31 uses interventional TreeSHAP with a 1,000-row background, so its ranking can differ slightly. Rank 4 (`AMT_CREDIT`, 0.162) is ahead of rank 5 (`DAYS_BIRTH`, 0.152) by only a small margin.

## Known Departures and Specification Conflicts

The list has four parts:

- items 1 to 9 are the original nine `spec_resolutions` that the build writes into the manifest, reworded;
- item 10 was documented with the 2026-12-04 build and is not in `spec_resolutions`;
- items 11 to 14 were documented on 2026-12-05, first in the recorded manifest's hand-added `amendments` entry and then as four more entries of `SPEC_RESOLUTIONS`, which every new build writes (no data changed);
- items 15 to 20 were found when the code was re-read for this README. Item 15 is also stated in the "Minor generator limitations" resolution; items 16 to 20 are not recorded in the manifest.

None of them affects the structural checks.

**Specification resolutions (in the manifest).**

1. **`TransactionID` cannot be non-contiguous.** Task 4 Step 1 wants IDs that are unique, inside [2,987,000, 3,577,539] and non-contiguous. That closed range holds exactly 590,540 integers, which is the row count, so a unique key of that length inside it is necessarily contiguous. The check will fail on the real file as well.
2. **`DeviceType` missingness.** The specification gives 83.5% in the joined frame and about 65% within the identity table; the two cannot both hold. The joined figure was kept, which means 32.45% within the table.
3. **"Badly empty" (> 93%) columns** are read as joined-frame missingness; identity columns are generated at within-table rates.
4. **Home Credit mean $U$ is 0.248**, just under the [0.25, 0.30] band. This follows from the exact missing totals. Per `AGENTS.md` §4.3 it is logged, not halted on.
5. **IEEE-CIS mean $U$ is 0.469**, under the [0.55, 0.70] band. The per-column missing shares are matched exactly, and they compose to 0.469 over the 432 predictive columns, so the band is inconsistent with the specification's own per-column rates.
6. **Specification strings were used where they differ from the Kaggle file:** `card4` `amex` (the file reads `american express`) and `card6` `deferred debit` (the file reads `debit or credit`).
7. **`M1`–`M3` are 0% missing**, as the specification states.
8. **`id_07` and `id_08` are float64**, completing the 23/17/1 dtype partition.
9. **`id_35`–`id_38` have no nulls** and the levels {T, F}.

**Documented with the 2026-12-04 build (not in `spec_resolutions`).**

10. **Two IEEE scores sit slightly above target** (XGBoost AP +0.012, LightGBM ROC-AUC +0.006). Tuning stopped there on purpose.

**Added to `spec_resolutions` on 2026-12-05 (no data changed).**

11. **Home Credit label weights are not in Figure 9 order.** The label's drivers include the 20 Figure 9 features, but their weights are not ranked like Figure 9. (The module docstring used to claim the same order of importance; it now states this departure.) Goods price and credit (±2.20) dominate, and `annuity_ratio` has weight 0, so `AMT_ANNUITY` enters only through a squared ratio term. The realised SHAP order starts with `EXT_SOURCE_2`, not `EXT_SOURCE_3`; it is recorded in the manifest under `learnability`.
12. **`M4` is written as T/F.** In the Kaggle file `M4` takes the levels M0, M1 and M2. The validator allows those levels, but the generator never writes them.
13. **M-block missingness leans onto W rows.** The shares are exact, but the mask score is $-1\cdot\mathrm{nonW}+N(0,1)$, so W rows go missing first. This may be the reverse of the source pattern; it was not calibrated against it.
14. **Minor limitations:**
    - Only `id_02` among the numeric identity fields carries a fraud signal.
    - `TransactionDT` carries no signal, so there is no drift over time.
    - Coverage repair rewrites a few rows, which slightly breaks per-user consistency.
    - Only the final signal scales (0.50 and 1.45) are recorded, not the search that chose them.

**Found on re-reading the code for this README (15 is also in `spec_resolutions`; 16–20 are not in the manifest).**

15. **Byte-identical rebuilds are guaranteed only on the same library versions** (see [Reproducibility](#reproducibility)).
16. **Ring device fingerprints can contradict `DeviceType`.** Ring members' identity rows get an Android device, OS and browser, but `DeviceType` still follows the user's device family. In the re-run, 807 identity rows had the ring browser `chrome generic for android` with `DeviceType` = desktop.
17. **`D3` is 0, not null, on each user's first transaction**, before its exact mask is applied; 43.9% of non-null `D3` values were 0 in the re-run.
18. **The `EXT_SOURCE` marginals are not exactly Beta**, because the arguments of $\Phi$ have variance below 1 (§2.8).
19. **The learnability encoder is simpler than the pre-registered one.** The pre-registered rule is one-hot encoding for at most 100 levels and frequency encoding above that. The code frequency-encodes only an explicit list of IEEE-CIS columns and one-hot encodes every other text column, whatever its number of levels. (The module docstring used to describe the pre-registered rule; it now describes what the code does.)
20. **`id_27` has no fraud tilt**, although it is generated by the same tilted-choice helper as the other categorical id fields.

## Folder Contents and Key Callables

```text
synthetic_data_generation_scripts/
├── README.md                         # this file (data generation only)
├── data.txt                          # one-byte placeholder created with the folder; not used
├── requirements.txt                  # pinned packages of the verified environment (Python 3.13.18)
├── tfd_synthetic_common.py           # seeded streams, exact-count helpers, label model, atomic CSV writer   (19,191 bytes)
├── tfd_synthetic_home_credit.py      # application_train.csv generator                                     (47,932 bytes)
├── tfd_synthetic_ieee.py             # train_transaction.csv and train_identity.csv generator               (65,022 bytes)
├── tfd_synthetic_learnability.py     # calibration aid: LR / XGBoost / LightGBM baselines, width p, TreeSHAP (14,544 bytes)
├── build_synthetic_inputs.py         # generates, writes and hashes the files; writes the manifest           (13,711 bytes)
└── validate_synthetic_inputs.py      # re-reads the files as the study does and checks them                  (27,993 bytes)
```

| Callable | Signature | Returns |
| --- | --- | --- |
| `tfd_synthetic_home_credit.generate_home_credit` | `(signal_scale: float = 0.50)` | `(frame, info)`: the 307,511 × 122 frame and diagnostics (`signal_scale`, `latent_logit_sd`, `n_float64`, `n_int64_numeric`) |
| `tfd_synthetic_ieee.generate_ieee` | `(signal_scale: float = 1.45)` | `(tx, ident, info)`: the 590,540 × 394 and 144,233 × 41 frames and diagnostics (`signal_scale`, `latent_logit_sd`, the fraud rates with and without identity) |
| `build_synthetic_inputs.build` | `(out_dir: Path)` | The manifest dictionary; writes the three CSVs and `SYNTHETIC_MANIFEST.json` into `out_dir` |
| `validate_synthetic_inputs.main` | command line: `[--dir DIR] [--learnability]` | Exit code 0 or 1; writes `validation_report.json` and updates the manifest |
| `tfd_synthetic_learnability.evaluate` | `(frame, label, drop, high_card, seed=42, subsample=None, fit_lr=True, fit_lgbm=False, shap_rows=0)` | A dictionary with `p`, `xgb_roc_auc`, `xgb_ap`, `xgb_best_iteration` and, as requested, `lr_*`, `lgbm_*` and `shap_top_20` |

The scripts import one another by module name, so they must stay together in one folder. Running a script by its path works from any working directory, because Python puts the script's own folder on the import path.

## Prerequisites

- **Python 3.13 or 3.14.** The last recorded build used Python 3.14.6. The re-run for this README, and the pins in `requirements.txt`, use Python 3.13.18.
- **`requirements.txt`.** This folder's `requirements.txt` pins every package, direct and transitive, at the version installed in the verified 2026-12-05 environment. Installing it into a fresh Python 3.13.18 environment on Linux reproduced that environment exactly (`pip freeze` matched), and a build with it wrote three CSVs whose SHA-256 hashes match the re-run's.
- **To build and to validate structurally:** `numpy`, `pandas` (with `python-dateutil` and `tzdata`) and `scipy`. Pinned: NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1. The recorded build used NumPy 2.4.6 and pandas 3.0.3 (its manifest does not record the SciPy version).
- **For `--learnability` only:** `scikit-learn`, `xgboost` and `lightgbm`, plus their dependencies `joblib`, `cloudpickle`, `threadpoolctl` and `narwhals`. They are imported only by `tfd_synthetic_learnability.py`, which the validator loads only when `--learnability` is given. Pinned: scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0. The recorded build did not note their versions. On Linux, pip also installs the `nvidia-nccl-cu13` wheel that XGBoost declares; it is not used on CPU and is not pinned.
- **Memory.** The validator holds the three tables read from disk, their join and a second, regenerated copy of every table at the same time. In the re-run for this README, the structural validation peaked at about 6.7 GB resident memory (6,659 MB). The `--learnability` run's peak was not measured separately, but it finished on a machine with 15 GB of RAM. A machine with 16 GB is enough.
- **Disk.** About 874 MB for the three CSVs, plus the same again briefly while each `.tmp` file is replaced.
- **Time.** On a desktop, generation takes under a minute and writing about three minutes. The structural validation takes a few minutes more; `--learnability` adds the cost of fitting the models on both datasets.

## Installation

1. **Clone the repository:**
   ```sh
   git clone https://github.com/chirindaopensource/multi_agent_framework_for_credit_risk_fraud_detection_and_secure_payment_decisions.git
   cd multi_agent_framework_for_credit_risk_fraud_detection_and_secure_payment_decisions
   ```

2. **Create and activate a virtual environment:**
   ```sh
   python -m venv .venv
   source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
   ```

3. **Install the pinned packages** (recommended; required for byte-identical files):
   ```sh
   python -m pip install -r synthetic_data_generation_scripts/requirements.txt
   ```

   This installs the learnability packages too. To build and validate structurally only, you can instead install the three core packages at their pinned versions:
   ```sh
   python -m pip install numpy==2.5.5 pandas==3.1.2 scipy==1.18.1
   ```

   Other versions also run, but they may produce files with different bytes (see [Reproducibility](#reproducibility)).

4. **Optionally, install the code-quality tools** used to check the scripts (listed, commented out, at the end of `requirements.txt`):
   ```sh
   python -m pip install pycodestyle==2.15.0 pydocstyle==6.3.0 mypy==2.4.1 pandas-stubs==3.1.2.261202
   ```

## Usage

## **Usage Example**

Here is the step-by-step guide to generating, validating and loading the synthetic inputs for the TFD reproduction of "*Trusted financial data for agentic commerce*" (Ogunsusi, Mezue, Ogunsusi and Phillips, 2026).

**Assumptions.**

1. **Working directory.** Commands are run from the repository root. Step 5 also runs from there, because it imports the generator modules from `synthetic_data_generation_scripts/`.
2. **Output outside the repository.** The build writes into `synthetic_data_generation_scripts/synthetic_csv/` by default. These files are too large to commit, and the project's Draft-1 Agentic Harness Console treats any file created inside the project during an acceptance run as a blocking side effect. The steps below therefore pass `--out` to write into `../tfd_synthetic_inputs/synthetic_csv`, a sibling of the clone. The pipeline does not see these files unless it is pointed at them explicitly.
3. **Fixture discipline.** Every result computed from these files is a fixture result. Step 4 shows a guard that refuses to proceed unless the manifest says `"SYNTHETIC": true`, so that a fixture is never mistaken for the Kaggle data.

### **Step 1: Build the Fixtures**

```sh
python synthetic_data_generation_scripts/build_synthetic_inputs.py --out ../tfd_synthetic_inputs/synthetic_csv
```

On Windows PowerShell:

```powershell
python synthetic_data_generation_scripts\build_synthetic_inputs.py --out ..\tfd_synthetic_inputs\synthetic_csv
```

The script logs the generation time, each file's size as it is written, and finally each file's SHA-256. It creates the output folder if needed.

### **Step 2: Validate the Fixtures**

Structural validation only (100 hard checks):

```sh
python synthetic_data_generation_scripts/validate_synthetic_inputs.py --dir ../tfd_synthetic_inputs/synthetic_csv
```

With the learnability check (102 hard checks plus the score, width and SHAP diagnostics; needs scikit-learn, XGBoost and LightGBM):

```sh
python synthetic_data_generation_scripts/validate_synthetic_inputs.py --dir ../tfd_synthetic_inputs/synthetic_csv --learnability
```

Each check is logged as `PASS` or `FAIL` with its expected and observed values. The last line is the summary, and the exit code is 0 only if every hard check passed. Expect the target misses listed in [Results of the Last Recorded Build](#results-of-the-last-recorded-build); they are diagnostics, not failures.

### **Step 3: Load the Fixtures as the Study Will**

The reader settings below are those of the study's Task 3, which the validator also uses. They matter: with pandas' default `NaN` handling, the `M1`–`M9` not-applicable token would be silently turned into a null.

```python
# Import the path type for the fixture directory.
from pathlib import Path

# Import pandas to read the CSV fixtures.
import pandas as pd

# Point at the directory that build_synthetic_inputs.py wrote in Step 1.
FIXTURE_DIR: Path = Path("../tfd_synthetic_inputs/synthetic_csv").resolve()


def read_fixtures(directory: Path) -> dict[str, pd.DataFrame]:
    """
    Read the three synthetic tables with the study's Task 3 settings.

    Parameters
    ----------
    directory : pathlib.Path
        Folder holding ``application_train.csv``, ``train_transaction.csv``
        and ``train_identity.csv``.

    Returns
    -------
    dict of str to pandas.DataFrame
        Keys ``hc_raw``, ``ieee_tx_raw`` and ``ieee_id_raw``.

    Raises
    ------
    FileNotFoundError
        If a file is missing.
    """
    # Read Home Credit: strip the BOM and treat only '', 'NA' and 'NaN' as null.
    hc_raw = pd.read_csv(directory / "application_train.csv",
                         encoding="utf-8-sig", na_values=["", "NA", "NaN"],
                         keep_default_na=False, low_memory=False)
    # Read the transactions: the literal 'NaN' token stays a string.
    ieee_tx_raw = pd.read_csv(directory / "train_transaction.csv",
                              keep_default_na=False, na_values=["", "NA"],
                              low_memory=False)
    # Read the identity table with pandas defaults.
    ieee_id_raw = pd.read_csv(directory / "train_identity.csv",
                              low_memory=False)
    # Return the three frames under the study's names.
    return {"hc_raw": hc_raw, "ieee_tx_raw": ieee_tx_raw,
            "ieee_id_raw": ieee_id_raw}


# Read the three tables.
frames = read_fixtures(FIXTURE_DIR)
# Unpack the Home Credit table.
hc_raw = frames["hc_raw"]
# Unpack the transaction table.
ieee_tx_raw = frames["ieee_tx_raw"]
# Unpack the identity table.
ieee_id_raw = frames["ieee_id_raw"]

# Check the Home Credit shape that Task 3 Step 1 asserts.
assert hc_raw.shape == (307_511, 122)
# Check the exact number of defaults.
assert int(hc_raw["TARGET"].sum()) == 24_825
# Check the DAYS_EMPLOYED sentinel count that Task 5 Step 1 verifies.
assert int((hc_raw["DAYS_EMPLOYED"] == 365_243).sum()) == 55_374
# Check the total number of missing Home Credit cells.
assert int(hc_raw.isna().sum().sum()) == 9_152_465

# Check the transaction shape that Task 3 Step 2 asserts.
assert ieee_tx_raw.shape == (590_540, 394)
# Check the exact number of frauds.
assert int(ieee_tx_raw["isFraud"].sum()) == 20_663
# Check that M4 holds the literal token rather than a genuine null.
assert int(ieee_tx_raw["M4"].isna().sum()) == 0
# Count the literal 'NaN' tokens in M4: round(0.773 x 590,540) = 456,487.
assert int((ieee_tx_raw["M4"] == "NaN").sum()) == 456_487

# Check the identity shape that Task 3 Step 3 asserts.
assert ieee_id_raw.shape == (144_233, 41)
# Compute the identity coverage kappa.
kappa = ieee_id_raw["TransactionID"].nunique() / ieee_tx_raw["TransactionID"].nunique()
# Check it against the specified 0.24425.
assert abs(kappa - 0.24425) < 1e-4

# Left-join the identity table onto the transactions, one row per key.
merged = ieee_tx_raw.merge(ieee_id_raw, on="TransactionID", how="left",
                           validate="one_to_one")
# Check the 434-column joined width.
assert merged.shape == (590_540, 434)
# Print the joined DeviceType missing share (0.835 by construction).
print(f"DeviceType missing in the join: {merged['DeviceType'].isna().mean():.4f}")
```

### **Step 4: Read the Manifest and Guard Against Misuse**

```python
# Import json to read the manifest.
import json
# Import the typing name used in the signature.
from typing import Any


def load_fixture_manifest(directory: Path) -> dict[str, Any]:
    """
    Load the manifest and refuse to continue unless it marks synthetic data.

    Parameters
    ----------
    directory : pathlib.Path
        Folder holding ``SYNTHETIC_MANIFEST.json``.

    Returns
    -------
    dict
        The parsed manifest.

    Raises
    ------
    RuntimeError
        If the manifest does not carry ``"SYNTHETIC": true``.
    """
    # Open the manifest written by the build and updated by the validator.
    with open(directory / "SYNTHETIC_MANIFEST.json", encoding="utf-8") as handle:
        # Parse it.
        manifest = json.load(handle)
    # Refuse anything that is not explicitly marked as a synthetic fixture.
    if manifest.get("SYNTHETIC") is not True:
        # Name the folder in the error.
        raise RuntimeError(f"{directory} is not a synthetic fixture set")
    # Return the manifest.
    return manifest


# Load and check the manifest.
manifest = load_fixture_manifest(FIXTURE_DIR)
# Print the tag that must accompany every result computed from these files.
print(manifest["tag"])
# Print the signal scales: {'home_credit': 0.5, 'ieee_cis': 1.45}.
print(manifest["signal_scale"])
# Print each file's size and file hash.
for name, record in manifest["files"].items():
    # One line per file.
    print(f"{name}: {record['bytes']:,} bytes, sha256 {record['sha256'][:16]}...")
# Print the validator's summary, present once Step 2 has run.
print(manifest.get("validation"))
# Print each recorded specification resolution.
for item in manifest["spec_resolutions"]:
    # One line per resolution.
    print(f"- {item['item']}: {item['resolution']}")
```

### **Step 5: Generate in Memory, Without Writing Files**

The generators can be called directly, for example inside a test, without touching the disk. This step also shows the stream separation of §1.0: a different signal scale changes the labels and nothing else.

```python
# Import sys to extend the import path.
import sys

# Make the generator modules importable from the repository root.
sys.path.insert(0, str(Path("synthetic_data_generation_scripts").resolve()))

# Import the Home Credit generator.
import tfd_synthetic_home_credit as hc

# Generate the calibrated table (about 6 to 10 seconds).
hc_a, info_a = hc.generate_home_credit(hc.DEFAULT_SIGNAL_SCALE)
# Generate it again with half the signal.
hc_b, info_b = hc.generate_home_credit(0.25)
# List every column except the label.
features = [c for c in hc_a.columns if c != "TARGET"]
# Confirm that the features are identical: they come from stream (0, 0).
assert hc_a[features].equals(hc_b[features])
# Confirm that both label sets keep the exact positive count.
assert int(hc_a["TARGET"].sum()) == int(hc_b["TARGET"].sum()) == 24_825
# Report how many labels changed (9,388 in the re-run for this README).
print(int((hc_a["TARGET"] != hc_b["TARGET"]).sum()))
# Report the scaled latent-logit standard deviations (1.033 and 0.516).
print(info_a["latent_logit_sd"], info_b["latent_logit_sd"])
```

`tfd_synthetic_ieee.generate_ieee()` is called the same way and returns `(tx, ident, info)`. It needs several gigabytes of memory, because the transaction frame alone holds 590,540 × 394 values.

### **Step 6 (optional): Re-measure the Learnability Scores**

`evaluate` fits the calibration baselines on any frame that has the study's columns. It needs scikit-learn, XGBoost and LightGBM. On the full tables it fits up to 2,000 boosting rounds per model, so it takes a while; `subsample` gives a quick, stratified look.

```python
# Import the calibration aid.
from tfd_synthetic_learnability import evaluate

# Fit the three Home Credit baselines on a 60,000-row stratified subsample.
scores = evaluate(hc_raw, "TARGET", ["SK_ID_CURR", "TARGET"], [],
                  subsample=60_000, fit_lgbm=True)
# Print the encoded width and the test scores (fixture results, not reproduction results).
print({k: round(v, 4) for k, v in scores.items() if isinstance(v, float)})
```

In the re-run for this README the call took about 10 seconds and gave $p=247$ and an XGBoost ROC-AUC of 0.749: on a subsample the scores are noisier and usually a little lower than the full-table values reported above. LightGBM 4.7 warns that the `eval_set` argument is deprecated; the warning is harmless.

### **Summary of the Execution Flow**

1. `build_synthetic_inputs.py` generates the three tables in memory from seed 42, writes them atomically with the study's encodings, hashes both the files and the frames, and writes the manifest.
2. `validate_synthetic_inputs.py` re-reads the files as Task 3 will, runs the structural checks, regenerates the tables to prove determinism and, with `--learnability`, measures the calibration scores.
3. The pipeline under development reads the files with the Task 3 settings, from a folder it is explicitly pointed at, and tags every result as a fixture result.

## Output Structure

```text
<out>/                               # default: synthetic_data_generation_scripts/synthetic_csv/
├── application_train.csv            # 307,511 × 122, UTF-8 with BOM, nulls empty                       (~160 MB)
├── train_transaction.csv            # 590,540 × 394, UTF-8, numeric nulls empty, object nulls 'NaN'     (~690 MB)
├── train_identity.csv               # 144,233 × 41, UTF-8, nulls empty                                  (~23.5 MB)
├── SYNTHETIC_MANIFEST.json          # provenance, hashes, spec resolutions; validation and learnability once validated
└── validation_report.json           # every check: name, expected, observed, passed, kind (written by the validator)
```

During a write, each file first exists as `<name>.tmp`; a crash leaves the `.tmp` file and never a truncated CSV under the final name.

## Customization

| What to change | Where | Effect |
| --- | --- | --- |
| Output folder | `--out` (build), `--dir` (validator) | Nothing else changes |
| Signal strength | `DEFAULT_SIGNAL_SCALE` in either generator, or the `signal_scale` argument | Labels only; the manifest records the scale, and the validator regenerates with the manifest's scales |
| Master seed | `MASTER_SEED` in `tfd_synthetic_common.py` | Every value changes; record the new seed and rebuild the manifest |
| Logit weights | `LOGIT_WEIGHTS` in either generator | Labels only, as for the signal scale |
| Counts, missing shares, levels | The constants at the top of each generator | Must stay equal to the specification; the validator checks most of them against its own expectations |

**Cautions:**

- **Targets are not knobs.** The paper's scores are comparison values. Do not tune the generators to hit a reproduction target and then present the result as evidence about the study.
- **Changed generators are variants.** A table built with a changed seed, scale, weight or count is a different fixture. Record the change, rebuild the manifest, and say so wherever the fixture is used.
- **Keep the encodings.** The BOM, the `NaN` token and the empty-field nulls are part of what the fixtures test. Do not change `write_csv_atomic` or the `object_na_rep` mapping without changing the study's reader in step.

## Reproducibility

- **Determinism.** Every random draw comes from a named stream of seed 42 (§1.0). The validator regenerates both datasets in memory and compares their frame hashes with the manifest, which tests determinism without depending on CSV formatting.
- **Documentation pass, behaviour unchanged.** The type hints, docstrings and comments added on 2026-12-05 did not change what the scripts compute. Their parsed code, with docstrings and annotations removed, is identical to the previous version, except that four `lambda` expressions became nested functions (one in `sha256_file`, three in the validator's `main`) so that they could carry hints and docstrings. The rebuilt CSVs have the same SHA-256 hashes as before the pass, and the validator again passed 102 of 102 hard checks with `--learnability`, with the same scores as the re-run below.
- **Byte identity across environments is not guaranteed.** The file and frame hashes are stable on the same Python, NumPy, pandas and SciPy versions. Other versions can change a random-number algorithm, a floating-point routine or the CSV float formatting.
- **Independent re-run for this README.** On 2026-12-05 the build and the structural validator were re-run on Linux with Python 3.13.18, NumPy 2.5.5, pandas 3.1.2 and SciPy 1.18.1. The validator passed all 100 structural checks in 46.6 s, and its only target misses were the three expected by design (departures 1, 4 and 5). Generation took 28.1 s and writing 12.7 s, 82.4 s and 1.7 s on four CPU cores. Every exact count in this README was reproduced, as were the recorded diagnostics: the latent-logit standard deviations 1.033 and 2.257, the fraud rates 5.56% with identity and 2.83% without, and the mean $U$ of 0.248 and 0.469. The file sizes quoted above come from this re-run. The recorded hashes from 2026-12-04 were not available for comparison, so byte identity with that build was not tested.
- **Independent `--learnability` re-run.** The same output was then validated with `--learnability` (scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0, four cores). It passed 102 of 102 hard checks in 177.7 s and missed the same 5 of 12 target checks as the recorded build. The encoded widths were the same ($p$ = 250 and 588), and so were the HC LightGBM ROC-AUC and AP, the HC logistic ROC-AUC, the IEEE logistic ROC-AUC and the IEEE LightGBM ROC-AUC (0.7599, 0.2556, 0.7456, 0.8636, 0.9542). Three results differed slightly: HC XGBoost ROC-AUC 0.7599 (recorded 0.7594), IEEE XGBoost AP 0.7069 (recorded 0.7079) and the HC SHAP top-20 overlap 17/20 (recorded 16/20). The top-5 overlap was again 4/5. The input CSVs and the split seeds were the same, so these small differences come from the different model-library and Python versions. They are consistent with departure 15, which notes that results are bit-for-bit reproducible only on the same library versions.

## Contributing

Contributions are welcome. Please follow the conventions of the scripts:

- **Style.** Follow PEP 8. Give every function and method, nested ones included, full PEP 484 type hints (use the array aliases `FloatArray`, `IntArray`, `BoolArray`, `ObjectArray` and `AnyArray` from `tfd_synthetic_common.py`) and a NumPy-style docstring. Use a nested `def` rather than a `lambda`, so that it too can carry hints and a docstring. Put a comment above every statement. Before committing, check that these report nothing:

  ```bash
  pycodestyle *.py
  ```

  ```bash
  pydocstyle --convention=numpy *.py
  ```

  ```bash
  mypy --ignore-missing-imports *.py
  ```
- **Exactness.** Any new column or count must be exact by construction, through `top_k`, `allocate_by_score`, `largest_remainder` or `exact_shuffle`, and must be checked by the validator.
- **Streams.** Draw new feature randomness from the feature stream of its dataset, and never from a label stream, so that the signal scale keeps changing labels only. Add a new sub-stream rather than reordering existing draws, because reordering changes every later value and every hash.
- **Record departures.** Add every specification conflict to `SPEC_RESOLUTIONS` in `build_synthetic_inputs.py` and to this README.
- **Honesty.** Never present fixture output as a reproduction, never edit a target to make a check pass, and never commit the generated files.

## Recommended Extensions

1. **Record the calibration search.** Store the grid of signal scales tried and the scores at each, so that the choice of 0.50 and 1.45 can be audited.
2. **Record the full environment.** Add the SciPy, scikit-learn, XGBoost and LightGBM versions to the manifest, and pin them in a `requirements.txt`.
3. **Fix the recorded inconsistencies.** Make ring rows' `DeviceType` mobile (departure 16), write the `M0`–`M2` levels of `M4` (departure 12), and reconsider the direction of the M-block missingness (departure 13).
4. **Add drift.** Let `TransactionDT` carry signal, so that time-based splits and drift checks can be exercised.
5. **Spread the identity signal.** Give a few numeric identity fields besides `id_02` a weak fraud tilt.
6. **Distribute the data reproducibly.** If pre-built fixtures are wanted, publish them as a compressed release asset with their manifest and hashes, rather than in the repository tree.

## License

This project is licensed under the MIT License. Copyright © 2026 Craig Chirinda (Open Source Projects). See the `LICENSE` file at the repository root for details.

The generated tables contain no Kaggle data. Their schemas, column names and the counts they reproduce describe the Home Credit Default Risk and IEEE-CIS Fraud Detection datasets, which remain subject to their own competition rules.

## Citation

If you use these generators or the methodology, please cite the article:

```bibtex
@article{ogunsusi2026trusted,
  title   = {Trusted financial data for agentic commerce: A multi-agent framework for credit risk, fraud detection, and secure payment decisions},
  author  = {Ogunsusi, Kayode Lateef and Mezue, Mary Nwaife and Ogunsusi, Kazeem Busayo and Phillips, Adeniyi Paul},
  journal = {World Journal of Advanced Research and Reviews},
  volume  = {31},
  number  = {01},
  pages   = {1317--1331},
  year    = {2026},
  doi     = {10.30574/wjarr.2026.31.1.1935},
  eprint  = {2611.18651},
  archivePrefix = {arXiv},
  primaryClass  = {q-fin.RM}
}
```

For the implementation itself:

> Chirinda, C. (2026). *Trusted Financial Data for Agentic Commerce: An Independent Implementation*. GitHub repository. https://github.com/chirindaopensource/multi_agent_framework_for_credit_risk_fraud_detection_and_secure_payment_decisions

## Acknowledgments

- **The paper's authors.** Kayode Lateef Ogunsusi, Mary Nwaife Mezue, Kazeem Busayo Ogunsusi and Adeniyi Paul Phillips, for the study whose inputs these scripts imitate.
- **The dataset providers.** Home Credit Group, for the Home Credit Default Risk competition data, and Vesta Corporation with the IEEE Computational Intelligence Society, for the IEEE-CIS Fraud Detection competition data. Neither dataset is redistributed here.
- **The open-source developers.** NumPy, pandas, SciPy, scikit-learn, XGBoost and LightGBM.

---

*This README documents the scripts in `synthetic_data_generation_scripts/` only. Every statement about the generators was checked against their source code.*
