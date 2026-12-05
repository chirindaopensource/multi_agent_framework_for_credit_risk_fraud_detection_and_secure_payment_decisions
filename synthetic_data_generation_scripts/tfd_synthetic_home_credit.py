"""
Synthetic replica of the Home Credit ``application_train.csv`` table.

The generator reproduces the canonical 122-column schema in canonical
order, the 72 numeric / 16 object / 32 binary-flag dtype partition, the
exact class balance (24,825 positives of 307,511), the 55,374-row
``DAYS_EMPLOYED == 365243`` sentinel, and the canonical per-column
missing counts (which together give 9,152,465 missing cells). Labels
come from a latent logistic model built on the features of the paper's
Figure 9 SHAP ranking. The weights do NOT follow the Figure 9 order:
goods price and credit (+/-2.20) dominate, and AMT_ANNUITY enters only
through a squared annuity/credit term (its linear weight is 0). The
realised SHAP ranking is recorded in SYNTHETIC_MANIFEST.json
(learnability.home_credit.shap_top_20).

Every value is synthetic. Nothing here is drawn from, or is a copy of,
the Kaggle file.
"""

# Postpone evaluation of annotations (no run-time cost for the hints).
from __future__ import annotations

# Generic typing constructs used in the constants and signatures.
from typing import Any, Dict, List, Tuple

# NumPy supplies the random draws and all vectorised arithmetic.
import numpy as np
# pandas assembles the final frame.
import pandas as pd
# SciPy supplies the normal CDF and Beta quantile functions.
from scipy import stats

# Exact-count helpers, the seeded streams and the array type aliases.
from tfd_synthetic_common import (
    STREAM_HOME_CREDIT, AnyArray, allocate_by_score, child_rng,
    exact_shuffle, largest_remainder, logistic_labels, round_half,
    standardise, top_k)

# --------------------------------------------------------------------------
# Specification constants (study_revised_inputs, inputs i and 0X02)
# --------------------------------------------------------------------------
# Number of applicant rows.
N_ROWS: int = 307_511
# Exact number of rows with TARGET == 1.
N_POS: int = 24_825
# Exact number of rows whose DAYS_EMPLOYED holds the sentinel.
N_SENTINEL: int = 55_374
# The DAYS_EMPLOYED sentinel value (pensioners and the unemployed).
SENTINEL_VALUE: int = 365_243

# The 14 building statistics, each published as _AVG, _MODE and _MEDI.
BUILDING_STATS: Tuple[str, ...] = (
    "APARTMENTS", "BASEMENTAREA", "YEARS_BEGINEXPLUATATION", "YEARS_BUILD",
    "COMMONAREA", "ELEVATORS", "ENTRANCES", "FLOORSMAX", "FLOORSMIN",
    "LANDAREA", "LIVINGAPARTMENTS", "LIVINGAREA", "NONLIVINGAPARTMENTS",
    "NONLIVINGAREA")

# Canonical order of all 122 columns (study_inputs 0X11).
COLUMNS: List[str] = (
    ["SK_ID_CURR", "TARGET", "NAME_CONTRACT_TYPE", "CODE_GENDER",
     "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "CNT_CHILDREN", "AMT_INCOME_TOTAL",
     "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE", "NAME_TYPE_SUITE",
     "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS",
     "NAME_HOUSING_TYPE", "REGION_POPULATION_RELATIVE", "DAYS_BIRTH",
     "DAYS_EMPLOYED", "DAYS_REGISTRATION", "DAYS_ID_PUBLISH", "OWN_CAR_AGE",
     "FLAG_MOBIL", "FLAG_EMP_PHONE", "FLAG_WORK_PHONE", "FLAG_CONT_MOBILE",
     "FLAG_PHONE", "FLAG_EMAIL", "OCCUPATION_TYPE", "CNT_FAM_MEMBERS",
     "REGION_RATING_CLIENT", "REGION_RATING_CLIENT_W_CITY",
     "WEEKDAY_APPR_PROCESS_START", "HOUR_APPR_PROCESS_START",
     "REG_REGION_NOT_LIVE_REGION", "REG_REGION_NOT_WORK_REGION",
     "LIVE_REGION_NOT_WORK_REGION", "REG_CITY_NOT_LIVE_CITY",
     "REG_CITY_NOT_WORK_CITY", "LIVE_CITY_NOT_WORK_CITY",
     "ORGANIZATION_TYPE", "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
    + [f"{s}_AVG" for s in BUILDING_STATS]
    + [f"{s}_MODE" for s in BUILDING_STATS]
    + [f"{s}_MEDI" for s in BUILDING_STATS]
    + ["FONDKAPREMONT_MODE", "HOUSETYPE_MODE", "TOTALAREA_MODE",
       "WALLSMATERIAL_MODE", "EMERGENCYSTATE_MODE",
       "OBS_30_CNT_SOCIAL_CIRCLE", "DEF_30_CNT_SOCIAL_CIRCLE",
       "OBS_60_CNT_SOCIAL_CIRCLE", "DEF_60_CNT_SOCIAL_CIRCLE",
       "DAYS_LAST_PHONE_CHANGE"]
    + [f"FLAG_DOCUMENT_{k}" for k in range(2, 22)]
    + ["AMT_REQ_CREDIT_BUREAU_HOUR", "AMT_REQ_CREDIT_BUREAU_DAY",
       "AMT_REQ_CREDIT_BUREAU_WEEK", "AMT_REQ_CREDIT_BUREAU_MON",
       "AMT_REQ_CREDIT_BUREAU_QRT", "AMT_REQ_CREDIT_BUREAU_YEAR"])

# The 16 text (object-dtype) columns.
OBJECT_COLUMNS: List[str] = [
    "NAME_CONTRACT_TYPE", "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY",
    "NAME_TYPE_SUITE", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE",
    "WEEKDAY_APPR_PROCESS_START", "ORGANIZATION_TYPE", "FONDKAPREMONT_MODE",
    "HOUSETYPE_MODE", "WALLSMATERIAL_MODE", "EMERGENCYSTATE_MODE"]

# The 32 integer 0/1 flag columns (12 contact/address + 20 documents).
BINARY_FLAG_COLUMNS: List[str] = (
    ["FLAG_MOBIL", "FLAG_EMP_PHONE", "FLAG_WORK_PHONE", "FLAG_CONT_MOBILE",
     "FLAG_PHONE", "FLAG_EMAIL", "REG_REGION_NOT_LIVE_REGION",
     "REG_REGION_NOT_WORK_REGION", "LIVE_REGION_NOT_WORK_REGION",
     "REG_CITY_NOT_LIVE_CITY", "REG_CITY_NOT_WORK_CITY",
     "LIVE_CITY_NOT_WORK_CITY"]
    + [f"FLAG_DOCUMENT_{k}" for k in range(2, 22)])

# Numeric columns stored as int64 that are not flags, key or label.
INT_NUMERIC_COLUMNS: List[str] = [
    "CNT_CHILDREN", "DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_ID_PUBLISH",
    "REGION_RATING_CLIENT", "REGION_RATING_CLIENT_W_CITY",
    "HOUR_APPR_PROCESS_START"]

# Canonical category counts. Each block sums to 307,511 (asserted).
# Level keys are str, int (CNT_CHILDREN and the ratings) or None
# (the missing NAME_TYPE_SUITE rows).
COUNTS: Dict[str, Dict[Any, int]] = {
    "NAME_CONTRACT_TYPE": {"Cash loans": 278_232,
                           "Revolving loans": 29_279},
    "CODE_GENDER": {"F": 202_448, "M": 105_059, "XNA": 4},
    "FLAG_OWN_CAR": {"N": 202_924, "Y": 104_587},
    "FLAG_OWN_REALTY": {"Y": 213_312, "N": 94_199},
    "NAME_EDUCATION_TYPE": {
        "Academic degree": 164, "Higher education": 74_863,
        "Incomplete higher": 10_277,
        "Secondary / secondary special": 218_391,
        "Lower secondary": 3_816},
    "NAME_HOUSING_TYPE": {
        "House / apartment": 272_868, "With parents": 14_840,
        "Municipal apartment": 11_183, "Rented apartment": 4_881,
        "Office apartment": 2_617, "Co-op apartment": 1_122},
    "WEEKDAY_APPR_PROCESS_START": {
        "TUESDAY": 53_901, "WEDNESDAY": 51_934, "MONDAY": 50_714,
        "THURSDAY": 50_591, "FRIDAY": 50_338, "SATURDAY": 33_852,
        "SUNDAY": 16_181},
    "NAME_TYPE_SUITE": {
        "Unaccompanied": 248_526, "Family": 40_149,
        "Spouse, partner": 11_370, "Children": 3_267, "Other_B": 1_770,
        "Other_A": 866, "Group of people": 271, None: 1_292},
    "CNT_CHILDREN": {
        19: 2, 14: 3, 12: 2, 11: 1, 10: 2, 9: 2, 8: 2, 7: 7, 6: 21,
        5: 84, 4: 429, 3: 3_717, 2: 26_749, 1: 61_119, 0: 215_371},
    "REGION_RATING_CLIENT": {1: 32_197, 2: 226_984, 3: 48_330},
    "REGION_RATING_CLIENT_W_CITY": {1: 34_167, 2: 229_484, 3: 43_860},
}

# Occupation counts in descending skill order (211,120 non-null rows).
OCCUPATION_SKILL_ORDER: Dict[str, int] = {
    "Managers": 21_371, "IT staff": 526, "High skill tech staff": 11_380,
    "Accountants": 9_813, "HR staff": 563, "Core staff": 27_570,
    "Medicine staff": 8_537, "Realty agents": 751, "Secretaries": 1_305,
    "Sales staff": 32_102, "Private service staff": 2_652,
    "Security staff": 6_721, "Drivers": 18_603, "Cooking staff": 5_946,
    "Waiters/barmen staff": 1_348, "Laborers": 55_186,
    "Cleaning staff": 4_653, "Low-skill Laborers": 2_093}
# Exact number of rows with a missing OCCUPATION_TYPE.
N_OCCUPATION_MISSING: int = 96_391

# 57 employer types (XNA is reserved for the sentinel rows) and weights.
ORGANIZATION_WEIGHTS: Dict[str, int] = {
    "Business Entity Type 3": 67_992, "Self-employed": 38_412,
    "Other": 16_683, "Medicine": 11_193, "Business Entity Type 2": 10_553,
    "Government": 10_404, "School": 8_893, "Trade: type 7": 7_831,
    "Kindergarten": 6_880, "Construction": 6_721,
    "Business Entity Type 1": 5_984, "Transport: type 4": 5_398,
    "Trade: type 3": 3_492, "Industry: type 9": 3_368,
    "Industry: type 3": 3_278, "Security": 3_247, "Housing": 2_958,
    "Industry: type 11": 2_704, "Military": 2_634, "Bank": 2_507,
    "Agriculture": 2_454, "Police": 2_341, "Transport: type 2": 2_204,
    "Postal": 2_157, "Security Ministries": 1_974, "Trade: type 2": 1_900,
    "Restaurant": 1_811, "Services": 1_575, "University": 1_327,
    "Industry: type 7": 1_307, "Transport: type 3": 1_187,
    "Industry: type 1": 1_039, "Hotel": 966, "Electricity": 950,
    "Industry: type 4": 877, "Trade: type 6": 631, "Industry: type 5": 599,
    "Insurance": 597, "Telecom": 577, "Emergency": 560,
    "Industry: type 2": 458, "Advertising": 429, "Realtor": 396,
    "Culture": 379, "Industry: type 12": 369, "Trade: type 1": 348,
    "Mobile": 317, "Legal Services": 305, "Cleaning": 260,
    "Transport: type 1": 201, "Industry: type 6": 112,
    "Industry: type 10": 109, "Religion": 85, "Industry: type 13": 67,
    "Trade: type 4": 64, "Trade: type 5": 49, "Industry: type 8": 24}

# Canonical missing counts of the building block (same for AVG/MODE/MEDI).
BUILDING_MISSING: Dict[str, int] = {
    "APARTMENTS": 156_061, "BASEMENTAREA": 179_943,
    "YEARS_BEGINEXPLUATATION": 150_007, "YEARS_BUILD": 204_488,
    "COMMONAREA": 214_865, "ELEVATORS": 163_891, "ENTRANCES": 154_828,
    "FLOORSMAX": 153_020, "FLOORSMIN": 208_642, "LANDAREA": 182_590,
    "LIVINGAPARTMENTS": 210_199, "LIVINGAREA": 154_350,
    "NONLIVINGAPARTMENTS": 213_514, "NONLIVINGAREA": 169_682}

# Building-mode categoricals: missing count and level counts.
BUILDING_CATEGORICALS: Dict[str, Tuple[int, Dict[str, int]]] = {
    "FONDKAPREMONT_MODE": (210_295, {
        "reg oper account": 73_830, "reg oper spec account": 12_080,
        "not specified": 5_687, "org spec account": 5_619}),
    "HOUSETYPE_MODE": (154_297, {
        "block of flats": 150_503, "specific housing": 1_499,
        "terraced house": 1_212}),
    "WALLSMATERIAL_MODE": (156_341, {
        "Panel": 66_040, "Stone, brick": 64_815, "Block": 9_253,
        "Wooden": 5_362, "Mixed": 2_296, "Monolithic": 1_779,
        "Others": 1_625}),
    "EMERGENCYSTATE_MODE": (145_755, {"No": 159_428, "Yes": 2_328}),
}

# Exact missing counts of the remaining columns ("SOCIAL_CIRCLE" and
# "AMT_REQ_CREDIT_BUREAU" are shared masks over 4 and 6 columns).
MISSING_COUNTS: Dict[str, int] = {
    "AMT_ANNUITY": 12, "AMT_GOODS_PRICE": 278, "CNT_FAM_MEMBERS": 2,
    "EXT_SOURCE_1": 173_378, "EXT_SOURCE_2": 660, "EXT_SOURCE_3": 60_965,
    "OWN_CAR_AGE": 202_929, "TOTALAREA_MODE": 148_431,
    "SOCIAL_CIRCLE": 1_021, "DAYS_LAST_PHONE_CHANGE": 1,
    "AMT_REQ_CREDIT_BUREAU": 41_519}

# Number of ones per binary flag.
FLAG_ONES: Dict[str, int] = {
    "FLAG_MOBIL": N_ROWS - 1, "FLAG_WORK_PHONE": 61_308,
    "FLAG_CONT_MOBILE": N_ROWS - 574, "FLAG_PHONE": 86_360,
    "FLAG_EMAIL": 17_442, "REG_REGION_NOT_LIVE_REGION": 4_657,
    "REG_REGION_NOT_WORK_REGION": 15_612,
    "LIVE_REGION_NOT_WORK_REGION": 12_503,
    "REG_CITY_NOT_LIVE_CITY": 24_039, "REG_CITY_NOT_WORK_CITY": 70_867,
    "LIVE_CITY_NOT_WORK_CITY": 55_215,
    "FLAG_DOCUMENT_2": 13, "FLAG_DOCUMENT_3": 218_340,
    "FLAG_DOCUMENT_4": 25, "FLAG_DOCUMENT_5": 4_648,
    "FLAG_DOCUMENT_6": 27_078, "FLAG_DOCUMENT_7": 59,
    "FLAG_DOCUMENT_8": 25_024, "FLAG_DOCUMENT_9": 1_198,
    "FLAG_DOCUMENT_10": 7, "FLAG_DOCUMENT_11": 1_203,
    "FLAG_DOCUMENT_12": 2, "FLAG_DOCUMENT_13": 1_084,
    "FLAG_DOCUMENT_14": 903, "FLAG_DOCUMENT_15": 372,
    "FLAG_DOCUMENT_16": 3_053, "FLAG_DOCUMENT_17": 82,
    "FLAG_DOCUMENT_18": 2_500, "FLAG_DOCUMENT_19": 183,
    "FLAG_DOCUMENT_20": 156, "FLAG_DOCUMENT_21": 103}
# Exact number of zeros of FLAG_EMP_PHONE (includes every sentinel row).
N_EMP_PHONE_ZERO: int = 55_386

# Latent-logit weights for TARGET; drivers are Figure 9 features, but the
# weights are not in Figure 9 order (see the module docstring).
LOGIT_WEIGHTS: Dict[str, float] = {
    "ext3": -0.95, "ext2": -0.80, "ext1": -0.52, "goods": -2.20,
    "credit": 2.20, "employed": -0.30, "sentinel": -0.35, "age": -0.10,
    "annuity_ratio": 0.0, "male": 0.28, "id_publish": 0.13,
    "higher_ed": -0.30, "married": -0.15, "no_car": 0.14, "doc3": 0.20,
    "phone_change": 0.12, "car_age": 0.10, "cash": 0.28, "req_qrt": 0.09,
    "region_w_city": 0.18, "def30": 0.10, "manual_occ": 0.12,
    "ext3_low": 0.25, "young_male": 0.25, "ratio_step": 0.90,
    "ext_interaction": 0.55, "income_u": 0.18, "annuity_u": 0.10,
    "loan_hump": 0.60,
    "intercept": 0.0}

# Calibrated multiplier on the latent logit (see SYNTHETIC_MANIFEST.json).
DEFAULT_SIGNAL_SCALE: float = 0.50


def _assert_block_sums() -> None:
    """
    Check every count table sums to the row total.

    Also checks the column-list lengths (122 unique columns, 16 object
    columns, 32 binary flags) and the 57 employer types.

    Raises
    ------
    AssertionError
        If a table does not sum to the expected total or a list has the
        wrong length.
    """
    # Every categorical count table must cover all rows.
    for name, table in COUNTS.items():
        # Check this table (its name is the assertion message).
        assert sum(table.values()) == N_ROWS, name
    # Occupation levels plus the missing rows must cover all rows.
    assert sum(OCCUPATION_SKILL_ORDER.values()) + N_OCCUPATION_MISSING \
        == N_ROWS
    # Each building categorical: missing plus levels must cover all rows.
    for name, (miss, table) in BUILDING_CATEGORICALS.items():
        # Check this column (its name is the assertion message).
        assert miss + sum(table.values()) == N_ROWS, name
    # 122 columns, none repeated.
    assert len(COLUMNS) == 122 and len(set(COLUMNS)) == 122
    # 16 object columns.
    assert len(OBJECT_COLUMNS) == 16
    # 32 binary-flag columns.
    assert len(BINARY_FLAG_COLUMNS) == 32
    # 57 employer types besides XNA.
    assert len(ORGANIZATION_WEIGHTS) == 57


def generate_home_credit(signal_scale: float = DEFAULT_SIGNAL_SCALE
                         ) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Generate the synthetic ``application_train`` frame.

    Features are drawn from stream ``(0, 0)`` and the label noise from
    stream ``(0, 1)``, so ``signal_scale`` changes the labels only.

    Parameters
    ----------
    signal_scale : float, default ``DEFAULT_SIGNAL_SCALE``
        Multiplier on the latent logit; the calibrated value is stored
        in the generation manifest.

    Returns
    -------
    frame : pandas.DataFrame
        307,511 x 122 frame in canonical column order and dtypes.
    info : dict of str to object
        Generation diagnostics: ``signal_scale``, ``latent_logit_sd``
        (standard deviation of the scaled logit), ``n_float64`` and
        ``n_int64_numeric``.

    Raises
    ------
    AssertionError
        If a specification constant is inconsistent (see
        ``_assert_block_sums``) or the family-status allocation does
        not leave exactly 196,432 married rows.
    """
    # Validate the specification constants before drawing anything.
    _assert_block_sums()
    # Short alias for the row count.
    n = N_ROWS
    # Feature stream (0, 0); every feature draw below comes from it.
    rng = child_rng(STREAM_HOME_CREDIT, 0)
    # Six independent N(0, 1) latents: socio-economic status, job
    # stability, region, mobility, building presence, building size.
    z_soc, z_stab, z_reg, z_mob, z_bld, z_size = rng.standard_normal((6, n))
    # Column name -> generated values, filled in below.
    col: Dict[str, AnyArray] = {}

    # Key: unique, sorted, non-contiguous ids in the canonical range.
    ids = rng.choice(np.arange(100_002, 456_256), size=n, replace=False)
    # Store the ids in ascending order as int64.
    col["SK_ID_CURR"] = np.sort(ids).astype(np.int64)

    # Age in days: a Beta(1.7, 1.8) draw mapped onto [7,489, 25,229].
    age_days = np.rint(7_489 + (25_229 - 7_489)
                       * rng.beta(1.7, 1.8, n)).astype(np.int64)
    # Age in years.
    age_years = age_days / 365.25
    # Sentinel rows: the 55,374 highest (age - 58) / 2.5 + logistic noise,
    # i.e. mostly the oldest applicants (pensioners and unemployed).
    sentinel = top_k((age_years - 58.0) / 2.5 + rng.logistic(size=n),
                     N_SENTINEL)
    # Standardised age, reused by several scores below.
    age_std = standardise(age_years)

    # Gender score: sentinel rows lean towards the first label "F".
    g_score = 0.6 * sentinel + rng.standard_normal(n)
    # Allocate F, M and XNA with their exact counts.
    gender = allocate_by_score(g_score, ["F", "M", "XNA"],
                               [202_448, 105_059, 4])
    # Male indicator, used in later scores and the label logit.
    male = gender == "M"
    # Store CODE_GENDER.
    col["CODE_GENDER"] = gender

    # Income type: start with every row unassigned.
    income_type = np.full(n, None, dtype=object)
    # Positions of the sentinel rows.
    sent_idx = np.flatnonzero(sentinel)
    # 22 random sentinel rows will be "Unemployed".
    unemployed = rng.choice(sent_idx, size=22, replace=False)
    # Every sentinel row starts as "Pensioner" ...
    income_type[sentinel] = "Pensioner"
    # ... except the 22 unemployed rows.
    income_type[unemployed] = "Unemployed"
    # Non-sentinel rows still to be assigned.
    rest = ~sentinel
    # The 10 oldest non-sentinel rows are also pensioners.
    pick = top_k(age_years, 10, rest)
    # Label them "Pensioner".
    income_type[pick] = "Pensioner"
    # Remove them from the pool.
    rest &= ~pick
    # The 18 youngest remaining rows are students.
    pick = top_k(-age_years, 18, rest)
    # Label them "Student".
    income_type[pick] = "Student"
    # Remove them from the pool.
    rest &= ~pick
    # 5 random remaining women are on maternity leave.
    pick = top_k(rng.random(n), 5, rest & (gender == "F"))
    # Label them "Maternity leave".
    income_type[pick] = "Maternity leave"
    # Remove them from the pool.
    rest &= ~pick
    # The 10 remaining rows with the highest socio-economic latent.
    pick = top_k(z_soc, 10, rest)
    # Label them "Businessman".
    income_type[pick] = "Businessman"
    # Remove them from the pool.
    rest &= ~pick
    # Split the 252,094 remaining rows by a noisy socio-economic score.
    alloc = allocate_by_score(0.5 * z_soc + rng.standard_normal(n),
                              ["Commercial associate", "State servant",
                               "Working"], [71_617, 21_703, 158_774], rest)
    # Copy those labels into the remaining rows.
    income_type[rest] = alloc[rest]
    # Store NAME_INCOME_TYPE.
    col["NAME_INCOME_TYPE"] = income_type

    # Education counts, in the order allocated (highest score first).
    edu = COUNTS["NAME_EDUCATION_TYPE"]
    # Education follows the socio-economic latent plus noise.
    col["NAME_EDUCATION_TYPE"] = allocate_by_score(
        z_soc + 0.6 * rng.standard_normal(n), list(edu), list(edu.values()))

    # Family status: start with every row unassigned.
    fam = np.full(n, None, dtype=object)
    # Rows still free to receive a status.
    free = np.ones(n, dtype=bool)
    # Allocate the statuses one at a time by their life-stage scores
    # (all six score vectors are drawn before the loop body runs).
    for label, cnt, score in (
            ("Unknown", 2, rng.random(n)),
            ("Widow", 16_088, 1.5 * age_std + 1.0 * (gender == "F")
             + rng.standard_normal(n)),
            ("Single / not married", 45_444, -1.2 * age_std - 0.5 * z_stab
             + rng.standard_normal(n)),
            ("Separated", 19_770, -z_stab + rng.standard_normal(n)),
            ("Civil marriage", 29_775, -0.3 * z_stab
             + rng.standard_normal(n))):
        # The ``cnt`` free rows with the highest score.
        pick = top_k(score, cnt, free)
        # Give them this status.
        fam[pick] = label
        # They are no longer free.
        free &= ~pick
    # Every row still free is married.
    fam[free] = "Married"
    # The residual must equal the canonical married count.
    assert int(free.sum()) == 196_432
    # Store NAME_FAMILY_STATUS.
    col["NAME_FAMILY_STATUS"] = fam
    # Partner indicator (married or civil marriage).
    partnered = np.isin(fam, ["Married", "Civil marriage"])

    # Child-count table, largest count first in allocation order.
    ch = COUNTS["CNT_CHILDREN"]
    # Partnered, mid-life (about 37), non-sentinel rows score highest.
    child_score = (1.0 * partnered - np.abs(age_years - 37.0) / 10.0
                   - 1.5 * sentinel + rng.standard_normal(n))
    # Allocate the exact child counts (19 children to the top scores).
    col["CNT_CHILDREN"] = allocate_by_score(
        child_score, list(ch), list(ch.values())).astype(np.int64)
    # Family size = children + applicant + partner (if any).
    fam_members = (col["CNT_CHILDREN"] + 1 + partnered).astype(np.float64)
    # Blank 2 random rows.
    fam_members[rng.choice(n, MISSING_COUNTS["CNT_FAM_MEMBERS"],
                           replace=False)] = np.nan
    # Store CNT_FAM_MEMBERS.
    col["CNT_FAM_MEMBERS"] = fam_members

    # Car ownership: richer applicants and men are likelier to own one.
    car = allocate_by_score(0.6 * z_soc + 0.6 * male
                            + rng.standard_normal(n), ["Y", "N"],
                            [104_587, 202_924])
    # Store FLAG_OWN_CAR.
    col["FLAG_OWN_CAR"] = car
    # Car-owner indicator.
    owns_car = car == "Y"
    # Car age in whole years from a Gamma(1.8, 6.0) draw.
    car_age = np.floor(rng.gamma(1.8, 6.0, n))
    # About 2.4 % of rows get the 64/65-year spike of the source.
    spike = rng.random(n) < 0.024
    # Set the spike rows to 64 or 65 at random.
    car_age[spike] = rng.choice([64.0, 65.0], size=int(spike.sum()))
    # Keep car ages in [0, 91].
    car_age = np.clip(car_age, 0.0, 91.0)
    # Non-owners have no car age.
    car_age[~owns_car] = np.nan
    # 5 random owners also lack a car age (202,924 + 5 = 202,929).
    car_age[top_k(rng.random(n), 5, owns_car)] = np.nan
    # Store OWN_CAR_AGE.
    col["OWN_CAR_AGE"] = car_age

    # Realty ownership rises with age.
    col["FLAG_OWN_REALTY"] = allocate_by_score(
        0.5 * age_std + rng.standard_normal(n), ["Y", "N"],
        [213_312, 94_199])
    # Revolving loans lean towards younger applicants.
    contract = allocate_by_score(
        -0.3 * age_std + rng.standard_normal(n),
        ["Revolving loans", "Cash loans"], [29_279, 278_232])
    # Store NAME_CONTRACT_TYPE.
    col["NAME_CONTRACT_TYPE"] = contract
    # Revolving-loan indicator.
    revolving = contract == "Revolving loans"

    # Log income: socio-economic status, gender and sentinel effects.
    log_inc = (11.9 + 0.35 * z_soc + 0.15 * male - 0.2 * sentinel
               + 0.35 * rng.standard_normal(n))
    # Round to the 2,250 grid of the source, with a 25,650 floor.
    income = np.maximum(np.round(np.exp(log_inc) / 2_250.0) * 2_250.0,
                        25_650.0)
    # Store AMT_INCOME_TOTAL.
    col["AMT_INCOME_TOTAL"] = income

    # Cash loans: log-normal goods price (elasticity 0.5 to income) in
    # units of 4,500.
    goods = np.round(np.exp(12.9 + 0.5 * (np.log(income) - 11.9)
                            + 0.5 * rng.standard_normal(n)) / 4_500.0)
    # Back to currency, clipped to [40,500, 4,050,000].
    goods = np.clip(goods * 4_500.0, 40_500.0, 4_050_000.0)
    # 30 % of loans have no add-on (credit equals goods price).
    flat = rng.random(n) < 0.30
    # Credit-to-goods ratio: 1, or 1 + Gamma(2, 0.06) capped at 0.6.
    ratio = np.where(flat, 1.0, 1.0 + np.minimum(rng.gamma(2.0, 0.06, n),
                                                 0.6))
    # Credit on the half-unit grid, clipped to [45,000, 4,050,000].
    credit = np.clip(round_half(goods * ratio), 45_000.0, 4_050_000.0)
    # Credit is never below the goods price.
    credit = np.maximum(credit, goods)
    # Loan term in months.
    term = rng.choice([12, 18, 24, 30, 36, 48, 60], size=n,
                      p=[0.12, 0.08, 0.22, 0.08, 0.20, 0.15, 0.15])
    # Monthly rate: 20 % a year, lower for richer applicants, clipped to
    # 8-36 % a year.
    rate = np.clip(0.20 - 0.03 * z_soc + 0.03 * rng.standard_normal(n),
                   0.08, 0.36) / 12.0
    # Standard amortising-loan annuity.
    annuity = credit * rate / (1.0 - (1.0 + rate) ** (-term))

    # Revolving loans: the 19 fixed credit limits.
    limits = np.array([135_000, 180_000, 202_500, 225_000, 270_000,
                       315_000, 337_500, 360_000, 405_000, 450_000,
                       495_000, 540_000, 585_000, 630_000, 675_000,
                       720_000, 810_000, 900_000, 1_350_000],
                      dtype=np.float64)
    # Index into ``limits``: the normal CDF of a status-driven score,
    # mapped linearly onto 0..18 and rounded.
    lim_pos = np.clip(np.rint(np.interp(
        stats.norm.cdf(0.8 * z_soc + 0.6 * rng.standard_normal(n)),
        [0.0, 1.0], [0, limits.size - 1])), 0, limits.size - 1)
    # Credit limit of every row.
    rev_limit = limits[lim_pos.astype(np.int64)]
    # Revolving rows: credit equals the limit.
    credit = np.where(revolving, rev_limit, credit)
    # Revolving rows: goods price equals the limit.
    goods = np.where(revolving, rev_limit, goods)
    # Revolving rows: annuity is 5 % of the limit.
    annuity = np.where(revolving, 0.05 * rev_limit, annuity)
    # Annuity on the half-unit grid, clipped to [1,615.5, 258,025.5].
    annuity = np.clip(round_half(annuity), 1_615.5, 258_025.5)
    # Ensure a float64 goods vector so NaN can be stored.
    goods = goods.astype(np.float64)
    # Blank the goods price on 278 random revolving rows.
    goods[top_k(rng.random(n), MISSING_COUNTS["AMT_GOODS_PRICE"],
                revolving)] = np.nan
    # Blank the annuity on 12 random cash-loan rows.
    annuity[top_k(rng.random(n), MISSING_COUNTS["AMT_ANNUITY"],
                  ~revolving)] = np.nan
    # Store AMT_CREDIT.
    col["AMT_CREDIT"] = credit
    # Store AMT_GOODS_PRICE.
    col["AMT_GOODS_PRICE"] = goods
    # Store AMT_ANNUITY.
    col["AMT_ANNUITY"] = annuity

    # Companion counts (None is the 1,292 missing rows).
    suite = COUNTS["NAME_TYPE_SUITE"]
    # Companion is independent of everything else: exact random shuffle.
    col["NAME_TYPE_SUITE"] = exact_shuffle(rng, list(suite),
                                           list(suite.values()))
    # Housing counts, "House / apartment" first.
    housing = COUNTS["NAME_HOUSING_TYPE"]
    # Older applicants are likelier to own a house or apartment.
    col["NAME_HOUSING_TYPE"] = allocate_by_score(
        0.8 * age_std + rng.standard_normal(n), list(housing),
        list(housing.values()))

    # Region rating counts (1, 2, 3).
    rr = COUNTS["REGION_RATING_CLIENT"]
    # Rating follows the region latent (rating 1 to the top scores).
    col["REGION_RATING_CLIENT"] = allocate_by_score(
        z_reg, list(rr), list(rr.values())).astype(np.int64)
    # City-adjusted rating counts.
    rrw = COUNTS["REGION_RATING_CLIENT_W_CITY"]
    # City-adjusted rating: the same latent plus a little noise.
    col["REGION_RATING_CLIENT_W_CITY"] = allocate_by_score(
        z_reg + 0.35 * rng.standard_normal(n), list(rrw),
        list(rrw.values())).astype(np.int64)
    # 81 geometrically spaced population values on [0.00029, 0.072508].
    grid = np.round(np.geomspace(0.00029, 0.072508, 81), 6)
    # Dirichlet(0.6) bin weights split the rows left after one per bin.
    bin_counts = largest_remainder(n - 81, rng.dirichlet(np.full(81, 0.6)))
    # Guarantee each of the 81 values occurs at least once.
    bin_counts += 1
    # Allocate the grid in descending order so the population density
    # rises with the region score.
    col["REGION_POPULATION_RELATIVE"] = allocate_by_score(
        z_reg + 0.5 * rng.standard_normal(n), list(grid[::-1]),
        list(bin_counts[::-1])).astype(np.float64)

    # DAYS_BIRTH is minus the age in days.
    col["DAYS_BIRTH"] = -age_days
    # Years employed: Gamma(1.3, 4.2), longer for stable applicants.
    emp_years = rng.gamma(1.3, 4.2, n) * np.exp(0.3 * z_stab)
    # Cannot exceed 95 % of the years since age 18.
    emp_years = np.minimum(emp_years, 0.95 * (age_years - 18.0))
    # Convert to negative whole days.
    days_emp = -np.floor(emp_years * 365.25).astype(np.int64)
    # Clip to the canonical range [-17,912, 0].
    days_emp = np.clip(days_emp, -17_912, 0)
    # Sentinel rows hold 365243.
    days_emp[sentinel] = SENTINEL_VALUE
    # Store DAYS_EMPLOYED.
    col["DAYS_EMPLOYED"] = days_emp.astype(np.int64)
    # Days since the 16th birthday (registration window).
    reg_span = np.maximum(age_days - 16 * 365, 0)
    # Registration: a Beta(1.1, 2.2) share of that window, floor -24,672.
    col["DAYS_REGISTRATION"] = np.maximum(
        -np.floor(rng.beta(1.1, 2.2, n) * reg_span), -24_672.0)
    # ID window: days since age 14, at least 1 and at most 7,197.
    id_span = np.minimum(7_197, np.maximum(age_days - 14 * 365, 1))
    # ID publication: a Beta(1.6, 1.3) share of the ID window.
    col["DAYS_ID_PUBLISH"] = -np.floor(
        rng.beta(1.6, 1.3, n) * id_span).astype(np.int64)
    # Phone change: 0 for 12 % of rows, else -Gamma(1.1, 870) capped
    # at 4,292 days.
    phone = np.where(rng.random(n) < 0.12, 0.0,
                     -np.minimum(np.floor(rng.gamma(1.1, 870.0, n)),
                                 4_292.0))
    # Blank 1 random row.
    phone[rng.choice(n, MISSING_COUNTS["DAYS_LAST_PHONE_CHANGE"],
                     replace=False)] = np.nan
    # Store DAYS_LAST_PHONE_CHANGE.
    col["DAYS_LAST_PHONE_CHANGE"] = phone

    # FLAG_MOBIL and FLAG_CONT_MOBILE: exact ones at random positions.
    for flag in ("FLAG_MOBIL", "FLAG_CONT_MOBILE"):
        # Set FLAG_ONES[flag] random rows to 1.
        col[flag] = top_k(rng.random(n), FLAG_ONES[flag]).astype(np.int64)
    # Employer-phone zeros: every sentinel row plus 12 random others.
    emp_zero = sentinel | top_k(rng.random(n),
                                N_EMP_PHONE_ZERO - N_SENTINEL, ~sentinel)
    # Store FLAG_EMP_PHONE (1 where an employer phone exists).
    col["FLAG_EMP_PHONE"] = (~emp_zero).astype(np.int64)
    # Work phone only where an employer phone exists.
    col["FLAG_WORK_PHONE"] = top_k(
        rng.random(n), FLAG_ONES["FLAG_WORK_PHONE"],
        ~emp_zero).astype(np.int64)
    # Home phone is commoner among older applicants.
    col["FLAG_PHONE"] = top_k(0.5 * age_std + rng.standard_normal(n),
                              FLAG_ONES["FLAG_PHONE"]).astype(np.int64)
    # E-mail is commoner among richer, younger applicants.
    col["FLAG_EMAIL"] = top_k(0.5 * z_soc - 0.3 * age_std
                              + rng.standard_normal(n),
                              FLAG_ONES["FLAG_EMAIL"]).astype(np.int64)

    # Occupation: all sentinel rows plus 41,017 others are missing.
    occ_missing = sentinel | top_k(rng.random(n),
                                   N_OCCUPATION_MISSING - N_SENTINEL,
                                   ~sentinel)
    # Higher-status applicants get the more skilled occupations.
    occ = allocate_by_score(z_soc + 0.7 * rng.standard_normal(n),
                            list(OCCUPATION_SKILL_ORDER),
                            list(OCCUPATION_SKILL_ORDER.values()),
                            ~occ_missing)
    # Store OCCUPATION_TYPE (None where missing).
    col["OCCUPATION_TYPE"] = occ
    # Manual-occupation indicator, used in the label logit.
    manual_occ = np.isin(occ, ["Laborers", "Drivers", "Low-skill Laborers",
                               "Cleaning staff", "Cooking staff",
                               "Waiters/barmen staff", "Security staff"])

    # Employer type: start with XNA everywhere.
    org = np.full(n, "XNA", dtype=object)
    # Exact counts of the 57 employer types over the non-sentinel rows.
    org_counts = largest_remainder(n - N_SENTINEL,
                                   list(ORGANIZATION_WEIGHTS.values()))
    # Shuffle them into the non-sentinel rows (XNA stays on sentinels).
    org[~sentinel] = exact_shuffle(rng, list(ORGANIZATION_WEIGHTS),
                                   org_counts)
    # Store ORGANIZATION_TYPE.
    col["ORGANIZATION_TYPE"] = org

    # Weekday counts.
    wd = COUNTS["WEEKDAY_APPR_PROCESS_START"]
    # Weekday is independent of everything else: exact random shuffle.
    col["WEEKDAY_APPR_PROCESS_START"] = exact_shuffle(rng, list(wd),
                                                      list(wd.values()))
    # Hour: rounded N(12.06, 3.27), clipped to 0..23.
    col["HOUR_APPR_PROCESS_START"] = np.clip(
        np.rint(rng.normal(12.06, 3.27, n)), 0, 23).astype(np.int64)

    # Workers (non-sentinel rows) can have work-address mismatches.
    worker = ~sentinel
    # Six address-mismatch flags sharing the mobility latent; work-address
    # flags are restricted to workers.
    for flag, w_only in (("REG_REGION_NOT_LIVE_REGION", False),
                         ("REG_REGION_NOT_WORK_REGION", True),
                         ("LIVE_REGION_NOT_WORK_REGION", True),
                         ("REG_CITY_NOT_LIVE_CITY", False),
                         ("REG_CITY_NOT_WORK_CITY", True),
                         ("LIVE_CITY_NOT_WORK_CITY", True)):
        # Eligible rows for this flag (None means every row).
        elig = worker if w_only else None
        # Mobility latent plus flag-specific noise.
        score = z_mob + 0.8 * rng.standard_normal(n)
        # Set the exact number of ones on the highest scores.
        col[flag] = top_k(score, FLAG_ONES[flag], elig).astype(np.int64)

    # Gaussian copula: three correlated N(0, 1) latents for the bureau
    # scores (pairwise correlations 0.20, 0.20, 0.15).
    e_lat = rng.multivariate_normal(
        np.zeros(3), [[1.0, 0.20, 0.20], [0.20, 1.0, 0.15],
                      [0.20, 0.15, 1.0]], size=n)
    # EXT_SOURCE_1: Beta(2, 2) quantile of an age- and status-tilted
    # score, mapped onto [0.0146, 0.963].
    e1 = 0.0146 + (0.963 - 0.0146) * stats.beta.ppf(
        stats.norm.cdf(0.75 * e_lat[:, 0] + 0.55 * age_std
                       + 0.25 * z_soc), 2.0, 2.0)
    # EXT_SOURCE_2: Beta(3, 2) quantile of a status-tilted score, scaled
    # onto [0, 0.855].
    e2 = 0.855 * stats.beta.ppf(
        stats.norm.cdf(0.90 * e_lat[:, 1] + 0.30 * z_soc), 3.0, 2.0)
    # EXT_SOURCE_3: Beta(2.4, 1.8) quantile of an age- and
    # stability-tilted score, mapped onto [0.0005, 0.896].
    e3 = 0.0005 + (0.896 - 0.0005) * stats.beta.ppf(
        stats.norm.cdf(0.92 * e_lat[:, 2] + 0.20 * age_std
                       + 0.10 * z_stab), 2.4, 1.8)
    # Complete (unmasked) scores, rounded as in the source.
    ext = {"EXT_SOURCE_1": np.round(e1, 12), "EXT_SOURCE_2": np.round(e2, 6),
           "EXT_SOURCE_3": np.round(e3, 6)}
    # Publish each score with its exact random missing mask.
    for name, arr in ext.items():
        # Copy so the complete scores stay available for the logit.
        obs = arr.copy()
        # Blank the canonical number of random rows.
        obs[rng.choice(n, MISSING_COUNTS[name], replace=False)] = np.nan
        # Store the observed column.
        col[name] = obs

    # Building block: one presence ranking (high value = likely missing).
    presence = -(0.9 * z_bld + 0.3 * z_reg)
    # Base means of the area-type statistics (log-normal family).
    base_mean = {"APARTMENTS": 0.117, "BASEMENTAREA": 0.088,
                 "COMMONAREA": 0.045, "LANDAREA": 0.066,
                 "LIVINGAPARTMENTS": 0.101, "LIVINGAREA": 0.107,
                 "NONLIVINGAPARTMENTS": 0.009, "NONLIVINGAREA": 0.028}
    # Generate the AVG, MODE and MEDI columns of each statistic.
    for stat in BUILDING_STATS:
        # Exact missing mask (shared by the three variants), nested via
        # the common presence ranking plus small noise.
        miss = top_k(presence + 0.15 * rng.standard_normal(n),
                     BUILDING_MISSING[stat])
        # Area statistics: log-normal around the base mean.
        if stat in base_mean:
            # Size-driven log-normal value.
            avg = base_mean[stat] * np.exp(
                0.55 * z_size + 0.45 * rng.standard_normal(n) - 0.25)
        # Share of the building in use: just below 1.
        elif stat == "YEARS_BEGINEXPLUATATION":
            # 0.995 minus a half-normal deviation (sd 0.025).
            avg = 0.995 - np.abs(rng.normal(0.0, 0.025, n))
        # Building age, normalised.
        elif stat == "YEARS_BUILD":
            # Beta(15, 5) draw (mean 0.75).
            avg = rng.beta(15.0, 5.0, n)
        # Floor counts, normalised by 24.
        elif stat in ("FLOORSMAX", "FLOORSMIN"):
            # Log-normal floor count, rounded, clipped to 0..24.
            floors = np.clip(np.rint(np.exp(1.6 + 0.45 * z_size
                                            + 0.35 * rng.standard_normal(
                                                n))), 0, 24)
            # FLOORSMAX uses the count; FLOORSMIN subtracts 0-2 floors.
            avg = floors / 24.0 if stat == "FLOORSMAX" else \
                np.maximum(floors - rng.integers(0, 3, n), 0) / 24.0
        # Elevators, normalised by 25.
        elif stat == "ELEVATORS":
            # Size-driven count times a uniform factor in [0, 2).
            avg = np.clip(np.rint(np.exp(0.6 + 0.6 * z_size)
                                  * rng.random(n) * 2), 0, 25) / 25.0
        # ENTRANCES (the only remaining statistic), normalised by 29.
        else:
            # Log-normal entrance count, clipped to 1..29.
            avg = np.clip(np.rint(np.exp(1.2 + 0.4 * z_size
                                         + 0.3 * rng.standard_normal(n))),
                          1, 29) / 29.0
        # AVG: clip to [0, 1] and round to 4 decimals.
        avg = np.round(np.clip(avg, 0.0, 1.0), 4)
        # MEDI: equal to AVG on ~70 % of rows, else a small log jitter.
        medi = np.round(np.clip(avg * np.exp(np.where(
            rng.random(n) < 0.7, 0.0, 0.08 * rng.standard_normal(n))),
            0.0, 1.0), 4)
        # MODE: AVG plus N(0, 0.01) noise.
        mode = np.round(np.clip(avg + rng.normal(0.0, 0.01, n), 0.0, 1.0),
                        4)
        # Apply the shared mask to the three variants and store them.
        for suffix, arr in (("AVG", avg), ("MODE", mode), ("MEDI", medi)):
            # float64 copy that can hold NaN.
            out = arr.astype(np.float64)
            # Blank the missing rows.
            out[miss] = np.nan
            # Store e.g. APARTMENTS_AVG.
            col[f"{stat}_{suffix}"] = out
    # TOTALAREA_MODE: size-driven log-normal, rounded to 4 decimals.
    total_area = np.round(np.clip(0.103 * np.exp(
        0.55 * z_size + 0.4 * rng.standard_normal(n) - 0.2), 0.0, 1.0), 4)
    # Exact missing mask from the same presence ranking.
    total_area[top_k(presence + 0.15 * rng.standard_normal(n),
                     MISSING_COUNTS["TOTALAREA_MODE"])] = np.nan
    # Store TOTALAREA_MODE.
    col["TOTALAREA_MODE"] = total_area
    # The four building categoricals.
    for name, (miss_cnt, table) in BUILDING_CATEGORICALS.items():
        # Exact missing mask from the presence ranking.
        miss = top_k(presence + 0.15 * rng.standard_normal(n), miss_cnt)
        # Start with every row missing.
        vals = np.full(n, None, dtype=object)
        # Shuffle the exact level counts into the observed rows.
        vals[~miss] = exact_shuffle(rng, list(table), list(table.values()))
        # Store the column.
        col[name] = vals

    # Observations in the 30-day circle: NegBin(0.7, 0.33).
    obs30 = rng.negative_binomial(0.7, 0.33, n).astype(np.float64)
    # 60-day count: equal to the 30-day count, nudged by -1/0/+1 on
    # about 0.5 % of rows.
    obs60 = obs30 + (rng.random(n) < 0.005) * rng.integers(-1, 2, n)
    # Counts cannot be negative.
    obs60 = np.maximum(obs60, 0.0)
    # Defaults in the 30-day circle: Binomial(obs30, 0.10).
    def30 = rng.binomial(obs30.astype(np.int64), 0.10).astype(np.float64)
    # Defaults in the 60-day circle: Binomial(def30, 0.70).
    def60 = rng.binomial(def30.astype(np.int64), 0.70).astype(np.float64)
    # One shared set of 1,021 missing rows for all four columns.
    soc_miss = rng.choice(n, MISSING_COUNTS["SOCIAL_CIRCLE"], replace=False)
    # Mask and store the four social-circle columns.
    for name, arr in (("OBS_30_CNT_SOCIAL_CIRCLE", obs30),
                      ("DEF_30_CNT_SOCIAL_CIRCLE", def30),
                      ("OBS_60_CNT_SOCIAL_CIRCLE", obs60),
                      ("DEF_60_CNT_SOCIAL_CIRCLE", def60)):
        # Copy so the unmasked def30 stays available for the logit.
        arr = arr.copy()
        # Blank the shared missing rows.
        arr[soc_miss] = np.nan
        # Store the column.
        col[name] = arr

    # Document flags 2..21 with exact numbers of ones.
    for k in range(2, 22):
        # Column name.
        name = f"FLAG_DOCUMENT_{k}"
        # Document 3 is provided only on cash loans.
        elig = ~revolving if k == 3 else None
        # Exact ones at random eligible positions.
        col[name] = top_k(rng.random(n), FLAG_ONES[name], elig).astype(
            np.int64)

    # One shared set of 41,519 missing rows for the six bureau columns.
    req_miss = rng.choice(n, MISSING_COUNTS["AMT_REQ_CREDIT_BUREAU"],
                          replace=False)
    # Enquiry counts per window (binomial or negative binomial).
    req = {
        "AMT_REQ_CREDIT_BUREAU_HOUR": rng.binomial(1, 0.0053, n),
        "AMT_REQ_CREDIT_BUREAU_DAY": rng.binomial(1, 0.0048, n),
        "AMT_REQ_CREDIT_BUREAU_WEEK": rng.binomial(2, 0.016, n),
        "AMT_REQ_CREDIT_BUREAU_MON": rng.negative_binomial(0.25, 0.48, n),
        "AMT_REQ_CREDIT_BUREAU_QRT": rng.negative_binomial(0.45, 0.62, n),
        "AMT_REQ_CREDIT_BUREAU_YEAR": rng.negative_binomial(1.2, 0.39, n)}
    # Mask and store the six bureau columns.
    for name, arr in req.items():
        # float64 copy that can hold NaN (``req`` keeps the integers).
        arr = arr.astype(np.float64)
        # Blank the shared missing rows.
        arr[req_miss] = np.nan
        # Store the column.
        col[name] = arr

    # ---- Latent logit for TARGET (Figure 9 drivers) ----------------------
    # Short alias for the weight table.
    w = LOGIT_WEIGHTS
    # Employment-length term: 0 on sentinel rows, else z(log1p(years)).
    emp_term = np.where(sentinel, 0.0, standardise(np.log1p(emp_years)))
    # Phone-change days with the one missing value set to the median.
    phone_obs = np.nan_to_num(phone, nan=np.nanmedian(phone))
    # Quarterly enquiries (unmasked integers, so no NaN appear).
    qrt = np.nan_to_num(req["AMT_REQ_CREDIT_BUREAU_QRT"].astype(np.float64))
    # Goods price with missing values replaced by the credit.
    goods_filled = np.where(np.isnan(goods), credit, goods)
    # Annuity with missing values replaced by 5 % of the credit.
    annuity_filled = np.where(np.isnan(annuity), 0.05 * credit, annuity)
    # Standardised complete EXT_SOURCE_3.
    ext3_z = standardise(ext["EXT_SOURCE_3"])
    # Unscaled latent logit: the sum of the terms below.
    logit = (
        # EXT_SOURCE_3, saturating through tanh.
        w["ext3"] * 1.4 * np.tanh(1.2 * ext3_z)
        # EXT_SOURCE_2, saturating through tanh.
        + w["ext2"] * 1.4 * np.tanh(1.2 * standardise(ext["EXT_SOURCE_2"]))
        # EXT_SOURCE_1, linear.
        + w["ext1"] * standardise(ext["EXT_SOURCE_1"])
        # Log goods price (opposite sign to credit: the mark-up matters).
        + w["goods"] * standardise(np.log(goods_filled))
        # Log credit.
        + w["credit"] * standardise(np.log(credit))
        # Employment length.
        + w["employed"] * emp_term
        # Sentinel indicator.
        + w["sentinel"] * sentinel
        # Age.
        + w["age"] * age_std
        # Annuity-to-credit ratio (weight 0.0: no linear effect).
        + w["annuity_ratio"] * standardise(annuity_filled / credit)
        # Male indicator.
        + w["male"] * male
        # Days since ID publication.
        + w["id_publish"] * standardise(col["DAYS_ID_PUBLISH"]
                                        .astype(np.float64))
        # Higher-education indicator.
        + w["higher_ed"] * (col["NAME_EDUCATION_TYPE"] == "Higher education")
        # Married indicator.
        + w["married"] * (fam == "Married")
        # No-car indicator.
        + w["no_car"] * (~owns_car)
        # Document 3 provided.
        + w["doc3"] * col["FLAG_DOCUMENT_3"]
        # Days since the last phone change.
        + w["phone_change"] * standardise(phone_obs)
        # Car age for owners (missing set to 9 before standardising).
        + w["car_age"] * np.where(owns_car,
                                  standardise(np.nan_to_num(car_age, nan=9.0)),
                                  0.0)
        # Cash-loan indicator.
        + w["cash"] * (~revolving)
        # Quarterly enquiries, capped at 5.
        + w["req_qrt"] * np.minimum(qrt, 5.0)
        # City-adjusted region rating, centred on 2.
        + w["region_w_city"] * (col["REGION_RATING_CLIENT_W_CITY"] - 2.0)
        # 30-day circle defaults, capped at 3.
        + w["def30"] * np.minimum(np.nan_to_num(def30), 3.0)
        # Manual-occupation indicator.
        + w["manual_occ"] * manual_occ
        # Very low EXT_SOURCE_3 (z below -1).
        + w["ext3_low"] * (ext3_z < -1.0)
        # Young men (under 30).
        + w["young_male"] * (male & (age_years < 30.0))
        # Credit-to-goods ratio above 1.25.
        + w["ratio_step"] * ((credit / goods_filled) > 1.25)
        # EXT_SOURCE_3 x EXT_SOURCE_2 interaction, clipped to [-3, 3].
        + w["ext_interaction"] * np.clip(
            ext3_z * standardise(ext["EXT_SOURCE_2"]), -3.0, 3.0)
        # U-shaped log-income effect, clipped to [0, 6].
        + w["income_u"] * np.clip(standardise(np.log(income)) ** 2,
                                  0.0, 6.0)
        # U-shaped annuity-ratio effect, clipped to [0, 6].
        + w["annuity_u"] * np.clip(standardise(annuity_filled / credit)
                                   ** 2, 0.0, 6.0)
        # Inverted-U loan-size effect, shared by goods price and credit.
        - w["loan_hump"] * np.clip(standardise(
            np.log(goods_filled) + np.log(credit)) ** 2, 0.0, 6.0))
    # Separate label stream (0, 1), so features do not depend on it.
    label_rng = child_rng(STREAM_HOME_CREDIT, 1)
    # Exactly 24,825 positives from the scaled logit plus logistic noise.
    target = logistic_labels(signal_scale * logit, N_POS, label_rng)
    # Store TARGET.
    col["TARGET"] = target

    # Assemble the frame in canonical column order.
    frame = pd.DataFrame({name: col[name] for name in COLUMNS})
    # Integer columns: numeric integers, flags, key and label.
    for name in INT_NUMERIC_COLUMNS + BINARY_FLAG_COLUMNS + [
            "SK_ID_CURR", "TARGET"]:
        # Cast to int64.
        frame[name] = frame[name].astype(np.int64)
    # Text columns.
    for name in OBJECT_COLUMNS:
        # Cast to object.
        frame[name] = frame[name].astype(object)
    # Every remaining column is float64.
    float_cols = [c for c in COLUMNS if c not in OBJECT_COLUMNS
                  + INT_NUMERIC_COLUMNS + BINARY_FLAG_COLUMNS
                  + ["SK_ID_CURR", "TARGET"]]
    # Cast the float columns.
    for name in float_cols:
        # Cast to float64.
        frame[name] = frame[name].astype(np.float64)
    # Diagnostics recorded in the manifest.
    info: Dict[str, object] = {
        "signal_scale": signal_scale,
        "latent_logit_sd": float(np.std(signal_scale * logit)),
        "n_float64": len(float_cols),
        "n_int64_numeric": len(INT_NUMERIC_COLUMNS)}
    # Return the frame and its diagnostics.
    return frame, info
