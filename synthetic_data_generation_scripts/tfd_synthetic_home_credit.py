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

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from tfd_synthetic_common import (
    STREAM_HOME_CREDIT, allocate_by_score, child_rng, exact_shuffle,
    largest_remainder, logistic_labels, round_half, standardise, top_k)

# --------------------------------------------------------------------------
# Specification constants (study_revised_inputs, inputs i and 0X02)
# --------------------------------------------------------------------------
N_ROWS: int = 307_511
N_POS: int = 24_825
N_SENTINEL: int = 55_374
SENTINEL_VALUE: int = 365_243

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

OBJECT_COLUMNS: List[str] = [
    "NAME_CONTRACT_TYPE", "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY",
    "NAME_TYPE_SUITE", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE",
    "WEEKDAY_APPR_PROCESS_START", "ORGANIZATION_TYPE", "FONDKAPREMONT_MODE",
    "HOUSETYPE_MODE", "WALLSMATERIAL_MODE", "EMERGENCYSTATE_MODE"]

BINARY_FLAG_COLUMNS: List[str] = (
    ["FLAG_MOBIL", "FLAG_EMP_PHONE", "FLAG_WORK_PHONE", "FLAG_CONT_MOBILE",
     "FLAG_PHONE", "FLAG_EMAIL", "REG_REGION_NOT_LIVE_REGION",
     "REG_REGION_NOT_WORK_REGION", "LIVE_REGION_NOT_WORK_REGION",
     "REG_CITY_NOT_LIVE_CITY", "REG_CITY_NOT_WORK_CITY",
     "LIVE_CITY_NOT_WORK_CITY"]
    + [f"FLAG_DOCUMENT_{k}" for k in range(2, 22)])

INT_NUMERIC_COLUMNS: List[str] = [
    "CNT_CHILDREN", "DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_ID_PUBLISH",
    "REGION_RATING_CLIENT", "REGION_RATING_CLIENT_W_CITY",
    "HOUR_APPR_PROCESS_START"]

# Canonical category counts. Each block sums to 307,511 (asserted).
COUNTS: Dict[str, Dict[str, int]] = {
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

# Exact missing counts of the remaining columns.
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

    Raises
    ------
    AssertionError
        If a table does not sum to the expected total.
    """
    for name, table in COUNTS.items():
        assert sum(table.values()) == N_ROWS, name
    assert sum(OCCUPATION_SKILL_ORDER.values()) + N_OCCUPATION_MISSING \
        == N_ROWS
    for name, (miss, table) in BUILDING_CATEGORICALS.items():
        assert miss + sum(table.values()) == N_ROWS, name
    assert len(COLUMNS) == 122 and len(set(COLUMNS)) == 122
    assert len(OBJECT_COLUMNS) == 16
    assert len(BINARY_FLAG_COLUMNS) == 32
    assert len(ORGANIZATION_WEIGHTS) == 57


def generate_home_credit(signal_scale: float = DEFAULT_SIGNAL_SCALE
                         ) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Generate the synthetic ``application_train`` frame.

    Parameters
    ----------
    signal_scale : float, default ``DEFAULT_SIGNAL_SCALE``
        Multiplier on the latent logit; the calibrated value is stored
        in the generation manifest.

    Returns
    -------
    frame : pandas.DataFrame
        307,511 x 122 frame in canonical column order and dtypes.
    info : dict
        Generation diagnostics (latent logit summary, signal scale).
    """
    _assert_block_sums()
    n = N_ROWS
    rng = child_rng(STREAM_HOME_CREDIT, 0)
    z_soc, z_stab, z_reg, z_mob, z_bld, z_size = rng.standard_normal((6, n))
    col: Dict[str, np.ndarray] = {}

    # Key: unique, sorted, non-contiguous ids in the canonical range.
    ids = rng.choice(np.arange(100_002, 456_256), size=n, replace=False)
    col["SK_ID_CURR"] = np.sort(ids).astype(np.int64)

    # Age and the sentinel population (pensioners and unemployed).
    age_days = np.rint(7_489 + (25_229 - 7_489)
                       * rng.beta(1.7, 1.8, n)).astype(np.int64)
    age_years = age_days / 365.25
    sentinel = top_k((age_years - 58.0) / 2.5 + rng.logistic(size=n),
                     N_SENTINEL)
    age_std = standardise(age_years)

    # Gender (pensioners skew female), exact counts.
    g_score = 0.6 * sentinel + rng.standard_normal(n)
    gender = allocate_by_score(g_score, ["F", "M", "XNA"],
                               [202_448, 105_059, 4])
    male = gender == "M"
    col["CODE_GENDER"] = gender

    # Income type: sentinel rows are Pensioner / Unemployed.
    income_type = np.full(n, None, dtype=object)
    sent_idx = np.flatnonzero(sentinel)
    unemployed = rng.choice(sent_idx, size=22, replace=False)
    income_type[sentinel] = "Pensioner"
    income_type[unemployed] = "Unemployed"
    rest = ~sentinel
    pick = top_k(age_years, 10, rest)
    income_type[pick] = "Pensioner"
    rest &= ~pick
    pick = top_k(-age_years, 18, rest)
    income_type[pick] = "Student"
    rest &= ~pick
    pick = top_k(rng.random(n), 5, rest & (gender == "F"))
    income_type[pick] = "Maternity leave"
    rest &= ~pick
    pick = top_k(z_soc, 10, rest)
    income_type[pick] = "Businessman"
    rest &= ~pick
    alloc = allocate_by_score(0.5 * z_soc + rng.standard_normal(n),
                              ["Commercial associate", "State servant",
                               "Working"], [71_617, 21_703, 158_774], rest)
    income_type[rest] = alloc[rest]
    col["NAME_INCOME_TYPE"] = income_type

    # Education follows socio-economic status.
    edu = COUNTS["NAME_EDUCATION_TYPE"]
    col["NAME_EDUCATION_TYPE"] = allocate_by_score(
        z_soc + 0.6 * rng.standard_normal(n), list(edu), list(edu.values()))

    # Family status, allocated sequentially by life-stage scores.
    fam = np.full(n, None, dtype=object)
    free = np.ones(n, dtype=bool)
    for label, cnt, score in (
            ("Unknown", 2, rng.random(n)),
            ("Widow", 16_088, 1.5 * age_std + 1.0 * (gender == "F")
             + rng.standard_normal(n)),
            ("Single / not married", 45_444, -1.2 * age_std - 0.5 * z_stab
             + rng.standard_normal(n)),
            ("Separated", 19_770, -z_stab + rng.standard_normal(n)),
            ("Civil marriage", 29_775, -0.3 * z_stab
             + rng.standard_normal(n))):
        pick = top_k(score, cnt, free)
        fam[pick] = label
        free &= ~pick
    fam[free] = "Married"
    assert int(free.sum()) == 196_432
    col["NAME_FAMILY_STATUS"] = fam
    partnered = np.isin(fam, ["Married", "Civil marriage"])

    # Children: partnered, mid-life applicants have more.
    ch = COUNTS["CNT_CHILDREN"]
    child_score = (1.0 * partnered - np.abs(age_years - 37.0) / 10.0
                   - 1.5 * sentinel + rng.standard_normal(n))
    col["CNT_CHILDREN"] = allocate_by_score(
        child_score, list(ch), list(ch.values())).astype(np.int64)
    fam_members = (col["CNT_CHILDREN"] + 1 + partnered).astype(np.float64)
    fam_members[rng.choice(n, MISSING_COUNTS["CNT_FAM_MEMBERS"],
                           replace=False)] = np.nan
    col["CNT_FAM_MEMBERS"] = fam_members

    # Car ownership and car age.
    car = allocate_by_score(0.6 * z_soc + 0.6 * male
                            + rng.standard_normal(n), ["Y", "N"],
                            [104_587, 202_924])
    col["FLAG_OWN_CAR"] = car
    owns_car = car == "Y"
    car_age = np.floor(rng.gamma(1.8, 6.0, n))
    spike = rng.random(n) < 0.024
    car_age[spike] = rng.choice([64.0, 65.0], size=int(spike.sum()))
    car_age = np.clip(car_age, 0.0, 91.0)
    car_age[~owns_car] = np.nan
    car_age[top_k(rng.random(n), 5, owns_car)] = np.nan
    col["OWN_CAR_AGE"] = car_age

    col["FLAG_OWN_REALTY"] = allocate_by_score(
        0.5 * age_std + rng.standard_normal(n), ["Y", "N"],
        [213_312, 94_199])
    contract = allocate_by_score(
        -0.3 * age_std + rng.standard_normal(n),
        ["Revolving loans", "Cash loans"], [29_279, 278_232])
    col["NAME_CONTRACT_TYPE"] = contract
    revolving = contract == "Revolving loans"

    # Income, rounded to the 2,250 grid typical of the source.
    log_inc = (11.9 + 0.35 * z_soc + 0.15 * male - 0.2 * sentinel
               + 0.35 * rng.standard_normal(n))
    income = np.maximum(np.round(np.exp(log_inc) / 2_250.0) * 2_250.0,
                        25_650.0)
    col["AMT_INCOME_TOTAL"] = income

    # Cash loans: goods price, credit add-on ratio, annuity by term.
    goods = np.round(np.exp(12.9 + 0.5 * (np.log(income) - 11.9)
                            + 0.5 * rng.standard_normal(n)) / 4_500.0)
    goods = np.clip(goods * 4_500.0, 40_500.0, 4_050_000.0)
    flat = rng.random(n) < 0.30
    ratio = np.where(flat, 1.0, 1.0 + np.minimum(rng.gamma(2.0, 0.06, n),
                                                 0.6))
    credit = np.clip(round_half(goods * ratio), 45_000.0, 4_050_000.0)
    credit = np.maximum(credit, goods)
    term = rng.choice([12, 18, 24, 30, 36, 48, 60], size=n,
                      p=[0.12, 0.08, 0.22, 0.08, 0.20, 0.15, 0.15])
    rate = np.clip(0.20 - 0.03 * z_soc + 0.03 * rng.standard_normal(n),
                   0.08, 0.36) / 12.0
    annuity = credit * rate / (1.0 - (1.0 + rate) ** (-term))

    # Revolving loans: fixed limits, annuity = 5 % of the limit.
    limits = np.array([135_000, 180_000, 202_500, 225_000, 270_000,
                       315_000, 337_500, 360_000, 405_000, 450_000,
                       495_000, 540_000, 585_000, 630_000, 675_000,
                       720_000, 810_000, 900_000, 1_350_000],
                      dtype=np.float64)
    lim_pos = np.clip(np.rint(np.interp(
        stats.norm.cdf(0.8 * z_soc + 0.6 * rng.standard_normal(n)),
        [0.0, 1.0], [0, limits.size - 1])), 0, limits.size - 1)
    rev_limit = limits[lim_pos.astype(np.int64)]
    credit = np.where(revolving, rev_limit, credit)
    goods = np.where(revolving, rev_limit, goods)
    annuity = np.where(revolving, 0.05 * rev_limit, annuity)
    annuity = np.clip(round_half(annuity), 1_615.5, 258_025.5)
    goods = goods.astype(np.float64)
    goods[top_k(rng.random(n), MISSING_COUNTS["AMT_GOODS_PRICE"],
                revolving)] = np.nan
    annuity[top_k(rng.random(n), MISSING_COUNTS["AMT_ANNUITY"],
                  ~revolving)] = np.nan
    col["AMT_CREDIT"] = credit
    col["AMT_GOODS_PRICE"] = goods
    col["AMT_ANNUITY"] = annuity

    suite = COUNTS["NAME_TYPE_SUITE"]
    col["NAME_TYPE_SUITE"] = exact_shuffle(rng, list(suite),
                                           list(suite.values()))
    housing = COUNTS["NAME_HOUSING_TYPE"]
    col["NAME_HOUSING_TYPE"] = allocate_by_score(
        0.8 * age_std + rng.standard_normal(n), list(housing),
        list(housing.values()))

    # Region ratings and the 81-value population grid.
    rr = COUNTS["REGION_RATING_CLIENT"]
    col["REGION_RATING_CLIENT"] = allocate_by_score(
        z_reg, list(rr), list(rr.values())).astype(np.int64)
    rrw = COUNTS["REGION_RATING_CLIENT_W_CITY"]
    col["REGION_RATING_CLIENT_W_CITY"] = allocate_by_score(
        z_reg + 0.35 * rng.standard_normal(n), list(rrw),
        list(rrw.values())).astype(np.int64)
    grid = np.round(np.geomspace(0.00029, 0.072508, 81), 6)
    bin_counts = largest_remainder(n - 81, rng.dirichlet(np.full(81, 0.6)))
    bin_counts += 1
    col["REGION_POPULATION_RELATIVE"] = allocate_by_score(
        z_reg + 0.5 * rng.standard_normal(n), list(grid[::-1]),
        list(bin_counts[::-1])).astype(np.float64)

    # Day offsets; DAYS_EMPLOYED keeps the 365243 sentinel in place.
    col["DAYS_BIRTH"] = -age_days
    emp_years = rng.gamma(1.3, 4.2, n) * np.exp(0.3 * z_stab)
    emp_years = np.minimum(emp_years, 0.95 * (age_years - 18.0))
    days_emp = -np.floor(emp_years * 365.25).astype(np.int64)
    days_emp = np.clip(days_emp, -17_912, 0)
    days_emp[sentinel] = SENTINEL_VALUE
    col["DAYS_EMPLOYED"] = days_emp.astype(np.int64)
    reg_span = np.maximum(age_days - 16 * 365, 0)
    col["DAYS_REGISTRATION"] = np.maximum(
        -np.floor(rng.beta(1.1, 2.2, n) * reg_span), -24_672.0)
    id_span = np.minimum(7_197, np.maximum(age_days - 14 * 365, 1))
    col["DAYS_ID_PUBLISH"] = -np.floor(
        rng.beta(1.6, 1.3, n) * id_span).astype(np.int64)
    phone = np.where(rng.random(n) < 0.12, 0.0,
                     -np.minimum(np.floor(rng.gamma(1.1, 870.0, n)),
                                 4_292.0))
    phone[rng.choice(n, MISSING_COUNTS["DAYS_LAST_PHONE_CHANGE"],
                     replace=False)] = np.nan
    col["DAYS_LAST_PHONE_CHANGE"] = phone

    # Contact flags (employer phone absent for the sentinel rows).
    for flag in ("FLAG_MOBIL", "FLAG_CONT_MOBILE"):
        col[flag] = top_k(rng.random(n), FLAG_ONES[flag]).astype(np.int64)
    emp_zero = sentinel | top_k(rng.random(n),
                                N_EMP_PHONE_ZERO - N_SENTINEL, ~sentinel)
    col["FLAG_EMP_PHONE"] = (~emp_zero).astype(np.int64)
    col["FLAG_WORK_PHONE"] = top_k(
        rng.random(n), FLAG_ONES["FLAG_WORK_PHONE"],
        ~emp_zero).astype(np.int64)
    col["FLAG_PHONE"] = top_k(0.5 * age_std + rng.standard_normal(n),
                              FLAG_ONES["FLAG_PHONE"]).astype(np.int64)
    col["FLAG_EMAIL"] = top_k(0.5 * z_soc - 0.3 * age_std
                              + rng.standard_normal(n),
                              FLAG_ONES["FLAG_EMAIL"]).astype(np.int64)

    # Occupation: all sentinel rows plus 41,017 others are missing.
    occ_missing = sentinel | top_k(rng.random(n),
                                   N_OCCUPATION_MISSING - N_SENTINEL,
                                   ~sentinel)
    occ = allocate_by_score(z_soc + 0.7 * rng.standard_normal(n),
                            list(OCCUPATION_SKILL_ORDER),
                            list(OCCUPATION_SKILL_ORDER.values()),
                            ~occ_missing)
    col["OCCUPATION_TYPE"] = occ
    manual_occ = np.isin(occ, ["Laborers", "Drivers", "Low-skill Laborers",
                               "Cleaning staff", "Cooking staff",
                               "Waiters/barmen staff", "Security staff"])

    # Employer type: XNA exactly on the sentinel rows.
    org = np.full(n, "XNA", dtype=object)
    org_counts = largest_remainder(n - N_SENTINEL,
                                   list(ORGANIZATION_WEIGHTS.values()))
    org[~sentinel] = exact_shuffle(rng, list(ORGANIZATION_WEIGHTS),
                                   org_counts)
    col["ORGANIZATION_TYPE"] = org

    wd = COUNTS["WEEKDAY_APPR_PROCESS_START"]
    col["WEEKDAY_APPR_PROCESS_START"] = exact_shuffle(rng, list(wd),
                                                      list(wd.values()))
    col["HOUR_APPR_PROCESS_START"] = np.clip(
        np.rint(rng.normal(12.06, 3.27, n)), 0, 23).astype(np.int64)

    # Address-mismatch flags share a mobility latent.
    worker = ~sentinel
    for flag, w_only in (("REG_REGION_NOT_LIVE_REGION", False),
                         ("REG_REGION_NOT_WORK_REGION", True),
                         ("LIVE_REGION_NOT_WORK_REGION", True),
                         ("REG_CITY_NOT_LIVE_CITY", False),
                         ("REG_CITY_NOT_WORK_CITY", True),
                         ("LIVE_CITY_NOT_WORK_CITY", True)):
        elig = worker if w_only else None
        score = z_mob + 0.8 * rng.standard_normal(n)
        col[flag] = top_k(score, FLAG_ONES[flag], elig).astype(np.int64)

    # External bureau scores (latent values drive the label).
    e_lat = rng.multivariate_normal(
        np.zeros(3), [[1.0, 0.20, 0.20], [0.20, 1.0, 0.15],
                      [0.20, 0.15, 1.0]], size=n)
    e1 = 0.0146 + (0.963 - 0.0146) * stats.beta.ppf(
        stats.norm.cdf(0.75 * e_lat[:, 0] + 0.55 * age_std
                       + 0.25 * z_soc), 2.0, 2.0)
    e2 = 0.855 * stats.beta.ppf(
        stats.norm.cdf(0.90 * e_lat[:, 1] + 0.30 * z_soc), 3.0, 2.0)
    e3 = 0.0005 + (0.896 - 0.0005) * stats.beta.ppf(
        stats.norm.cdf(0.92 * e_lat[:, 2] + 0.20 * age_std
                       + 0.10 * z_stab), 2.4, 1.8)
    ext = {"EXT_SOURCE_1": np.round(e1, 12), "EXT_SOURCE_2": np.round(e2, 6),
           "EXT_SOURCE_3": np.round(e3, 6)}
    for name, arr in ext.items():
        obs = arr.copy()
        obs[rng.choice(n, MISSING_COUNTS[name], replace=False)] = np.nan
        col[name] = obs

    # Building block: one presence ranking, nested exact missing masks.
    presence = -(0.9 * z_bld + 0.3 * z_reg)
    base_mean = {"APARTMENTS": 0.117, "BASEMENTAREA": 0.088,
                 "COMMONAREA": 0.045, "LANDAREA": 0.066,
                 "LIVINGAPARTMENTS": 0.101, "LIVINGAREA": 0.107,
                 "NONLIVINGAPARTMENTS": 0.009, "NONLIVINGAREA": 0.028}
    for stat in BUILDING_STATS:
        miss = top_k(presence + 0.15 * rng.standard_normal(n),
                     BUILDING_MISSING[stat])
        if stat in base_mean:
            avg = base_mean[stat] * np.exp(
                0.55 * z_size + 0.45 * rng.standard_normal(n) - 0.25)
        elif stat == "YEARS_BEGINEXPLUATATION":
            avg = 0.995 - np.abs(rng.normal(0.0, 0.025, n))
        elif stat == "YEARS_BUILD":
            avg = rng.beta(15.0, 5.0, n)
        elif stat in ("FLOORSMAX", "FLOORSMIN"):
            floors = np.clip(np.rint(np.exp(1.6 + 0.45 * z_size
                                            + 0.35 * rng.standard_normal(
                                                n))), 0, 24)
            avg = floors / 24.0 if stat == "FLOORSMAX" else \
                np.maximum(floors - rng.integers(0, 3, n), 0) / 24.0
        elif stat == "ELEVATORS":
            avg = np.clip(np.rint(np.exp(0.6 + 0.6 * z_size)
                                  * rng.random(n) * 2), 0, 25) / 25.0
        else:
            avg = np.clip(np.rint(np.exp(1.2 + 0.4 * z_size
                                         + 0.3 * rng.standard_normal(n))),
                          1, 29) / 29.0
        avg = np.round(np.clip(avg, 0.0, 1.0), 4)
        medi = np.round(np.clip(avg * np.exp(np.where(
            rng.random(n) < 0.7, 0.0, 0.08 * rng.standard_normal(n))),
            0.0, 1.0), 4)
        mode = np.round(np.clip(avg + rng.normal(0.0, 0.01, n), 0.0, 1.0),
                        4)
        for suffix, arr in (("AVG", avg), ("MODE", mode), ("MEDI", medi)):
            out = arr.astype(np.float64)
            out[miss] = np.nan
            col[f"{stat}_{suffix}"] = out
    total_area = np.round(np.clip(0.103 * np.exp(
        0.55 * z_size + 0.4 * rng.standard_normal(n) - 0.2), 0.0, 1.0), 4)
    total_area[top_k(presence + 0.15 * rng.standard_normal(n),
                     MISSING_COUNTS["TOTALAREA_MODE"])] = np.nan
    col["TOTALAREA_MODE"] = total_area
    for name, (miss_cnt, table) in BUILDING_CATEGORICALS.items():
        miss = top_k(presence + 0.15 * rng.standard_normal(n), miss_cnt)
        vals = np.full(n, None, dtype=object)
        vals[~miss] = exact_shuffle(rng, list(table), list(table.values()))
        col[name] = vals

    # Social circle (shared mask).
    obs30 = rng.negative_binomial(0.7, 0.33, n).astype(np.float64)
    obs60 = obs30 + (rng.random(n) < 0.005) * rng.integers(-1, 2, n)
    obs60 = np.maximum(obs60, 0.0)
    def30 = rng.binomial(obs30.astype(np.int64), 0.10).astype(np.float64)
    def60 = rng.binomial(def30.astype(np.int64), 0.70).astype(np.float64)
    soc_miss = rng.choice(n, MISSING_COUNTS["SOCIAL_CIRCLE"], replace=False)
    for name, arr in (("OBS_30_CNT_SOCIAL_CIRCLE", obs30),
                      ("DEF_30_CNT_SOCIAL_CIRCLE", def30),
                      ("OBS_60_CNT_SOCIAL_CIRCLE", obs60),
                      ("DEF_60_CNT_SOCIAL_CIRCLE", def60)):
        arr = arr.copy()
        arr[soc_miss] = np.nan
        col[name] = arr

    # Document flags; document 3 only on cash loans.
    for k in range(2, 22):
        name = f"FLAG_DOCUMENT_{k}"
        elig = ~revolving if k == 3 else None
        col[name] = top_k(rng.random(n), FLAG_ONES[name], elig).astype(
            np.int64)

    # Bureau enquiries (shared mask).
    req_miss = rng.choice(n, MISSING_COUNTS["AMT_REQ_CREDIT_BUREAU"],
                          replace=False)
    req = {
        "AMT_REQ_CREDIT_BUREAU_HOUR": rng.binomial(1, 0.0053, n),
        "AMT_REQ_CREDIT_BUREAU_DAY": rng.binomial(1, 0.0048, n),
        "AMT_REQ_CREDIT_BUREAU_WEEK": rng.binomial(2, 0.016, n),
        "AMT_REQ_CREDIT_BUREAU_MON": rng.negative_binomial(0.25, 0.48, n),
        "AMT_REQ_CREDIT_BUREAU_QRT": rng.negative_binomial(0.45, 0.62, n),
        "AMT_REQ_CREDIT_BUREAU_YEAR": rng.negative_binomial(1.2, 0.39, n)}
    for name, arr in req.items():
        arr = arr.astype(np.float64)
        arr[req_miss] = np.nan
        col[name] = arr

    # ---- Latent logit for TARGET (Figure 9 drivers) ----------------------
    w = LOGIT_WEIGHTS
    emp_term = np.where(sentinel, 0.0, standardise(np.log1p(emp_years)))
    phone_obs = np.nan_to_num(phone, nan=np.nanmedian(phone))
    qrt = np.nan_to_num(req["AMT_REQ_CREDIT_BUREAU_QRT"].astype(np.float64))
    goods_filled = np.where(np.isnan(goods), credit, goods)
    annuity_filled = np.where(np.isnan(annuity), 0.05 * credit, annuity)
    ext3_z = standardise(ext["EXT_SOURCE_3"])
    logit = (
        w["ext3"] * 1.4 * np.tanh(1.2 * ext3_z)
        + w["ext2"] * 1.4 * np.tanh(1.2 * standardise(ext["EXT_SOURCE_2"]))
        + w["ext1"] * standardise(ext["EXT_SOURCE_1"])
        + w["goods"] * standardise(np.log(goods_filled))
        + w["credit"] * standardise(np.log(credit))
        + w["employed"] * emp_term
        + w["sentinel"] * sentinel
        + w["age"] * age_std
        + w["annuity_ratio"] * standardise(annuity_filled / credit)
        + w["male"] * male
        + w["id_publish"] * standardise(col["DAYS_ID_PUBLISH"]
                                        .astype(np.float64))
        + w["higher_ed"] * (col["NAME_EDUCATION_TYPE"] == "Higher education")
        + w["married"] * (fam == "Married")
        + w["no_car"] * (~owns_car)
        + w["doc3"] * col["FLAG_DOCUMENT_3"]
        + w["phone_change"] * standardise(phone_obs)
        + w["car_age"] * np.where(owns_car,
                                  standardise(np.nan_to_num(car_age, nan=9.0)),
                                  0.0)
        + w["cash"] * (~revolving)
        + w["req_qrt"] * np.minimum(qrt, 5.0)
        + w["region_w_city"] * (col["REGION_RATING_CLIENT_W_CITY"] - 2.0)
        + w["def30"] * np.minimum(np.nan_to_num(def30), 3.0)
        + w["manual_occ"] * manual_occ
        + w["ext3_low"] * (ext3_z < -1.0)
        + w["young_male"] * (male & (age_years < 30.0))
        + w["ratio_step"] * ((credit / goods_filled) > 1.25)
        + w["ext_interaction"] * np.clip(
            ext3_z * standardise(ext["EXT_SOURCE_2"]), -3.0, 3.0)
        + w["income_u"] * np.clip(standardise(np.log(income)) ** 2,
                                  0.0, 6.0)
        + w["annuity_u"] * np.clip(standardise(annuity_filled / credit)
                                   ** 2, 0.0, 6.0)
        # Inverted-U loan-size effect, shared by goods price and credit.
        - w["loan_hump"] * np.clip(standardise(
            np.log(goods_filled) + np.log(credit)) ** 2, 0.0, 6.0))
    label_rng = child_rng(STREAM_HOME_CREDIT, 1)
    target = logistic_labels(signal_scale * logit, N_POS, label_rng)
    col["TARGET"] = target

    frame = pd.DataFrame({name: col[name] for name in COLUMNS})
    for name in INT_NUMERIC_COLUMNS + BINARY_FLAG_COLUMNS + [
            "SK_ID_CURR", "TARGET"]:
        frame[name] = frame[name].astype(np.int64)
    for name in OBJECT_COLUMNS:
        frame[name] = frame[name].astype(object)
    float_cols = [c for c in COLUMNS if c not in OBJECT_COLUMNS
                  + INT_NUMERIC_COLUMNS + BINARY_FLAG_COLUMNS
                  + ["SK_ID_CURR", "TARGET"]]
    for name in float_cols:
        frame[name] = frame[name].astype(np.float64)
    info = {"signal_scale": signal_scale,
            "latent_logit_sd": float(np.std(signal_scale * logit)),
            "n_float64": len(float_cols),
            "n_int64_numeric": len(INT_NUMERIC_COLUMNS)}
    return frame, info
