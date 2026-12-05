"""
Synthetic replicas of the IEEE-CIS ``train_transaction.csv`` and
``train_identity.csv`` tables.

The transaction table has the canonical 394 columns in block order
(5 + 6 + 2 + 2 + 2 + 14 + 15 + 9 + 339), 590,540 rows and exactly
20,663 frauds. The identity table has the canonical 41 columns
(23 float64, 17 object, 1 int64) and exactly 144,233 rows, so the
coverage is 144,233 / 590,540 = 0.24425 and the left-outer join on
``TransactionID`` is 590,540 x 434.

Transactions belong to synthetic card holders ("users"). A user-level
fraud propensity drives the label and leaves noisy traces in the
observable features (e-mail domain, card type, account age, counting
and Vesta blocks, device), which is what lets tree ensembles beat the
linear baseline as they do on the source data.

Every value is synthetic. Nothing here is drawn from, or is a copy of,
the Kaggle files.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from tfd_synthetic_common import (
    STREAM_IEEE, allocate_by_score, child_rng, ensure_level_coverage,
    largest_remainder, logistic_labels, standardise, top_k)

# --------------------------------------------------------------------------
# Specification constants (study_revised_inputs, inputs ii-iii and 0X02)
# --------------------------------------------------------------------------
N_TX: int = 590_540
N_POS: int = 20_663
N_ID: int = 144_233
TID_FIRST: int = 2_987_000
TID_LAST: int = 3_577_539
DT_FIRST: int = 86_400
DT_LAST: int = 15_811_131
AMT_MIN: float = 0.251
AMT_MAX: float = 31_937.391
N_USERS: int = 200_000

# ProductCD: W modal at 88.9 %; the rest split in canonical proportion.
N_PRODUCT_W: int = round(0.889 * N_TX)
NON_W_WEIGHTS: Dict[str, int] = {"C": 68_519, "R": 37_699, "H": 33_024,
                                 "S": 11_628}

COLUMNS_TX: List[str] = (
    ["TransactionID", "isFraud", "TransactionDT", "TransactionAmt",
     "ProductCD", "card1", "card2", "card3", "card4", "card5", "card6",
     "addr1", "addr2", "dist1", "dist2", "P_emaildomain", "R_emaildomain"]
    + [f"C{i}" for i in range(1, 15)]
    + [f"D{i}" for i in range(1, 16)]
    + [f"M{i}" for i in range(1, 10)]
    + [f"V{i}" for i in range(1, 340)])
OBJECT_COLUMNS_TX: List[str] = (
    ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"]
    + [f"M{i}" for i in range(1, 10)])
INT_COLUMNS_TX: List[str] = ["TransactionID", "isFraud", "TransactionDT",
                             "card1"]

COLUMNS_ID: List[str] = (["TransactionID"]
                         + [f"id_{k:02d}" for k in range(1, 39)]
                         + ["DeviceType", "DeviceInfo"])
FLOAT_COLUMNS_ID: List[str] = [
    "id_01", "id_02", "id_03", "id_04", "id_05", "id_06", "id_07", "id_08",
    "id_09", "id_10", "id_11", "id_13", "id_14", "id_17", "id_18", "id_19",
    "id_20", "id_21", "id_22", "id_24", "id_25", "id_26", "id_32"]
OBJECT_COLUMNS_ID: List[str] = [
    "id_12", "id_15", "id_16", "id_23", "id_27", "id_28", "id_29", "id_30",
    "id_31", "id_33", "id_34", "id_35", "id_36", "id_37", "id_38",
    "DeviceType", "DeviceInfo"]

# Exact distinct-level targets of the high-cardinality columns.
N_CARD1, N_CARD2, N_CARD3, N_CARD5 = 13_553, 500, 118, 233
N_ADDR1, N_ADDR2 = 331, 74
N_DEVICEINFO, N_ID30, N_ID31, N_ID33 = 1_786, 132, 164, 260

# Transaction-level missing shares (spec block "canonical missingness").
TX_MISSING: Dict[str, float] = {
    "addr": 0.111, "dist1": 0.593, "dist2": 0.936, "P_emaildomain": 0.160,
    "R_emaildomain": 0.650, "card2": 0.0151, "card3": 0.0027,
    "card4": 0.0027, "card5": 0.0072, "card6": 0.0027,
    "C1": 0.0, "C2": 0.0, "C3": 0.0, "C4": 0.008, "C5": 0.995,
    "C6": 0.014, "C7": 0.021, "C8": 0.029, "C9": 0.047, "C10": 0.033,
    "C11": 0.004, "C12": 0.038, "C13": 0.895, "C14": 0.898,
    "D1": 0.059, "D2": 0.107, "D3": 0.107, "D4": 0.174, "D5": 0.174,
    "D6": 0.235, "D7": 0.161, "D8": 0.516, "D9": 0.902, "D10": 0.047,
    "D11": 0.509, "D12": 0.860, "D13": 0.875, "D14": 0.890, "D15": 0.764,
    "M1": 0.0, "M2": 0.0, "M3": 0.0, "M4": 0.773, "M5": 0.773,
    "M6": 0.870, "M7": 0.890, "M8": 0.900, "M9": 0.920}

# Vesta groups: (first, last, missing share, identity-linked, fraud
# loading, amount-type columns within the group).
V_GROUPS: List[Tuple[int, int, float, bool, float, Tuple[int, int]]] = [
    (1, 11, 0.000, False, 0.10, (0, -1)),
    (12, 34, 0.002, False, 0.45, (0, -1)),
    (35, 52, 0.286, False, 0.35, (0, -1)),
    (53, 74, 0.131, False, 0.55, (0, -1)),
    (75, 94, 0.151, False, 0.55, (0, -1)),
    (95, 137, 0.0005, False, 0.15, (126, 137)),
    (138, 166, 0.861, True, 0.30, (159, 166)),
    (167, 216, 0.764, True, 0.70, (202, 216)),
    (217, 278, 0.779, True, 0.80, (263, 278)),
    (279, 306, 0.00003, False, 0.60, (306, 306)),
    (307, 321, 0.820, True, 0.40, (307, 321)),
    (322, 339, 0.861, True, 0.30, (331, 339)),
]

# Within-identity missing shares. Statements about ieee_id_raw are read
# as within-table shares, except DeviceType whose 83.5 % is stated for
# the joined frame: within = (0.835 - 0.75575) / 0.24425 = 0.3245.
ID_MISSING: Dict[str, float] = {
    "id_01": 0.0, "id_02": 0.023, "id_03": 0.993, "id_04": 0.993,
    "id_05": 0.993, "id_06": 0.993, "id_07": 0.993, "id_08": 0.993,
    "id_09": 0.480, "id_10": 0.480, "id_11": 0.750, "id_12": 0.0,
    "id_13": 0.750, "id_14": 0.750, "id_15": 0.023, "id_16": 0.103,
    "id_17": 0.034, "id_18": 0.750, "id_19": 0.034, "id_20": 0.034,
    "id_21": 0.965, "id_22": 0.965, "id_23": 0.965, "id_24": 0.965,
    "id_25": 0.965, "id_26": 0.965, "id_27": 0.965, "id_28": 0.023,
    "id_29": 0.023, "id_30": 0.462, "id_31": 0.027, "id_32": 0.750,
    "id_33": 0.492, "id_34": 0.461, "id_35": 0.0, "id_36": 0.0,
    "id_37": 0.0, "id_38": 0.0, "DeviceType": 0.3245,
    "DeviceInfo": 0.178}

EMAIL_DOMAINS: Dict[str, float] = {
    "gmail.com": 228_355, "yahoo.com": 100_934, "hotmail.com": 45_250,
    "anonymous.com": 36_998, "aol.com": 28_289, "comcast.net": 7_888,
    "icloud.com": 6_267, "outlook.com": 5_096, "msn.com": 4_092,
    "att.net": 4_033, "live.com": 3_041, "sbcglobal.net": 2_970,
    "verizon.net": 2_705, "ymail.com": 2_396, "bellsouth.net": 1_909,
    "yahoo.com.mx": 1_543, "me.com": 1_522, "cox.net": 1_393,
    "optonline.net": 1_011, "charter.net": 816, "live.com.mx": 749,
    "rocketmail.com": 664, "mail.com": 559, "earthlink.net": 514,
    "gmail": 496, "outlook.es": 438, "mac.com": 436, "juno.com": 322,
    "aim.com": 315, "hotmail.es": 305, "roadrunner.com": 305,
    "windstream.net": 305, "hotmail.fr": 295, "frontier.com": 280,
    "embarqmail.com": 260, "web.de": 240, "netzero.com": 230,
    "twc.com": 230, "prodigy.net.mx": 207, "centurylink.net": 205,
    "netzero.net": 196, "frontiernet.net": 195, "q.com": 189,
    "suddenlink.net": 175, "cfl.rr.com": 172, "sc.rr.com": 164,
    "cableone.net": 159, "gmx.de": 149, "yahoo.fr": 137, "yahoo.es": 134,
    "hotmail.co.uk": 112, "protonmail.com": 76, "yahoo.de": 74,
    "ptd.net": 68, "live.fr": 56, "yahoo.co.uk": 49, "hotmail.de": 43,
    "servicios-ta.com": 35, "yahoo.co.jp": 32, "scranton.edu": 2}
RISKY_DOMAINS: Dict[str, float] = {
    "anonymous.com": 0.9, "protonmail.com": 2.2, "mail.com": 1.6,
    "outlook.com": 0.9, "hotmail.com": 0.5, "outlook.es": 1.3,
    "gmail.com": 0.2, "aol.com": -0.3, "yahoo.com": -0.2}

LOGIT_WEIGHTS: Dict[str, float] = {
    "user": 0.5, "ring": 7.0, "C": 0.4, "S": 0.3, "H": 0.3, "R": 0.2,
    "new_account": 1.6, "burst": 1.6, "credit": 0.3, "risky_email": 0.3,
    "mismatch": 0.3, "amount_u": 0.5, "mobile": 0.15, "id15_new": 0.3,
    "risky_browser": 0.3, "far": 0.3, "m4_f": 0.2, "cents": 0.3,
    "intercept": 0.0}

# Fraud-ring fingerprint: share of ring W-transactions whose amount is
# drawn from a narrow band, and the extra Vesta-group shift for rings.
RING_AMOUNT_BAND: Tuple[float, float] = (117.0, 121.0)
RING_AMOUNT_SHARE: float = 0.85
RING_V_SHIFT: float = 2.0
# Share of card holders that belong to fraud rings.
RING_USER_SHARE: float = 0.015

# Calibrated multiplier on the latent logit (see SYNTHETIC_MANIFEST.json).
DEFAULT_SIGNAL_SCALE: float = 1.45


def _gumbel_choice(rng: np.random.Generator, log_w: np.ndarray,
                   tilt: np.ndarray, x: np.ndarray) -> np.ndarray:
    """
    Draw one category per row with row-specific tilts.

    Implements ``argmax_k(log_w[k] + tilt[k] * x_i + G_ik)`` with
    standard Gumbel noise ``G``, i.e. a softmax choice whose log-odds
    shift linearly with the row covariate ``x``.

    Parameters
    ----------
    rng : numpy.random.Generator
        Source of randomness.
    log_w : numpy.ndarray
        Base log-weights, shape ``(K,)``.
    tilt : numpy.ndarray
        Covariate slope per category, shape ``(K,)``.
    x : numpy.ndarray
        Row covariate, shape ``(n,)``.

    Returns
    -------
    numpy.ndarray
        int64 category index per row, shape ``(n,)``.
    """
    out = np.empty(x.shape[0], dtype=np.int64)
    step = 20_000
    for s in range(0, x.shape[0], step):
        xs = x[s:s + step, None]
        g = rng.gumbel(size=(xs.shape[0], log_w.shape[0]))
        out[s:s + step] = np.argmax(log_w[None, :] + tilt[None, :] * xs + g,
                                    axis=1)
    return out


def _zipf_weights(rng: np.random.Generator, k: int,
                  exponent: float) -> np.ndarray:
    """
    Shuffled Zipf popularity weights.

    Parameters
    ----------
    rng : numpy.random.Generator
        Source of randomness.
    k : int
        Number of levels.
    exponent : float
        Zipf exponent.

    Returns
    -------
    numpy.ndarray
        float64 weights summing to 1, randomly permuted.
    """
    w = 1.0 / np.arange(1, k + 1, dtype=np.float64) ** exponent
    rng.shuffle(w)
    return w / w.sum()


def _assign_with_coverage(rng: np.random.Generator, n: int,
                          levels: np.ndarray, weights: np.ndarray
                          ) -> np.ndarray:
    """
    Assign levels to ``n`` slots so that every level occurs at least once.

    Parameters
    ----------
    rng : numpy.random.Generator
        Source of randomness.
    n : int
        Number of slots, at least ``len(levels)``.
    levels : numpy.ndarray
        Level values.
    weights : numpy.ndarray
        Popularity weights for the slots beyond the first ``len(levels)``.

    Returns
    -------
    numpy.ndarray
        Array of length ``n`` drawn from ``levels``.
    """
    k = levels.shape[0]
    rest = rng.choice(k, size=n - k, p=weights)
    idx = np.concatenate([np.arange(k), rest])
    rng.shuffle(idx)
    return levels[idx]


def _mask_exact(rng: np.random.Generator, n: int, share: float,
                score: np.ndarray = None) -> np.ndarray:
    """
    Missing mask with ``round(share * n)`` True entries.

    Parameters
    ----------
    rng : numpy.random.Generator
        Source of randomness.
    n : int
        Rows.
    share : float
        Target missing share in [0, 1].
    score : numpy.ndarray, optional
        Rows with the highest score go missing first; random if omitted.

    Returns
    -------
    numpy.ndarray
        bool mask.
    """
    k = int(round(share * n))
    s = rng.random(n) if score is None else score
    return top_k(s, k)


def _device_vocabularies(rng: np.random.Generator
                         ) -> Dict[str, Dict[str, List[str]]]:
    """
    Build the synthetic OS, browser, resolution and device vocabularies.

    Returns
    -------
    dict
        ``{"id_30": {family: [levels]}, "id_31": ..., "id_33": ...,
        "DeviceInfo": ...}``; the union of each column's lists has the
        exact distinct count set by the module constants.
    """
    os_lv: Dict[str, List[str]] = {
        "windows": ["Windows 10", "Windows 7", "Windows 8.1", "Windows 8",
                    "Windows XP", "Windows Vista"],
        "ios": [], "mac": [], "android": [], "other": ["Linux", "other",
                                                       "func"]}
    for major, minors in ((9, 4), (10, 4), (11, 5), (12, 2)):
        for mi in range(minors):
            for patch in range(3):
                os_lv["ios"].append(f"iOS {major}.{mi}.{patch}")
    os_lv["ios"] = os_lv["ios"][:45]
    for mi in range(6, 15):
        for patch in range(5):
            os_lv["mac"].append(f"Mac OS X 10_{mi}_{patch}")
    os_lv["mac"] = os_lv["mac"][:34] + [f"Mac OS X 10.{m}" for m in
                                        range(9, 15)]
    for ver in ("4.4.2", "4.4.4", "5.0", "5.0.2", "5.1", "5.1.1", "6.0",
                "6.0.1", "7.0", "7.1.1", "7.1.2", "8.0.0", "8.1.0", "9"):
        os_lv["android"].append(f"Android {ver}")
    for k in range(24):
        os_lv["android"].append(f"Android {k % 6 + 4}.{k // 6}.{k % 3 + 3}")
    os_lv["android"] = list(dict.fromkeys(os_lv["android"]))[:38]
    total = sum(len(v) for v in os_lv.values())
    assert total == N_ID30, total

    br: Dict[str, List[str]] = {"windows": [], "mac": [], "ios": [],
                                "android": [], "other": []}
    for v in range(49, 72):
        br["windows"].append(f"chrome {v}.0")
        br["android"].append(f"chrome {v}.0 for android")
    br["windows"] += ["chrome generic", "ie 11.0 for desktop", "edge 13.0",
                      "edge 14.0", "edge 15.0", "edge 16.0", "edge 17.0",
                      "edge 18.0", "firefox generic"]
    br["windows"] += [f"firefox {v}.0" for v in range(47, 65)]
    br["windows"] += [f"opera {v}.0" for v in range(49, 57)]
    br["windows"] += ["opera generic", "palemoon", "maxthon", "waterfox",
                      "cyberfox", "seamonkey", "icedragon", "comodo", "iron",
                      "chromium", "Microsoft/Windows"]
    br["mac"] += [f"safari {v}.0" for v in range(9, 13)] + ["safari generic"]
    br["ios"] += [f"mobile safari {v}.0" for v in range(8, 13)]
    br["ios"] += ["mobile safari generic", "mobile safari UIWebView",
                  "chrome 63.0 for ios", "chrome 64.0 for ios",
                  "chrome 65.0 for ios", "chrome 66.0 for ios",
                  "chrome 67.0 for ios", "chrome 69.0 for ios",
                  "chrome 70.0 for ios", "chrome 71.0 for ios",
                  "firefox mobile 61.0", "firefox mobile 62.0",
                  "firefox mobile 63.0", "google", "facebook", "line"]
    br["ios"] += [f"google search application {v}.0" for v in range(48, 66)]
    br["android"] += ["chrome generic for android", "android webview 4.0",
                      "android browser 4.0", "android", "Samsung/SM-G532M",
                      "Samsung/SCH", "samsung browser generic",
                      "ZTE/Blade", "Nokia/Lumia", "BLU/Dash", "LG/K-200",
                      "Cherry", "Lanix/Ilium", "Inco/Minion", "M4Tel/M4",
                      "Generic/Android", "uc", "puffin", "silk"]
    br["android"] += [f"samsung browser {v}" for v in
                      ("3.3", "4.0", "4.2", "5.2", "5.4", "6.2", "6.4",
                       "7.0", "7.2", "7.4", "8.2", "9.0")]
    br["other"] += ["Mozilla/Firefox", "aol", "rv:11.0", "other",
                    "ie 11.0 for tablet"]
    seen: set = set()
    for f in br:
        br[f] = [b for b in br[f] if not (b in seen or seen.add(b))]
    excess = sum(len(v) for v in br.values()) - N_ID31
    assert excess >= 0, excess
    br["windows"] = br["windows"][:len(br["windows"]) - excess]
    assert sum(len(v) for v in br.values()) == N_ID31
    assert all(len(v) > 0 for v in br.values())

    desk_w = [1024, 1152, 1280, 1360, 1366, 1400, 1440, 1536, 1600, 1680,
              1920, 2048, 2560, 2880, 3200, 3840, 5120]
    desk_h = [600, 720, 768, 800, 864, 900, 960, 1024, 1050, 1080, 1200,
              1440, 1600, 1800, 2160, 2880]
    mob_w = [640, 720, 750, 800, 960, 1080, 1125, 1136, 1242, 1280, 1334,
             1440, 1520, 1600, 1792, 1920, 2048, 2208, 2220, 2280, 2340,
             2436, 2560, 2688, 2732, 2960]
    mob_h = [320, 360, 480, 540, 640, 720, 750, 768, 800, 828, 1080, 1125,
             1242, 1440, 1536, 1600, 2048]
    desk = [f"{w}x{h}" for w in desk_w for h in desk_h if w > h]
    mob = [f"{w}x{h}" for w in mob_w for h in mob_h if w > h]
    rng.shuffle(desk)
    rng.shuffle(mob)
    desk = desk[:120]
    mob = [m for m in mob if m not in set(desk)][:N_ID33 - 120]
    res = {"desktop": desk, "mobile": mob}
    assert len(set(desk) | set(mob)) == N_ID33

    fixed = ["Windows", "iOS Device", "MacOS", "Trident/7.0", "rv:11.0",
             "Linux"]
    brands = {"SM-": ["G", "J", "A", "N", "T"], "LG-": ["H", "K", "M", "X"],
              "Moto ": ["G", "E", "Z", "C", "X"], "HUAWEI ": ["VNS", "ALE",
                                                            "PRA", "CAM"],
              "Pixel ": [""], "ZTE ": ["Z", "N"], "Alcatel ": ["5", "4"],
              "XT": [""], "Redmi ": ["Note ", ""], "BLADE ": ["A", "V"]}
    builds = ["NRD90M", "MMB29K", "LMY47V", "NMF26F", "R16NW", "OPM1.171019",
              "M1AJQ", "PPR1.180610", "KOT49H", "NJH47F", "OPR6.170623",
              "LRX22G", "MRA58K", "NPJS25.93-14", "OPS28.65-36"]
    android_dev: List[str] = []
    while len(android_dev) < N_DEVICEINFO - len(fixed):
        brand = rng.choice(list(brands))
        series = rng.choice(brands[brand])
        code = int(rng.integers(100, 999))
        sfx = rng.choice(["", "A", "F", "M", "U", "V", "T", "P"])
        build = rng.choice(builds)
        android_dev.append(f"{brand}{series}{code}{sfx} Build/{build}")
        android_dev = list(dict.fromkeys(android_dev))
    dev = {"windows": ["Windows", "Trident/7.0", "rv:11.0"],
           "mac": ["MacOS"], "ios": ["iOS Device"], "other": ["Linux"],
           "android": android_dev}
    assert sum(len(v) for v in dev.values()) == N_DEVICEINFO
    return {"id_30": os_lv, "id_31": br, "id_33": res, "DeviceInfo": dev}


def generate_ieee(signal_scale: float = DEFAULT_SIGNAL_SCALE
                  ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """
    Generate the synthetic transaction and identity frames.

    Parameters
    ----------
    signal_scale : float, default ``DEFAULT_SIGNAL_SCALE``
        Multiplier on the latent fraud logit.

    Returns
    -------
    tx : pandas.DataFrame
        590,540 x 394 transaction frame, canonical order and dtypes.
    ident : pandas.DataFrame
        144,233 x 41 identity frame, canonical order and dtypes.
    info : dict
        Generation diagnostics.
    """
    assert len(COLUMNS_TX) == 394 and len(set(COLUMNS_TX)) == 394
    assert len(COLUMNS_ID) == 41 and len(FLOAT_COLUMNS_ID) == 23
    assert len(OBJECT_COLUMNS_ID) == 17
    assert sum(g[1] - g[0] + 1 for g in V_GROUPS) == 339
    rng = child_rng(STREAM_IEEE, 0)
    n, nu = N_TX, N_USERS
    col: Dict[str, np.ndarray] = {}

    # ---- users ----------------------------------------------------------
    u_risk = rng.standard_normal(nu)
    ring = rng.random(nu) < RING_USER_SHARE
    f_user = u_risk + 2.0 * ring
    u_cnp = np.where(rng.random(nu) < 0.13, 2.5, 0.0) + rng.normal(0, 1, nu)
    u_prod = rng.standard_normal(nu)
    u_idp = rng.standard_normal(nu) + 0.25 * f_user
    activity = np.exp(0.6 * rng.standard_normal(nu) + 0.25 * f_user)
    acct_age = np.where(rng.random(nu) < 0.20 + 0.10 * (f_user > 1.0), 0.0,
                        np.floor(rng.gamma(1.1, 120.0, nu)))
    acct_age = np.where(f_user > 1.5, np.floor(acct_age * 0.15), acct_age)

    # Card attributes (user level, exact level coverage).
    card1_lv = np.sort(rng.choice(np.arange(1_000, 18_397), N_CARD1,
                                  replace=False))
    u_card1 = _assign_with_coverage(rng, nu, card1_lv,
                                    _zipf_weights(rng, N_CARD1, 1.05))
    card2_lv = np.sort(rng.choice(np.arange(100, 601), N_CARD2,
                                  replace=False)).astype(np.float64)
    u_card2 = _assign_with_coverage(rng, nu, card2_lv,
                                    _zipf_weights(rng, N_CARD2, 0.9))
    other3 = rng.choice(np.setdiff1d(np.arange(100, 232), [150, 185]),
                        N_CARD3 - 2, replace=False)
    card3_lv = np.concatenate([[150, 185], other3]).astype(np.float64)
    p3 = np.concatenate([[0.0, 0.0], _zipf_weights(rng, N_CARD3 - 2, 1.0)])
    u_card3 = np.where(u_cnp > 1.5, np.where(rng.random(nu) < 0.7, 185.0,
                                             150.0), 150.0)
    alt3 = rng.random(nu) < 0.022
    u_card3[alt3] = rng.choice(card3_lv, int(alt3.sum()), p=p3)
    c5_main = {226: 0.50, 224: 0.14, 166: 0.097, 102: 0.049, 117: 0.044,
               138: 0.032, 195: 0.030, 137: 0.020, 126: 0.017, 219: 0.016}
    others5 = np.setdiff1d(np.arange(100, 333), list(c5_main))
    others5 = rng.choice(others5, N_CARD5 - len(c5_main), replace=False)
    card5_lv = np.concatenate([list(c5_main), others5]).astype(np.float64)
    p5 = np.concatenate([list(c5_main.values()),
                         _zipf_weights(rng, others5.size, 1.0)
                         * (1.0 - sum(c5_main.values()))])
    u_card5 = card5_lv[rng.choice(card5_lv.size, nu, p=p5 / p5.sum())]
    u_card4 = np.array(["visa", "mastercard", "amex", "discover"],
                       dtype=object)[rng.choice(4, nu, p=[0.652, 0.321,
                                                         0.0145, 0.0125])]
    p_credit = 1.0 / (1.0 + np.exp(-(np.log(0.253 / 0.747) + 0.55 * f_user)))
    u_card6 = np.where(rng.random(nu) < p_credit, "credit", "debit").astype(
        object)
    rare6 = rng.choice(nu, 45, replace=False)
    u_card6[rare6[:30]] = "deferred debit"
    u_card6[rare6[30:]] = "charge card"
    addr1_lv = np.sort(rng.choice(np.arange(100, 541), N_ADDR1,
                                  replace=False)).astype(np.float64)
    u_addr1 = _assign_with_coverage(rng, nu, addr1_lv,
                                    _zipf_weights(rng, N_ADDR1, 1.1))
    others2 = rng.choice(np.setdiff1d(np.arange(10, 103), [87]),
                         N_ADDR2 - 1, replace=False)
    addr2_lv = np.concatenate([[87], others2]).astype(np.float64)
    p2 = np.concatenate([[0.88], 0.12 * _zipf_weights(rng, N_ADDR2 - 1,
                                                       1.3)])
    u_addr2 = addr2_lv[rng.choice(N_ADDR2, nu, p=p2 / p2.sum())]

    # E-mail domains: risky domains tilt toward high-propensity users.
    domains = np.array(list(EMAIL_DOMAINS), dtype=object)
    log_w = np.log(np.array(list(EMAIL_DOMAINS.values()), dtype=np.float64))
    tilt = np.array([RISKY_DOMAINS.get(d, 0.0) for d in domains])
    u_pmail = domains[_gumbel_choice(rng, log_w, tilt, f_user)]
    same = rng.random(nu) < 0.80 - 0.15 * np.tanh(f_user)
    u_rmail = np.where(same, u_pmail,
                       domains[_gumbel_choice(rng, log_w, tilt, f_user)])

    # Device profile (used only on identity rows).
    vocab = _device_vocabularies(child_rng(STREAM_IEEE, 2))
    fams = np.array(["windows", "ios", "mac", "android", "other"],
                    dtype=object)
    fam_logw = np.log(np.array([0.47, 0.22, 0.12, 0.17, 0.02]))
    fam_tilt = np.array([-0.3, 0.25, -0.3, 0.45, 0.2])
    u_fam = fams[_gumbel_choice(rng, fam_logw, fam_tilt, f_user)]

    # ---- transactions -----------------------------------------------------
    pop = activity * rng.pareto(1.6, nu)
    pop = pop / pop.sum()
    user = np.concatenate([np.arange(nu), rng.choice(nu, n - nu, p=pop)])
    rng.shuffle(user)
    dt = np.sort(rng.integers(DT_FIRST, DT_LAST + 1, n))
    dt[0], dt[-1] = DT_FIRST, DT_LAST
    col["TransactionID"] = np.arange(TID_FIRST, TID_LAST + 1, dtype=np.int64)
    col["TransactionDT"] = dt.astype(np.int64)
    fu = f_user[user]

    # ProductCD with exact counts, mostly consistent within a user.
    cnp_score = u_cnp[user] + 0.35 * rng.standard_normal(n)
    non_w = top_k(cnp_score, n - N_PRODUCT_W)
    nw_counts = largest_remainder(n - N_PRODUCT_W,
                                  list(NON_W_WEIGHTS.values()))
    product = np.full(n, "W", dtype=object)
    sub = allocate_by_score(u_prod[user] + 0.3 * rng.standard_normal(n)
                            + 0.4 * fu, list(NON_W_WEIGHTS), nw_counts,
                            non_w, fill="W")
    product[non_w] = sub[non_w]
    col["ProductCD"] = product

    # Identity presence: every non-W row plus the top-scoring W rows.
    id_score = u_idp[user] + 0.5 * rng.standard_normal(n) + 10.0 * non_w
    has_id = top_k(id_score, N_ID)

    # Amount by product, rounded to the product's currency grid.
    amt = np.empty(n)
    w_rows = product == "W"
    amt[w_rows] = np.round(np.exp(rng.normal(4.3, 0.9, w_rows.sum())
                                  + 0.15 * fu[w_rows]), 2)
    c_rows = product == "C"
    amt[c_rows] = np.round(np.exp(rng.normal(3.4, 0.8, c_rows.sum())), 3)
    for code, grid in (("H", [25, 35, 50, 75, 100, 150, 200, 250]),
                       ("R", [25, 50, 75, 100, 125, 150, 200, 250, 300,
                              400, 500]),
                       ("S", [20, 25, 30, 35, 50, 100, 150, 200, 300])):
        rows = product == code
        amt[rows] = rng.choice(np.asarray(grid, dtype=np.float64),
                               rows.sum())
    ring_tx = ring[user]
    band = ring_tx & w_rows & (rng.random(n) < RING_AMOUNT_SHARE)
    amt[band] = np.round(rng.uniform(*RING_AMOUNT_BAND, int(band.sum())), 2)
    amt = np.clip(amt, AMT_MIN, AMT_MAX)
    amt[np.argmax(amt)] = AMT_MAX
    amt[np.argmin(amt)] = AMT_MIN
    col["TransactionAmt"] = amt

    # Card, address, e-mail columns with exact transaction-level masks.
    col["card1"] = u_card1[user].astype(np.int64)
    for name, arr in (("card2", u_card2), ("card3", u_card3),
                      ("card5", u_card5)):
        v = arr[user].astype(np.float64)
        v[_mask_exact(rng, n, TX_MISSING[name])] = np.nan
        col[name] = v
    card46_miss = _mask_exact(rng, n, TX_MISSING["card4"])
    for name, arr in (("card4", u_card4), ("card6", u_card6)):
        v = arr[user].astype(object)
        v[card46_miss] = None
        col[name] = v
    addr_miss = _mask_exact(rng, n, TX_MISSING["addr"],
                            2.0 * non_w + rng.standard_normal(n))
    for name, arr in (("addr1", u_addr1), ("addr2", u_addr2)):
        v = arr[user].astype(np.float64)
        v[addr_miss] = np.nan
        col[name] = v
    pm = u_pmail[user].astype(object)
    pm[_mask_exact(rng, n, TX_MISSING["P_emaildomain"],
                   0.5 * rng.standard_normal(nu)[user]
                   + rng.standard_normal(n))] = None
    rm = u_rmail[user].astype(object)
    rm[_mask_exact(rng, n, TX_MISSING["R_emaildomain"],
                   -3.0 * non_w - 0.3 * fu + rng.standard_normal(n))] = None
    col["P_emaildomain"] = pm
    col["R_emaildomain"] = rm

    # Repair level coverage so every declared level occurs at least once.
    for name, levels in (("card2", card2_lv), ("card3", card3_lv),
                         ("card5", card5_lv), ("addr1", addr1_lv),
                         ("addr2", addr2_lv),
                         ("card4", ["visa", "mastercard", "amex",
                                    "discover"]),
                         ("card6", ["debit", "credit", "deferred debit",
                                    "charge card"]),
                         ("P_emaildomain", list(domains)),
                         ("R_emaildomain", list(domains))):
        ensure_level_coverage(col[name], list(levels), rng)

    # Distances: dist1 on card-present-like W rows, dist2 on the others.
    far = rng.random(n) < 0.08 + 0.08 * np.tanh(np.maximum(fu, 0))
    d1 = np.floor(np.where(far, np.exp(rng.normal(5.5, 1.0, n)),
                           np.exp(rng.normal(1.8, 1.3, n))))
    d1 = np.clip(d1, 0, 10_286).astype(np.float64)
    d1[_mask_exact(rng, n, TX_MISSING["dist1"],
                   3.0 * ~w_rows + rng.standard_normal(n))] = np.nan
    col["dist1"] = d1
    d2 = np.clip(np.floor(np.exp(rng.normal(3.5, 1.6, n))), 0, 11_623)
    d2[_mask_exact(rng, n, TX_MISSING["dist2"],
                   -3.0 * non_w + rng.standard_normal(n))] = np.nan
    col["dist2"] = d2.astype(np.float64)

    # Counting block.
    act = activity[user]
    lam = act * (0.8 + 0.6 * np.maximum(fu, 0.0))
    heavy = np.exp(np.where(rng.random(n) < 0.03,
                            rng.normal(2.5, 1.2, n), 0.0))
    c1 = 1.0 + rng.poisson(np.minimum(lam * heavy, 4_000.0))
    cvals = {
        "C1": c1, "C2": c1 + rng.poisson(0.3, n),
        "C3": rng.binomial(1, 0.004, n).astype(np.float64),
        "C4": np.where(non_w, rng.poisson(lam), 0.0),
        "C5": rng.poisson(0.8 * act),
        "C6": np.maximum(c1 - rng.poisson(0.3, n), 0.0),
        "C7": np.where(non_w, rng.poisson(0.6 * lam), 0.0),
        "C8": np.where(non_w, rng.poisson(lam), 0.0),
        "C9": np.where(w_rows, rng.poisson(act), 0.0),
        "C10": np.where(non_w, rng.poisson(0.8 * lam), 0.0),
        "C11": np.maximum(c1 - rng.poisson(0.2, n), 1.0),
        "C12": np.where(non_w, rng.poisson(0.5 * lam), 0.0),
        "C13": 1.0 + rng.poisson(3.0 * lam),
        "C14": 1.0 + rng.poisson(1.2 * lam)}
    for k in range(1, 15):
        name = f"C{k}"
        v = np.minimum(cvals[name].astype(np.float64), 4_685.0)
        v[_mask_exact(rng, n, TX_MISSING[name])] = np.nan
        col[name] = v

    # Time-delta block. D1 = account age at the transaction (days).
    first_dt = np.full(nu, np.iinfo(np.int64).max)
    np.minimum.at(first_dt, user, dt)
    d1_days = np.clip(np.floor(acct_age[user] + (dt - first_dt[user])
                               / 86_400.0), 0, 640)
    order = np.lexsort((dt, user))
    prev_gap = np.full(n, np.nan)
    same_user = np.r_[False, user[order][1:] == user[order][:-1]]
    gaps = np.r_[np.nan, np.diff(dt[order]) / 86_400.0]
    prev_gap[order] = np.where(same_user, np.floor(gaps), np.nan)
    d3 = np.clip(np.nan_to_num(prev_gap, nan=0.0), 0, 819)
    d8 = np.round(np.clip(rng.gamma(0.9, 140.0, n), 0, 1_707.79) * 24.0) / 24.0
    dvals = {
        "D1": d1_days, "D2": d1_days, "D3": d3,
        "D4": np.clip(d1_days + rng.normal(0, 30, n).round(), -122, 869),
        "D5": np.clip(d3 + rng.poisson(2, n), 0, 819),
        "D6": np.clip(rng.gamma(0.6, 80.0, n).round(), -83, 873),
        "D7": np.clip(rng.gamma(0.5, 60.0, n).round(), 0, 843),
        "D8": d8, "D9": np.round(d8 - np.floor(d8), 6),
        "D10": np.clip(d1_days - rng.poisson(5, n), 0, 876),
        "D11": np.clip(d1_days + rng.normal(0, 20, n).round(), -53, 671),
        "D12": np.clip(rng.gamma(0.5, 60.0, n).round(), -83, 879),
        "D13": np.clip(rng.gamma(0.5, 30.0, n).round(), 0, 819),
        "D14": np.clip(rng.gamma(0.5, 60.0, n).round(), -193, 878),
        "D15": np.clip(d1_days + rng.poisson(10, n), 0, 879)}
    d1_miss = _mask_exact(rng, n, TX_MISSING["D1"])
    d2_score = 2.0 * d1_miss + 1.0 * (d1_days == 0) + rng.random(n)
    d8_miss = _mask_exact(rng, n, TX_MISSING["D8"])
    for k in range(1, 16):
        name = f"D{k}"
        v = dvals[name].astype(np.float64).copy()
        if name == "D1":
            miss = d1_miss
        elif name == "D2":
            miss = top_k(d2_score, int(round(TX_MISSING["D2"] * n)))
        elif name == "D8":
            miss = d8_miss
        elif name == "D9":
            miss = top_k(2.0 * d8_miss + rng.random(n),
                         int(round(TX_MISSING["D9"] * n)))
        else:
            miss = _mask_exact(rng, n, TX_MISSING[name])
        v[miss] = np.nan
        col[name] = v

    # Match block: T / F with NaN meaning not-applicable.
    m_true = {"M1": 0.995, "M2": 0.88, "M3": 0.78, "M4": 0.40, "M5": 0.45,
              "M6": 0.50, "M7": 0.13, "M8": 0.37, "M9": 0.84}
    m_shift = {"M4": -0.5, "M5": 0.3, "M6": -0.35}
    for k in range(1, 10):
        name = f"M{k}"
        base = np.log(m_true[name] / (1.0 - m_true[name]))
        p_t = 1.0 / (1.0 + np.exp(-(base + m_shift.get(name, 0.0)
                                    * np.tanh(fu))))
        v = np.where(rng.random(n) < p_t, "T", "F").astype(object)
        v[_mask_exact(rng, n, TX_MISSING[name],
                      -1.0 * non_w + rng.standard_normal(n))] = None
        col[name] = v

    # Vesta block.
    g_fraud = 0.85 * fu + 0.55 * rng.standard_normal(n)
    g_act = standardise(np.log(act)) + 0.3 * rng.standard_normal(n)
    for lo, hi, miss_share, id_linked, load, (a_lo, a_hi) in V_GROUPS:
        g = load * g_fraud + (1.0 - load) * g_act \
            + 0.5 * rng.standard_normal(n) \
            + (RING_V_SHIFT * ring_tx * np.where(w_rows, 1.0, -1.0)
               if load >= 0.7 else 0.0)
        score = (-4.0 * has_id if id_linked else 0.0) + rng.random(n)
        miss = top_k(score, int(round(miss_share * n)))
        for j in range(lo, hi + 1):
            if a_lo <= j <= a_hi:
                zero = rng.random(n) < rng.uniform(0.5, 0.9)
                v = np.where(zero, 0.0, np.round(
                    amt * np.exp(0.8 * g + rng.normal(0.0, 1.0, n))
                    * rng.uniform(0.5, 3.0), 4))
            elif lo == 1:
                v = (g + rng.normal(0.0, 1.0, n)
                     > rng.uniform(-2.5, -0.5)).astype(np.float64)
            else:
                lam_j = rng.uniform(0.08, 2.5)
                v = rng.poisson(lam_j * np.exp(np.clip(
                    0.6 * g + 0.4 * rng.standard_normal(n), -6, 6)))
                v = v.astype(np.float64)
            v = v.astype(np.float64)
            v[miss] = np.nan
            col[f"V{j}"] = v

    # ---- identity table ---------------------------------------------------
    id_rows = np.flatnonzero(has_id)
    m = id_rows.size
    iu = user[id_rows]
    ifu = fu[id_rows]
    ifam = u_fam[iu]
    ident: Dict[str, np.ndarray] = {
        "TransactionID": col["TransactionID"][id_rows]}

    def per_family(colname: str, zipf: float) -> np.ndarray:
        """Draw a family-specific level per user, broadcast to rows."""
        out_u = np.empty(nu, dtype=object)
        groups = vocab[colname]
        for fam, levels in groups.items():
            sel = u_fam == fam
            if colname == "id_33":
                sel = np.isin(u_fam, ["ios", "android"]) == (fam == "mobile")
            k = len(levels)
            w = _zipf_weights(rng, k, zipf)
            out_u[sel] = np.asarray(levels, dtype=object)[
                rng.choice(k, int(sel.sum()), p=w)]
        return out_u[iu]

    dev_info = per_family("DeviceInfo", 1.05)
    os_str = per_family("id_30", 1.1)
    browser = per_family("id_31", 1.2)
    resolution = per_family("id_33", 1.0)

    # Fraud rings reuse a small pool of devices (device fingerprint).
    ring_rows = ring[iu]
    ring_pool = rng.choice(len(vocab["DeviceInfo"]["android"]), 3,
                           replace=False)
    pick = rng.integers(0, 3, int(ring_rows.sum()))
    dev_info[ring_rows] = np.asarray(vocab["DeviceInfo"]["android"],
                                     dtype=object)[ring_pool[pick]]
    os_str[ring_rows] = vocab["id_30"]["android"][3]
    browser[ring_rows] = "chrome generic for android"
    resolution[ring_rows] = vocab["id_33"]["mobile"][7]
    for name, arr, levels in (
            ("DeviceInfo", dev_info, sum(vocab["DeviceInfo"].values(), [])),
            ("id_30", os_str, sum(vocab["id_30"].values(), [])),
            ("id_31", browser, sum(vocab["id_31"].values(), [])),
            ("id_33", resolution, sum(vocab["id_33"].values(), []))):
        miss = _mask_exact(rng, m, ID_MISSING[name])
        arr = arr.astype(object)
        arr[miss] = None
        ensure_level_coverage(arr, levels, rng)
        ident[name] = arr
    dtype_s = np.where(np.isin(ifam, ["ios", "android"]), "mobile",
                       "desktop").astype(object)
    dtype_s[_mask_exact(rng, m, ID_MISSING["DeviceType"])] = None
    ident["DeviceType"] = dtype_s

    def cat(levels: List[str], probs: List[float], shift: List[float],
            name: str) -> np.ndarray:
        """Categorical identity field with a fraud tilt and exact mask."""
        logw = np.log(np.asarray(probs))
        idx = _gumbel_choice(rng, logw, np.asarray(shift), ifu)
        out = np.asarray(levels, dtype=object)[idx]
        out[_mask_exact(rng, m, ID_MISSING[name])] = None
        return out

    ident["id_12"] = cat(["NotFound", "Found"], [0.76, 0.24], [0.2, -0.2],
                         "id_12")
    id15 = cat(["Found", "New", "Unknown"], [0.62, 0.30, 0.08],
               [-0.3, 0.5, 0.1], "id_15")
    ident["id_15"] = id15
    ident["id_16"] = cat(["Found", "NotFound"], [0.85, 0.15], [-0.1, 0.2],
                         "id_16")
    ident["id_23"] = cat(["IP_PROXY:TRANSPARENT", "IP_PROXY:ANONYMOUS",
                          "IP_PROXY:HIDDEN"], [0.70, 0.18, 0.12],
                         [0.0, 0.6, 0.3], "id_23")
    ident["id_27"] = cat(["Found", "NotFound"], [0.98, 0.02], [0.0, 0.0],
                         "id_27")
    id28 = np.where(id15 == "New", "New", "Found").astype(object)
    id28[_mask_exact(rng, m, ID_MISSING["id_28"])] = None
    ident["id_28"] = id28
    ident["id_29"] = cat(["Found", "NotFound"], [0.52, 0.48], [-0.2, 0.2],
                         "id_29")
    ident["id_34"] = cat(["match_status:2", "match_status:1"], [0.85, 0.15],
                         [0.0, 0.3], "id_34")
    for name, pt in (("id_35", 0.55), ("id_36", 0.15), ("id_37", 0.80),
                     ("id_38", 0.47)):
        ident[name] = cat(["T", "F"], [pt, 1.0 - pt], [0.0, 0.25], name)

    def num(values: np.ndarray, name: str) -> np.ndarray:
        """Float identity field with its exact within-table mask."""
        out = values.astype(np.float64)
        out[_mask_exact(rng, m, ID_MISSING[name])] = np.nan
        return out

    id01 = np.where(rng.random(m) < 0.80, -5.0,
                    -5.0 * rng.integers(0, 21, m))
    ident["id_01"] = num(id01, "id_01")
    ident["id_02"] = num(np.clip(np.floor(np.exp(rng.normal(11.6, 1.5, m)
                                                 - 0.3 * ifu)), 1,
                                 999_595), "id_02")
    ident["id_03"] = num(np.where(rng.random(m) < 0.9, 0.0,
                                  rng.integers(-13, 11, m)), "id_03")
    ident["id_04"] = num(np.where(rng.random(m) < 0.95, 0.0,
                                  rng.integers(-28, 0, m)), "id_04")
    ident["id_05"] = num(rng.integers(-72, 53, m) * (rng.random(m) < 0.4),
                         "id_05")
    ident["id_06"] = num(-rng.integers(0, 100, m) * (rng.random(m) < 0.5),
                         "id_06")
    ident["id_07"] = num(rng.integers(-46, 53, m), "id_07")
    ident["id_08"] = num(-rng.integers(0, 101, m), "id_08")
    ident["id_09"] = num(np.where(rng.random(m) < 0.85, 0.0,
                                  rng.integers(-36, 26, m)), "id_09")
    ident["id_10"] = num(np.where(rng.random(m) < 0.85, 0.0,
                                  -rng.integers(1, 101, m)), "id_10")
    ident["id_11"] = num(np.where(rng.random(m) < 0.9, 100.0,
                                  np.round(rng.uniform(90, 100, m), 2)),
                         "id_11")
    ident["id_13"] = num(rng.integers(10, 65, m), "id_13")
    ident["id_14"] = num(60.0 * rng.choice(np.arange(-11, 13), m,
                                           p=_zipf_weights(rng, 24, 1.4)),
                         "id_14")
    ident["id_17"] = num(np.where(rng.random(m) < 0.6, 166.0,
                                  rng.integers(100, 230, m)), "id_17")
    ident["id_18"] = num(rng.integers(10, 30, m), "id_18")
    ident["id_19"] = num(rng.integers(100, 672, m), "id_19")
    ident["id_20"] = num(rng.integers(100, 662, m), "id_20")
    ident["id_21"] = num(rng.integers(100, 855, m), "id_21")
    ident["id_22"] = num(rng.integers(10, 45, m), "id_22")
    ident["id_24"] = num(rng.integers(11, 27, m), "id_24")
    ident["id_25"] = num(rng.integers(100, 549, m), "id_25")
    ident["id_26"] = num(rng.integers(100, 217, m), "id_26")
    ident["id_32"] = num(rng.choice([24.0, 32.0, 16.0, 0.0], m,
                                    p=[0.55, 0.43, 0.019, 0.001]), "id_32")

    # ---- latent fraud logit and labels -----------------------------------
    w = LOGIT_WEIGHTS
    pmail_risky = np.isin(pm, ["anonymous.com", "protonmail.com",
                               "mail.com", "outlook.es"])
    mismatch = (pm != rm) & pd.notna(pm) & pd.notna(rm)
    mobile = np.zeros(n, dtype=bool)
    mobile[id_rows] = ident["DeviceType"] == "mobile"
    new_dev = np.zeros(n, dtype=bool)
    new_dev[id_rows] = ident["id_15"] == "New"
    risky_browser = np.zeros(n, dtype=bool)
    risky_browser[id_rows] = pd.Series(ident["id_31"]).fillna("").str.contains(
        "generic|samsung|android|webview").to_numpy()
    cents = np.abs(amt * 100.0 - np.round(amt * 100.0)) > 1e-6
    logit = (
        w["user"] * u_risk[user] + w["ring"] * ring[user]
        + w["C"] * (product == "C") + w["S"] * (product == "S")
        + w["H"] * (product == "H") + w["R"] * (product == "R")
        + w["new_account"] * (d1_days <= 1.0)
        + w["burst"] * ((c1 >= 4.0) & (d1_days <= 30.0))
        + w["credit"] * (col["card6"] == "credit")
        + w["risky_email"] * pmail_risky + w["mismatch"] * mismatch
        + w["amount_u"] * (np.log(amt) - 4.3) ** 2
        + w["mobile"] * mobile + w["id15_new"] * new_dev
        + w["risky_browser"] * risky_browser
        + w["far"] * (np.nan_to_num(d1, nan=0.0) > 100.0)
        + w["m4_f"] * (col["M4"] == "F") + w["cents"] * cents)
    col["isFraud"] = logistic_labels(signal_scale * logit, N_POS,
                                     child_rng(STREAM_IEEE, 1))

    tx = pd.DataFrame({name: col[name] for name in COLUMNS_TX})
    for name in INT_COLUMNS_TX:
        tx[name] = tx[name].astype(np.int64)
    for name in OBJECT_COLUMNS_TX:
        tx[name] = tx[name].astype(object)
    for name in COLUMNS_TX:
        if name not in INT_COLUMNS_TX + OBJECT_COLUMNS_TX:
            tx[name] = tx[name].astype(np.float64)
    idf = pd.DataFrame({name: ident[name] for name in COLUMNS_ID})
    idf["TransactionID"] = idf["TransactionID"].astype(np.int64)
    for name in FLOAT_COLUMNS_ID:
        idf[name] = idf[name].astype(np.float64)
    for name in OBJECT_COLUMNS_ID:
        idf[name] = idf[name].astype(object)
    info = {"signal_scale": signal_scale,
            "latent_logit_sd": float(np.std(signal_scale * logit)),
            "fraud_rate_identity_rows": float(
                col["isFraud"][has_id].mean()),
            "fraud_rate_no_identity_rows": float(
                col["isFraud"][~has_id].mean())}
    return tx, idf, info
