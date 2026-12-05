"""
Synthetic replicas of the IEEE-CIS transaction and identity tables.

The two tables are ``train_transaction.csv`` and ``train_identity.csv``.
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

# Postpone evaluation of annotations (no run-time cost for the hints).
from __future__ import annotations

# Generic typing constructs used in the constants and signatures.
from typing import Dict, List, Optional, Set, Tuple

# NumPy supplies the random draws and all vectorised arithmetic.
import numpy as np
# pandas assembles the final frames and handles null-aware tests.
import pandas as pd

# Exact-count helpers, the seeded streams and the array type aliases.
from tfd_synthetic_common import (
    STREAM_IEEE, AnyArray, BoolArray, FloatArray, IntArray, ObjectArray,
    allocate_by_score, child_rng, ensure_level_coverage, largest_remainder,
    logistic_labels, standardise, top_k)

# --------------------------------------------------------------------------
# Specification constants (study_revised_inputs, inputs ii-iii and 0X02)
# --------------------------------------------------------------------------
# Number of transaction rows.
N_TX: int = 590_540
# Exact number of rows with isFraud == 1.
N_POS: int = 20_663
# Number of identity rows (transactions with an identity record).
N_ID: int = 144_233
# First TransactionID.
TID_FIRST: int = 2_987_000
# Last TransactionID (TID_FIRST + N_TX - 1).
TID_LAST: int = 3_577_539
# Smallest TransactionDT (seconds; one day).
DT_FIRST: int = 86_400
# Largest TransactionDT (seconds).
DT_LAST: int = 15_811_131
# Smallest TransactionAmt.
AMT_MIN: float = 0.251
# Largest TransactionAmt.
AMT_MAX: float = 31_937.391
# Number of synthetic card holders.
N_USERS: int = 200_000

# ProductCD: W modal at 88.9 %; the rest split in canonical proportion.
N_PRODUCT_W: int = round(0.889 * N_TX)
# Canonical counts of the non-W products, used as split weights.
NON_W_WEIGHTS: Dict[str, int] = {"C": 68_519, "R": 37_699, "H": 33_024,
                                 "S": 11_628}

# Canonical order of the 394 transaction columns.
COLUMNS_TX: List[str] = (
    ["TransactionID", "isFraud", "TransactionDT", "TransactionAmt",
     "ProductCD", "card1", "card2", "card3", "card4", "card5", "card6",
     "addr1", "addr2", "dist1", "dist2", "P_emaildomain", "R_emaildomain"]
    + [f"C{i}" for i in range(1, 15)]
    + [f"D{i}" for i in range(1, 16)]
    + [f"M{i}" for i in range(1, 10)]
    + [f"V{i}" for i in range(1, 340)])
# The 14 text (object-dtype) transaction columns.
OBJECT_COLUMNS_TX: List[str] = (
    ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"]
    + [f"M{i}" for i in range(1, 10)])
# The 4 int64 transaction columns; every other column is float64.
INT_COLUMNS_TX: List[str] = ["TransactionID", "isFraud", "TransactionDT",
                             "card1"]

# Canonical order of the 41 identity columns.
COLUMNS_ID: List[str] = (["TransactionID"]
                         + [f"id_{k:02d}" for k in range(1, 39)]
                         + ["DeviceType", "DeviceInfo"])
# The 23 float64 identity columns.
FLOAT_COLUMNS_ID: List[str] = [
    "id_01", "id_02", "id_03", "id_04", "id_05", "id_06", "id_07", "id_08",
    "id_09", "id_10", "id_11", "id_13", "id_14", "id_17", "id_18", "id_19",
    "id_20", "id_21", "id_22", "id_24", "id_25", "id_26", "id_32"]
# The 17 object identity columns.
OBJECT_COLUMNS_ID: List[str] = [
    "id_12", "id_15", "id_16", "id_23", "id_27", "id_28", "id_29", "id_30",
    "id_31", "id_33", "id_34", "id_35", "id_36", "id_37", "id_38",
    "DeviceType", "DeviceInfo"]

# Exact distinct-level targets of the card columns.
N_CARD1, N_CARD2, N_CARD3, N_CARD5 = 13_553, 500, 118, 233
# Exact distinct-level targets of the address columns.
N_ADDR1, N_ADDR2 = 331, 74
# Exact distinct-level targets of the device columns.
N_DEVICEINFO, N_ID30, N_ID31, N_ID33 = 1_786, 132, 164, 260

# Transaction-level missing shares (spec block "canonical missingness").
# "addr" is one mask shared by addr1 and addr2.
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
# loading, amount-type columns within the group); the range (0, -1)
# means the group has no amount-type columns.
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

# The 60 e-mail domains and their base popularity weights.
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
# Gumbel-choice tilt of each domain on the user propensity (0 if absent).
RISKY_DOMAINS: Dict[str, float] = {
    "anonymous.com": 0.9, "protonmail.com": 2.2, "mail.com": 1.6,
    "outlook.com": 0.9, "hotmail.com": 0.5, "outlook.es": 1.3,
    "gmail.com": 0.2, "aol.com": -0.3, "yahoo.com": -0.2}

# Latent-logit weights for isFraud.
LOGIT_WEIGHTS: Dict[str, float] = {
    "user": 0.5, "ring": 7.0, "C": 0.4, "S": 0.3, "H": 0.3, "R": 0.2,
    "new_account": 1.6, "burst": 1.6, "credit": 0.3, "risky_email": 0.3,
    "mismatch": 0.3, "amount_u": 0.5, "mobile": 0.15, "id15_new": 0.3,
    "risky_browser": 0.3, "far": 0.3, "m4_f": 0.2, "cents": 0.3,
    "intercept": 0.0}

# Fraud-ring fingerprint: amount band of ring W-transactions.
RING_AMOUNT_BAND: Tuple[float, float] = (117.0, 121.0)
# Share of ring W-transactions whose amount is drawn from that band.
RING_AMOUNT_SHARE: float = 0.85
# Extra Vesta-group shift for ring transactions (groups with load >= 0.7).
RING_V_SHIFT: float = 2.0
# Share of card holders that belong to fraud rings.
RING_USER_SHARE: float = 0.015

# Calibrated multiplier on the latent logit (see SYNTHETIC_MANIFEST.json).
DEFAULT_SIGNAL_SCALE: float = 1.45


def _gumbel_choice(rng: np.random.Generator, log_w: FloatArray,
                   tilt: FloatArray, x: FloatArray) -> IntArray:
    """
    Draw one category per row with row-specific tilts.

    Implements ``argmax_k(log_w[k] + tilt[k] * x_i + G_ik)`` with
    standard Gumbel noise ``G``, i.e. a softmax choice whose log-odds
    shift linearly with the row covariate ``x``.

    Parameters
    ----------
    rng : numpy.random.Generator
        Source of randomness.
    log_w : numpy.ndarray of float64
        Base log-weights, shape ``(K,)``.
    tilt : numpy.ndarray of float64
        Covariate slope per category, shape ``(K,)``.
    x : numpy.ndarray of float64
        Row covariate, shape ``(n,)``.

    Returns
    -------
    numpy.ndarray of int64
        Category index per row, shape ``(n,)``.

    Notes
    -----
    Rows are processed in blocks of 20,000 to bound the size of the
    ``(rows, K)`` Gumbel matrix.
    """
    # Output: one category index per row.
    out = np.empty(x.shape[0], dtype=np.int64)
    # Rows per block.
    step = 20_000
    # Process the rows block by block.
    for s in range(0, x.shape[0], step):
        # Covariate of this block as a column vector, shape (b, 1).
        xs = x[s:s + step, None]
        # Standard Gumbel noise, shape (b, K).
        g = rng.gumbel(size=(xs.shape[0], log_w.shape[0]))
        # Pick the category with the largest perturbed utility.
        out[s:s + step] = np.argmax(log_w[None, :] + tilt[None, :] * xs + g,
                                    axis=1)
    # Return the category indices.
    return out


def _zipf_weights(rng: np.random.Generator, k: int,
                  exponent: float) -> FloatArray:
    """
    Return shuffled Zipf popularity weights.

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
    numpy.ndarray of float64
        Weights proportional to ``1 / rank ** exponent``, randomly
        permuted and summing to 1.
    """
    # Weight 1 / r**exponent for ranks r = 1 .. k.
    w = 1.0 / np.arange(1, k + 1, dtype=np.float64) ** exponent
    # Permute so popularity is not tied to the level order.
    rng.shuffle(w)
    # Normalise to sum to 1.
    return w / w.sum()


def _assign_with_coverage(rng: np.random.Generator, n: int,
                          levels: AnyArray, weights: FloatArray
                          ) -> AnyArray:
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
    weights : numpy.ndarray of float64
        Popularity weights (summing to 1) for the slots beyond the
        first ``len(levels)``.

    Returns
    -------
    numpy.ndarray
        Array of length ``n`` drawn from ``levels``, in random order.
    """
    # Number of levels.
    k = levels.shape[0]
    # The ``n - k`` extra slots are drawn by popularity.
    rest = rng.choice(k, size=n - k, p=weights)
    # One slot per level guarantees coverage; append the extra slots.
    idx = np.concatenate([np.arange(k), rest])
    # Randomise which slot gets which level.
    rng.shuffle(idx)
    # Map level indices to level values.
    return levels[idx]


def _mask_exact(rng: np.random.Generator, n: int, share: float,
                score: Optional[FloatArray] = None) -> BoolArray:
    """
    Return a missing mask with ``round(share * n)`` True entries.

    Parameters
    ----------
    rng : numpy.random.Generator
        Source of randomness.
    n : int
        Rows.
    share : float
        Target missing share in [0, 1].
    score : numpy.ndarray of float64, optional
        Rows with the highest score go missing first; random if omitted.

    Returns
    -------
    numpy.ndarray of bool
        Mask of length ``n``.

    Notes
    -----
    ``rng`` is used only when ``score`` is omitted.
    """
    # Exact number of missing rows.
    k = int(round(share * n))
    # Uniform random ranking unless a score is supplied.
    s = rng.random(n) if score is None else score
    # The ``k`` highest-ranked rows go missing.
    return top_k(s, k)


def _device_vocabularies(rng: np.random.Generator
                         ) -> Dict[str, Dict[str, List[str]]]:
    """
    Build the synthetic OS, browser, resolution and device vocabularies.

    Parameters
    ----------
    rng : numpy.random.Generator
        Source of randomness (stream ``(1, 2)``), used to shuffle the
        resolutions and to generate the Android device strings.

    Returns
    -------
    dict of str to dict of str to list of str
        ``{"id_30": {family: [levels]}, "id_31": ..., "id_33": ...,
        "DeviceInfo": ...}``; the union of each column's lists has the
        exact distinct count set by the module constants. ``id_33`` is
        keyed by ``"desktop"`` / ``"mobile"``, the others by the OS
        families ``windows``, ``ios``, ``mac``, ``android``, ``other``.

    Raises
    ------
    AssertionError
        If a vocabulary does not have its exact distinct count.
    """
    # Operating systems (id_30) by family.
    os_lv: Dict[str, List[str]] = {
        "windows": ["Windows 10", "Windows 7", "Windows 8.1", "Windows 8",
                    "Windows XP", "Windows Vista"],
        "ios": [], "mac": [], "android": [], "other": ["Linux", "other",
                                                       "func"]}
    # iOS majors 9-12 with 4, 4, 5 and 2 minor versions.
    for major, minors in ((9, 4), (10, 4), (11, 5), (12, 2)):
        # Each minor version of this major.
        for mi in range(minors):
            # Three patch levels per minor version.
            for patch in range(3):
                # Add e.g. "iOS 11.2.1".
                os_lv["ios"].append(f"iOS {major}.{mi}.{patch}")
    # Keep 45 iOS versions (the loops produce exactly 45).
    os_lv["ios"] = os_lv["ios"][:45]
    # macOS 10.6-10.14 ...
    for mi in range(6, 15):
        # ... with five patch levels each.
        for patch in range(5):
            # Add e.g. "Mac OS X 10_13_4".
            os_lv["mac"].append(f"Mac OS X 10_{mi}_{patch}")
    # Keep 34 underscore versions and add six dotted ones (40 in all).
    os_lv["mac"] = os_lv["mac"][:34] + [f"Mac OS X 10.{m}" for m in
                                        range(9, 15)]
    # Fourteen named Android versions.
    for ver in ("4.4.2", "4.4.4", "5.0", "5.0.2", "5.1", "5.1.1", "6.0",
                "6.0.1", "7.0", "7.1.1", "7.1.2", "8.0.0", "8.1.0", "9"):
        # Add e.g. "Android 7.0".
        os_lv["android"].append(f"Android {ver}")
    # Twenty-four generated Android versions.
    for k in range(24):
        # Major 4-9, minor 0-3, patch 3-5.
        os_lv["android"].append(f"Android {k % 6 + 4}.{k // 6}.{k % 3 + 3}")
    # Remove duplicates (order kept) and keep 38.
    os_lv["android"] = list(dict.fromkeys(os_lv["android"]))[:38]
    # Total number of OS levels.
    total = sum(len(v) for v in os_lv.values())
    # Must be exactly N_ID30 = 132 (6 + 45 + 40 + 38 + 3).
    assert total == N_ID30, total

    # Browsers (id_31) by family.
    br: Dict[str, List[str]] = {"windows": [], "mac": [], "ios": [],
                                "android": [], "other": []}
    # Chrome 49-71 on desktop and on Android.
    for v in range(49, 72):
        # Desktop Chrome.
        br["windows"].append(f"chrome {v}.0")
        # Chrome for Android.
        br["android"].append(f"chrome {v}.0 for android")
    # Generic Chrome, IE and Edge on Windows.
    br["windows"] += ["chrome generic", "ie 11.0 for desktop", "edge 13.0",
                      "edge 14.0", "edge 15.0", "edge 16.0", "edge 17.0",
                      "edge 18.0", "firefox generic"]
    # Firefox 47-64.
    br["windows"] += [f"firefox {v}.0" for v in range(47, 65)]
    # Opera 49-56.
    br["windows"] += [f"opera {v}.0" for v in range(49, 57)]
    # Less common desktop browsers.
    br["windows"] += ["opera generic", "palemoon", "maxthon", "waterfox",
                      "cyberfox", "seamonkey", "icedragon", "comodo", "iron",
                      "chromium", "Microsoft/Windows"]
    # Safari 9-12 and generic Safari on macOS.
    br["mac"] += [f"safari {v}.0" for v in range(9, 13)] + ["safari generic"]
    # Mobile Safari 8-12.
    br["ios"] += [f"mobile safari {v}.0" for v in range(8, 13)]
    # Other iOS browsers and in-app browsers.
    br["ios"] += ["mobile safari generic", "mobile safari UIWebView",
                  "chrome 63.0 for ios", "chrome 64.0 for ios",
                  "chrome 65.0 for ios", "chrome 66.0 for ios",
                  "chrome 67.0 for ios", "chrome 69.0 for ios",
                  "chrome 70.0 for ios", "chrome 71.0 for ios",
                  "firefox mobile 61.0", "firefox mobile 62.0",
                  "firefox mobile 63.0", "google", "facebook", "line"]
    # Google search app 48-65.
    br["ios"] += [f"google search application {v}.0" for v in range(48, 66)]
    # Other Android browsers and vendor strings.
    br["android"] += ["chrome generic for android", "android webview 4.0",
                      "android browser 4.0", "android", "Samsung/SM-G532M",
                      "Samsung/SCH", "samsung browser generic",
                      "ZTE/Blade", "Nokia/Lumia", "BLU/Dash", "LG/K-200",
                      "Cherry", "Lanix/Ilium", "Inco/Minion", "M4Tel/M4",
                      "Generic/Android", "uc", "puffin", "silk"]
    # Samsung Internet versions.
    br["android"] += [f"samsung browser {v}" for v in
                      ("3.3", "4.0", "4.2", "5.2", "5.4", "6.2", "6.4",
                       "7.0", "7.2", "7.4", "8.2", "9.0")]
    # Browsers not tied to one family.
    br["other"] += ["Mozilla/Firefox", "aol", "rv:11.0", "other",
                    "ie 11.0 for tablet"]
    # Browsers already listed under an earlier family.
    seen: Set[str] = set()
    # Make the families disjoint: keep only a browser's first listing.
    for f in br:
        # ``seen.add`` returns None, so new browsers are kept and recorded
        # (mypy flags the use of that None; it is intended here).
        br[f] = [b for b in br[f] if not (
            b in seen
            or seen.add(b))]  # type: ignore[func-returns-value]
    # Number of browsers above the target count.
    excess = sum(len(v) for v in br.values()) - N_ID31
    # The lists must not be short of the target.
    assert excess >= 0, excess
    # Drop the excess from the end of the Windows list.
    br["windows"] = br["windows"][:len(br["windows"]) - excess]
    # Exactly N_ID31 = 164 browsers remain.
    assert sum(len(v) for v in br.values()) == N_ID31
    # Every family keeps at least one browser.
    assert all(len(v) > 0 for v in br.values())

    # Desktop widths.
    desk_w = [1024, 1152, 1280, 1360, 1366, 1400, 1440, 1536, 1600, 1680,
              1920, 2048, 2560, 2880, 3200, 3840, 5120]
    # Desktop heights.
    desk_h = [600, 720, 768, 800, 864, 900, 960, 1024, 1050, 1080, 1200,
              1440, 1600, 1800, 2160, 2880]
    # Mobile long sides.
    mob_w = [640, 720, 750, 800, 960, 1080, 1125, 1136, 1242, 1280, 1334,
             1440, 1520, 1600, 1792, 1920, 2048, 2208, 2220, 2280, 2340,
             2436, 2560, 2688, 2732, 2960]
    # Mobile short sides.
    mob_h = [320, 360, 480, 540, 640, 720, 750, 768, 800, 828, 1080, 1125,
             1242, 1440, 1536, 1600, 2048]
    # Landscape desktop resolutions "WxH" with W > H.
    desk = [f"{w}x{h}" for w in desk_w for h in desk_h if w > h]
    # Landscape mobile resolutions "WxH" with W > H.
    mob = [f"{w}x{h}" for w in mob_w for h in mob_h if w > h]
    # Randomise the desktop list.
    rng.shuffle(desk)
    # Randomise the mobile list.
    rng.shuffle(mob)
    # Keep 120 desktop resolutions.
    desk = desk[:120]
    # Keep 140 mobile resolutions not already used on desktop.
    mob = [m for m in mob if m not in set(desk)][:N_ID33 - 120]
    # Resolutions (id_33) keyed by device class.
    res = {"desktop": desk, "mobile": mob}
    # Exactly N_ID33 = 260 distinct resolutions.
    assert len(set(desk) | set(mob)) == N_ID33

    # The six non-Android DeviceInfo strings.
    fixed = ["Windows", "iOS Device", "MacOS", "Trident/7.0", "rv:11.0",
             "Linux"]
    # Android brand prefixes and their model-series letters.
    brands = {"SM-": ["G", "J", "A", "N", "T"], "LG-": ["H", "K", "M", "X"],
              "Moto ": ["G", "E", "Z", "C", "X"],
              "HUAWEI ": ["VNS", "ALE", "PRA", "CAM"],
              "Pixel ": [""], "ZTE ": ["Z", "N"], "Alcatel ": ["5", "4"],
              "XT": [""], "Redmi ": ["Note ", ""], "BLADE ": ["A", "V"]}
    # Android build identifiers.
    builds = ["NRD90M", "MMB29K", "LMY47V", "NMF26F", "R16NW", "OPM1.171019",
              "M1AJQ", "PPR1.180610", "KOT49H", "NJH47F", "OPR6.170623",
              "LRX22G", "MRA58K", "NPJS25.93-14", "OPS28.65-36"]
    # Distinct Android device strings generated so far.
    android_dev: List[str] = []
    # Generate until 1,786 - 6 = 1,780 distinct Android devices exist.
    while len(android_dev) < N_DEVICEINFO - len(fixed):
        # Random brand (a NumPy string; the stubs type it as an integer).
        brand = rng.choice(list(brands))
        # Random model series of that brand.
        series = rng.choice(brands[brand])  # type: ignore[arg-type, index]
        # Random three-digit model number in 100..998.
        code = int(rng.integers(100, 999))
        # Random variant suffix (possibly empty).
        sfx = rng.choice(["", "A", "F", "M", "U", "V", "T", "P"])
        # Random build identifier.
        build = rng.choice(builds)
        # Add e.g. "SM-G960U Build/R16NW".
        android_dev.append(f"{brand}{series}{code}{sfx} Build/{build}")
        # Drop a duplicate, if the new string already existed.
        android_dev = list(dict.fromkeys(android_dev))
    # Device strings (DeviceInfo) by OS family.
    dev = {"windows": ["Windows", "Trident/7.0", "rv:11.0"],
           "mac": ["MacOS"], "ios": ["iOS Device"], "other": ["Linux"],
           "android": android_dev}
    # Exactly N_DEVICEINFO = 1,786 device strings.
    assert sum(len(v) for v in dev.values()) == N_DEVICEINFO
    # Return the four vocabularies.
    return {"id_30": os_lv, "id_31": br, "id_33": res, "DeviceInfo": dev}


def generate_ieee(signal_scale: float = DEFAULT_SIGNAL_SCALE
                  ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """
    Generate the synthetic transaction and identity frames.

    Features are drawn from stream ``(1, 0)``, the device vocabularies
    from stream ``(1, 2)`` and the label noise from stream ``(1, 1)``,
    so ``signal_scale`` changes the labels only.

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
    info : dict of str to object
        Generation diagnostics: ``signal_scale``, ``latent_logit_sd``
        (standard deviation of the scaled logit), and the fraud rates
        on transactions with and without an identity row
        (``fraud_rate_identity_rows``, ``fraud_rate_no_identity_rows``).

    Raises
    ------
    AssertionError
        If a column list or the Vesta-group table has the wrong size,
        or a device vocabulary misses its exact count.
    """
    # 394 unique transaction columns.
    assert len(COLUMNS_TX) == 394 and len(set(COLUMNS_TX)) == 394
    # 41 identity columns, 23 of them float64.
    assert len(COLUMNS_ID) == 41 and len(FLOAT_COLUMNS_ID) == 23
    # 17 object identity columns.
    assert len(OBJECT_COLUMNS_ID) == 17
    # The Vesta groups cover V1..V339 exactly.
    assert sum(g[1] - g[0] + 1 for g in V_GROUPS) == 339
    # Feature stream (1, 0).
    rng = child_rng(STREAM_IEEE, 0)
    # Short aliases: transaction count and user count.
    n, nu = N_TX, N_USERS
    # Transaction column name -> generated values.
    col: Dict[str, AnyArray] = {}

    # ---- users ----------------------------------------------------------
    # Latent fraud propensity of each user, N(0, 1).
    u_risk = rng.standard_normal(nu)
    # 1.5 % of users belong to fraud rings.
    ring = rng.random(nu) < RING_USER_SHARE
    # Effective propensity: rings add 2.
    f_user = u_risk + 2.0 * ring
    # Card-not-present tendency: 13 % of users get +2.5, plus N(0, 1).
    u_cnp = np.where(rng.random(nu) < 0.13, 2.5, 0.0) + rng.normal(0, 1, nu)
    # Latent that decides which non-W product a user buys.
    u_prod = rng.standard_normal(nu)
    # Latent for having identity data, slightly higher for risky users.
    u_idp = rng.standard_normal(nu) + 0.25 * f_user
    # Activity level (log-normal), higher for risky users.
    activity = np.exp(0.6 * rng.standard_normal(nu) + 0.25 * f_user)
    # Account age in days at the first transaction: 0 for 20 % of users
    # (30 % when f_user > 1), else floor(Gamma(1.1, 120)).
    acct_age = np.where(rng.random(nu) < 0.20 + 0.10 * (f_user > 1.0), 0.0,
                        np.floor(rng.gamma(1.1, 120.0, nu)))
    # Very risky users (f_user > 1.5) keep only 15 % of that age.
    acct_age = np.where(f_user > 1.5, np.floor(acct_age * 0.15), acct_age)

    # card1 levels: 13,553 distinct integers from 1,000..18,396, sorted.
    card1_lv = np.sort(rng.choice(np.arange(1_000, 18_397), N_CARD1,
                                  replace=False))
    # Every card1 level used by some user; Zipf(1.05) popularity.
    u_card1 = _assign_with_coverage(rng, nu, card1_lv,
                                    _zipf_weights(rng, N_CARD1, 1.05))
    # card2 levels: 500 distinct values from 100..600.
    card2_lv = np.sort(rng.choice(np.arange(100, 601), N_CARD2,
                                  replace=False)).astype(np.float64)
    # Every card2 level used by some user; Zipf(0.9) popularity.
    u_card2 = _assign_with_coverage(rng, nu, card2_lv,
                                    _zipf_weights(rng, N_CARD2, 0.9))
    # card3: 116 values from 100..231 besides the two main ones.
    other3 = rng.choice(np.setdiff1d(np.arange(100, 232), [150, 185]),
                        N_CARD3 - 2, replace=False)
    # card3 levels: 150, 185 and the others (118 in all).
    card3_lv = np.concatenate([[150, 185], other3]).astype(np.float64)
    # Probabilities for the rare draw: 0 for 150/185, Zipf for the rest.
    p3 = np.concatenate([[0.0, 0.0], _zipf_weights(rng, N_CARD3 - 2, 1.0)])
    # Card-not-present users mostly get 185 (70 %), everyone else 150.
    u_card3 = np.where(u_cnp > 1.5, np.where(rng.random(nu) < 0.7, 185.0,
                                             150.0), 150.0)
    # 2.2 % of users get a rare card3 value instead.
    alt3 = rng.random(nu) < 0.022
    # Draw those rare values.
    u_card3[alt3] = rng.choice(card3_lv, int(alt3.sum()), p=p3)
    # card5: the ten main values and their probabilities.
    c5_main = {226: 0.50, 224: 0.14, 166: 0.097, 102: 0.049, 117: 0.044,
               138: 0.032, 195: 0.030, 137: 0.020, 126: 0.017, 219: 0.016}
    # Candidate values for the other card5 levels (100..332).
    others5 = np.setdiff1d(np.arange(100, 333), list(c5_main))
    # Pick 223 of them.
    others5 = rng.choice(others5, N_CARD5 - len(c5_main), replace=False)
    # card5 levels: main values first, then the others (233 in all).
    card5_lv = np.concatenate([list(c5_main), others5]).astype(np.float64)
    # Probabilities: the main ones, then Zipf weights for the remainder.
    p5 = np.concatenate([list(c5_main.values()),
                         _zipf_weights(rng, others5.size, 1.0)
                         * (1.0 - sum(c5_main.values()))])
    # Draw card5 per user (coverage is repaired later at row level).
    u_card5 = card5_lv[rng.choice(card5_lv.size, nu, p=p5 / p5.sum())]
    # card4 network per user.
    u_card4 = np.array(["visa", "mastercard", "amex", "discover"],
                       dtype=object)[rng.choice(
                           4, nu, p=[0.652, 0.321, 0.0145, 0.0125])]
    # P(credit card): base rate 25.3 %, log-odds rising with propensity.
    p_credit = 1.0 / (1.0 + np.exp(-(np.log(0.253 / 0.747) + 0.55 * f_user)))
    # card6 type per user: credit or debit.
    u_card6 = np.where(rng.random(nu) < p_credit, "credit", "debit").astype(
        object)
    # 45 random users get one of the two rare card types.
    rare6 = rng.choice(nu, 45, replace=False)
    # 30 of them: "deferred debit".
    u_card6[rare6[:30]] = "deferred debit"
    # 15 of them: "charge card".
    u_card6[rare6[30:]] = "charge card"
    # addr1 levels: 331 distinct values from 100..540.
    addr1_lv = np.sort(rng.choice(np.arange(100, 541), N_ADDR1,
                                  replace=False)).astype(np.float64)
    # Every addr1 level used by some user; Zipf(1.1) popularity.
    u_addr1 = _assign_with_coverage(rng, nu, addr1_lv,
                                    _zipf_weights(rng, N_ADDR1, 1.1))
    # addr2: 73 values from 10..102 besides the dominant 87.
    others2 = rng.choice(np.setdiff1d(np.arange(10, 103), [87]),
                         N_ADDR2 - 1, replace=False)
    # addr2 levels: 87 first, then the others (74 in all).
    addr2_lv = np.concatenate([[87], others2]).astype(np.float64)
    # Probabilities: 0.88 for 87, the rest Zipf(1.3) over 0.12.
    p2 = np.concatenate(
        [[0.88], 0.12 * _zipf_weights(rng, N_ADDR2 - 1, 1.3)])
    # Draw addr2 per user.
    u_addr2 = addr2_lv[rng.choice(N_ADDR2, nu, p=p2 / p2.sum())]

    # E-mail domains in dictionary order.
    domains = np.array(list(EMAIL_DOMAINS), dtype=object)
    # Log base popularity of each domain.
    log_w = np.log(np.array(list(EMAIL_DOMAINS.values()), dtype=np.float64))
    # Risk tilt of each domain (0 for neutral domains).
    tilt = np.array([RISKY_DOMAINS.get(d, 0.0) for d in domains])
    # Purchaser domain: risky domains tilt toward high-propensity users.
    u_pmail = domains[_gumbel_choice(rng, log_w, tilt, f_user)]
    # Recipient equals purchaser with probability 0.80 - 0.15 tanh(f).
    same = rng.random(nu) < 0.80 - 0.15 * np.tanh(f_user)
    # Otherwise draw an independent recipient domain the same way.
    u_rmail = np.where(same, u_pmail,
                       domains[_gumbel_choice(rng, log_w, tilt, f_user)])

    # Device vocabularies from their own stream (1, 2).
    vocab = _device_vocabularies(child_rng(STREAM_IEEE, 2))
    # The five OS families.
    fams = np.array(["windows", "ios", "mac", "android", "other"],
                    dtype=object)
    # Log base shares of the families.
    fam_logw = np.log(np.array([0.47, 0.22, 0.12, 0.17, 0.02]))
    # Propensity tilt of the families (Android and iOS lean risky).
    fam_tilt = np.array([-0.3, 0.25, -0.3, 0.45, 0.2])
    # OS family per user (used only on identity rows).
    u_fam = fams[_gumbel_choice(rng, fam_logw, fam_tilt, f_user)]

    # ---- transactions -----------------------------------------------------
    # Transaction propensity: activity times a Pareto(1.6) draw.
    pop = activity * rng.pareto(1.6, nu)
    # Normalise to probabilities.
    pop = pop / pop.sum()
    # Every user transacts at least once; the remaining rows by ``pop``.
    user = np.concatenate([np.arange(nu), rng.choice(nu, n - nu, p=pop)])
    # Randomise the order of the user assignments.
    rng.shuffle(user)
    # Sorted uniform integer timestamps in [DT_FIRST, DT_LAST].
    dt = np.sort(rng.integers(DT_FIRST, DT_LAST + 1, n))
    # Pin the first and last timestamps to the canonical bounds.
    dt[0], dt[-1] = DT_FIRST, DT_LAST
    # Contiguous TransactionIDs 2,987,000..3,577,539.
    col["TransactionID"] = np.arange(TID_FIRST, TID_LAST + 1, dtype=np.int64)
    # Store TransactionDT.
    col["TransactionDT"] = dt.astype(np.int64)
    # Propensity of each transaction's user.
    fu = f_user[user]

    # Card-not-present score: user tendency plus row noise.
    cnp_score = u_cnp[user] + 0.35 * rng.standard_normal(n)
    # The highest scores are the non-W rows (exact count).
    non_w = top_k(cnp_score, n - N_PRODUCT_W)
    # Exact counts of C, R, H, S among the non-W rows.
    nw_counts = largest_remainder(n - N_PRODUCT_W,
                                  list(NON_W_WEIGHTS.values()))
    # Start with every row as W.
    product = np.full(n, "W", dtype=object)
    # Split the non-W rows; C goes to the highest product/propensity
    # scores, then R, H and S.
    sub = allocate_by_score(u_prod[user] + 0.3 * rng.standard_normal(n)
                            + 0.4 * fu, list(NON_W_WEIGHTS), nw_counts,
                            non_w, fill="W")
    # Copy the non-W products in.
    product[non_w] = sub[non_w]
    # Store ProductCD.
    col["ProductCD"] = product

    # Identity score: user tendency, noise, +10 for every non-W row.
    id_score = u_idp[user] + 0.5 * rng.standard_normal(n) + 10.0 * non_w
    # Rows with identity: every non-W row plus the top-scoring W rows.
    has_id = top_k(id_score, N_ID)

    # Amount per row, filled by product below.
    amt = np.empty(n)
    # W rows.
    w_rows = product == "W"
    # W: log-normal around exp(4.3), higher for risky users, 2 decimals.
    amt[w_rows] = np.round(np.exp(rng.normal(4.3, 0.9, w_rows.sum())
                                  + 0.15 * fu[w_rows]), 2)
    # C rows.
    c_rows = product == "C"
    # C: log-normal around exp(3.4), 3 decimals.
    amt[c_rows] = np.round(np.exp(rng.normal(3.4, 0.8, c_rows.sum())), 3)
    # H, R and S: amounts drawn uniformly from a fixed price grid.
    for code, grid in (("H", [25, 35, 50, 75, 100, 150, 200, 250]),
                       ("R", [25, 50, 75, 100, 125, 150, 200, 250, 300,
                              400, 500]),
                       ("S", [20, 25, 30, 35, 50, 100, 150, 200, 300])):
        # Rows of this product.
        rows = product == code
        # Draw their amounts from the grid.
        amt[rows] = rng.choice(np.asarray(grid, dtype=np.float64),
                               rows.sum())
    # Ring membership of each transaction's user.
    ring_tx = ring[user]
    # 85 % of ring W-transactions fall in the ring amount band.
    band = ring_tx & w_rows & (rng.random(n) < RING_AMOUNT_SHARE)
    # Uniform amounts in [117, 121], 2 decimals.
    amt[band] = np.round(rng.uniform(*RING_AMOUNT_BAND, int(band.sum())), 2)
    # Keep amounts inside the canonical range.
    amt = np.clip(amt, AMT_MIN, AMT_MAX)
    # The largest amount is exactly AMT_MAX.
    amt[np.argmax(amt)] = AMT_MAX
    # The smallest amount is exactly AMT_MIN.
    amt[np.argmin(amt)] = AMT_MIN
    # Store TransactionAmt.
    col["TransactionAmt"] = amt

    # card1 is complete (no missing values).
    col["card1"] = u_card1[user].astype(np.int64)
    # card2, card3, card5: broadcast to rows and blank an exact random set.
    for name, arr in (("card2", u_card2), ("card3", u_card3),
                      ("card5", u_card5)):
        # Row values.
        v = arr[user].astype(np.float64)
        # Exact random missing mask.
        v[_mask_exact(rng, n, TX_MISSING[name])] = np.nan
        # Store the column.
        col[name] = v
    # card4 and card6 share one random missing mask.
    card46_miss = _mask_exact(rng, n, TX_MISSING["card4"])
    # Broadcast card4 and card6 and apply the shared mask.
    for name, arr in (("card4", u_card4), ("card6", u_card6)):
        # Row values.
        v = arr[user].astype(object)
        # Blank the shared missing rows.
        v[card46_miss] = None
        # Store the column.
        col[name] = v
    # addr1 and addr2 share one mask; non-W rows go missing first.
    addr_miss = _mask_exact(rng, n, TX_MISSING["addr"],
                            2.0 * non_w + rng.standard_normal(n))
    # Broadcast addr1 and addr2 and apply the shared mask.
    for name, arr in (("addr1", u_addr1), ("addr2", u_addr2)):
        # Row values.
        v = arr[user].astype(np.float64)
        # Blank the shared missing rows.
        v[addr_miss] = np.nan
        # Store the column.
        col[name] = v
    # Purchaser domain per row.
    pm = u_pmail[user].astype(object)
    # Blank 16 %, clustered by user (user-level plus row-level noise).
    pm[_mask_exact(rng, n, TX_MISSING["P_emaildomain"],
                   0.5 * rng.standard_normal(nu)[user]
                   + rng.standard_normal(n))] = None
    # Recipient domain per row.
    rm = u_rmail[user].astype(object)
    # Blank 65 %: mostly W rows, less often for risky users.
    rm[_mask_exact(rng, n, TX_MISSING["R_emaildomain"],
                   -3.0 * non_w - 0.3 * fu + rng.standard_normal(n))] = None
    # Store P_emaildomain.
    col["P_emaildomain"] = pm
    # Store R_emaildomain.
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
        # Rewrite donor rows in place for any absent level.
        ensure_level_coverage(col[name], list(levels), rng)

    # "Far" transactions: 8 % plus up to 8 % more for risky users.
    far = rng.random(n) < 0.08 + 0.08 * np.tanh(np.maximum(fu, 0))
    # dist1: log-normal, much larger when far.
    d1 = np.floor(np.where(far, np.exp(rng.normal(5.5, 1.0, n)),
                           np.exp(rng.normal(1.8, 1.3, n))))
    # Clip to [0, 10,286].
    d1 = np.clip(d1, 0, 10_286).astype(np.float64)
    # dist1 is missing mostly on non-W rows.
    d1[_mask_exact(rng, n, TX_MISSING["dist1"],
                   3.0 * ~w_rows + rng.standard_normal(n))] = np.nan
    # Store dist1.
    col["dist1"] = d1
    # dist2: log-normal, clipped to [0, 11,623].
    d2 = np.clip(np.floor(np.exp(rng.normal(3.5, 1.6, n))), 0, 11_623)
    # dist2 is missing mostly on W rows.
    d2[_mask_exact(rng, n, TX_MISSING["dist2"],
                   -3.0 * non_w + rng.standard_normal(n))] = np.nan
    # Store dist2.
    col["dist2"] = d2.astype(np.float64)

    # Counting block: activity of each transaction's user.
    act = activity[user]
    # Poisson rate, raised for risky users.
    lam = act * (0.8 + 0.6 * np.maximum(fu, 0.0))
    # Heavy tail: 3 % of rows get a log-normal multiplier.
    heavy = np.exp(np.where(rng.random(n) < 0.03,
                            rng.normal(2.5, 1.2, n), 0.0))
    # C1 = 1 + Poisson(rate x multiplier, capped at 4,000).
    c1 = 1.0 + rng.poisson(np.minimum(lam * heavy, 4_000.0))
    # C1..C14; the non-W-only and W-only columns are 0 elsewhere.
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
    # Cap, mask and store C1..C14.
    for k in range(1, 15):
        # Column name.
        name = f"C{k}"
        # float64 values capped at 4,685.
        v = np.minimum(cvals[name].astype(np.float64), 4_685.0)
        # Exact random missing mask (empty for C1-C3).
        v[_mask_exact(rng, n, TX_MISSING[name])] = np.nan
        # Store the column.
        col[name] = v

    # First timestamp of each user (initialised to the int64 maximum).
    first_dt = np.full(nu, np.iinfo(np.int64).max)
    # Unbuffered per-user minimum of the timestamps.
    np.minimum.at(first_dt, user, dt)
    # D1 = account age plus whole days since the user's first
    # transaction, clipped to [0, 640].
    d1_days = np.clip(np.floor(acct_age[user] + (dt - first_dt[user])
                               / 86_400.0), 0, 640)
    # Row order sorted by user, then by time.
    order = np.lexsort((dt, user))
    # Days since the user's previous transaction (NaN on the first).
    prev_gap = np.full(n, np.nan)
    # True where the sorted row has the same user as the row before it.
    same_user = np.r_[False, user[order][1:] == user[order][:-1]]
    # Gap in days to the previous sorted row.
    gaps = np.r_[np.nan, np.diff(dt[order]) / 86_400.0]
    # Keep whole-day gaps within a user; scatter back to row order.
    prev_gap[order] = np.where(same_user, np.floor(gaps), np.nan)
    # D3: previous-gap days, 0 on a user's first transaction, max 819.
    d3 = np.clip(np.nan_to_num(prev_gap, nan=0.0), 0, 819)
    # D8: Gamma(0.9, 140) days clipped to 1,707.79, on an hourly grid.
    d8 = np.round(np.clip(rng.gamma(0.9, 140.0, n), 0, 1_707.79) * 24.0) / 24.0
    # D1..D15 values before masking.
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
    # D1 mask (random), reused to nest the D2 mask.
    d1_miss = _mask_exact(rng, n, TX_MISSING["D1"])
    # D2 goes missing first where D1 is missing, then where D1 == 0.
    d2_score = 2.0 * d1_miss + 1.0 * (d1_days == 0) + rng.random(n)
    # D8 mask (random), reused to nest the D9 mask.
    d8_miss = _mask_exact(rng, n, TX_MISSING["D8"])
    # Mask and store D1..D15.
    for k in range(1, 16):
        # Column name.
        name = f"D{k}"
        # float64 copy of the values.
        v = dvals[name].astype(np.float64).copy()
        # D1: its precomputed mask.
        if name == "D1":
            # Use the D1 mask.
            miss = d1_miss
        # D2: nested on the D1 mask and on D1 == 0.
        elif name == "D2":
            # Exact count from the D2 score.
            miss = top_k(d2_score, int(round(TX_MISSING["D2"] * n)))
        # D8: its precomputed mask.
        elif name == "D8":
            # Use the D8 mask.
            miss = d8_miss
        # D9: nested on the D8 mask (D9 is derived from D8).
        elif name == "D9":
            # Rows where D8 is missing go missing first.
            miss = top_k(2.0 * d8_miss + rng.random(n),
                         int(round(TX_MISSING["D9"] * n)))
        # Every other D column: an independent random mask.
        else:
            # Exact random mask.
            miss = _mask_exact(rng, n, TX_MISSING[name])
        # Blank the missing rows.
        v[miss] = np.nan
        # Store the column.
        col[name] = v

    # Match block: base probability of "T" for each M column.
    m_true = {"M1": 0.995, "M2": 0.88, "M3": 0.78, "M4": 0.40, "M5": 0.45,
              "M6": 0.50, "M7": 0.13, "M8": 0.37, "M9": 0.84}
    # Log-odds shift on tanh(propensity) for M4, M5 and M6.
    m_shift = {"M4": -0.5, "M5": 0.3, "M6": -0.35}
    # Generate, mask and store M1..M9.
    for k in range(1, 10):
        # Column name.
        name = f"M{k}"
        # Base log-odds of "T".
        base = np.log(m_true[name] / (1.0 - m_true[name]))
        # Row probability of "T" after the propensity shift.
        p_t = 1.0 / (1.0 + np.exp(-(base + m_shift.get(name, 0.0)
                                    * np.tanh(fu))))
        # Draw "T" / "F".
        v = np.where(rng.random(n) < p_t, "T", "F").astype(object)
        # Exact mask; W rows go missing first (NaN = not applicable).
        v[_mask_exact(rng, n, TX_MISSING[name],
                      -1.0 * non_w + rng.standard_normal(n))] = None
        # Store the column.
        col[name] = v

    # Vesta block: a fraud latent driven by the user propensity.
    g_fraud = 0.85 * fu + 0.55 * rng.standard_normal(n)
    # An activity latent driven by log activity.
    g_act = standardise(np.log(act)) + 0.3 * rng.standard_normal(n)
    # Generate the twelve groups.
    for lo, hi, miss_share, id_linked, load, (a_lo, a_hi) in V_GROUPS:
        # Group latent: ``load`` mixes fraud and activity; groups with
        # load >= 0.7 also get +2 on ring W rows and -2 on other ring rows.
        g = load * g_fraud + (1.0 - load) * g_act \
            + 0.5 * rng.standard_normal(n) \
            + (RING_V_SHIFT * ring_tx * np.where(w_rows, 1.0, -1.0)
               if load >= 0.7 else 0.0)
        # Missing ranking: identity-linked groups go missing on rows
        # without identity first.
        score = (-4.0 * has_id if id_linked else 0.0) + rng.random(n)
        # One exact mask shared by every column of the group.
        miss = top_k(score, int(round(miss_share * n)))
        # Generate each column V{lo}..V{hi}.
        for j in range(lo, hi + 1):
            # Amount-type column.
            if a_lo <= j <= a_hi:
                # Zero on a column-specific share in [0.5, 0.9] of rows.
                zero = rng.random(n) < rng.uniform(0.5, 0.9)
                # Otherwise a noisy multiple of the transaction amount.
                v = np.where(zero, 0.0, np.round(
                    amt * np.exp(0.8 * g + rng.normal(0.0, 1.0, n))
                    * rng.uniform(0.5, 3.0), 4))
            # Group 1 (V1-V11): binary indicators.
            elif lo == 1:
                # 1 where latent plus noise exceeds a random threshold.
                v = (g + rng.normal(0.0, 1.0, n)
                     > rng.uniform(-2.5, -0.5)).astype(np.float64)
            # Every other column: a count.
            else:
                # Column-specific base rate.
                lam_j = rng.uniform(0.08, 2.5)
                # Poisson count whose rate grows with the latent.
                v = rng.poisson(lam_j * np.exp(np.clip(
                    0.6 * g + 0.4 * rng.standard_normal(n), -6, 6)))
                # Cast the count to float64.
                v = v.astype(np.float64)
            # Ensure float64 so NaN can be stored.
            v = v.astype(np.float64)
            # Blank the group's missing rows.
            v[miss] = np.nan
            # Store the column.
            col[f"V{j}"] = v

    # ---- identity table ---------------------------------------------------
    # Transaction rows that have an identity record.
    id_rows = np.flatnonzero(has_id)
    # Number of identity rows.
    m = id_rows.size
    # User of each identity row.
    iu = user[id_rows]
    # Propensity of each identity row.
    ifu = fu[id_rows]
    # OS family of each identity row.
    ifam = u_fam[iu]
    # Identity column name -> values; the key comes first.
    ident: Dict[str, AnyArray] = {
        "TransactionID": col["TransactionID"][id_rows]}

    def per_family(colname: str, zipf: float) -> ObjectArray:
        """
        Draw a family-specific level per user and broadcast it to rows.

        Each user receives one level from the vocabulary list of their
        OS family (for ``id_33``: of their device class), chosen with
        shuffled Zipf weights.

        Parameters
        ----------
        colname : str
            Vocabulary key: ``"DeviceInfo"``, ``"id_30"``, ``"id_31"``
            or ``"id_33"``.
        zipf : float
            Zipf exponent of the level popularity.

        Returns
        -------
        numpy.ndarray of object
            One level per identity row (length ``m``).
        """
        # One level per user.
        out_u = np.empty(nu, dtype=object)
        # The vocabulary lists of this column.
        groups = vocab[colname]
        # Fill the users of each family (or device class).
        for fam, levels in groups.items():
            # Users of this OS family.
            sel = u_fam == fam
            # id_33 is keyed by device class instead of family.
            if colname == "id_33":
                # iOS / Android users are "mobile", the rest "desktop".
                sel = np.isin(u_fam, ["ios", "android"]) == (fam == "mobile")
            # Number of levels in this list.
            k = len(levels)
            # Shuffled Zipf popularity weights.
            w = _zipf_weights(rng, k, zipf)
            # Draw a level for each selected user.
            out_u[sel] = np.asarray(levels, dtype=object)[
                rng.choice(k, int(sel.sum()), p=w)]
        # Broadcast to the identity rows.
        return out_u[iu]

    # DeviceInfo per identity row.
    dev_info = per_family("DeviceInfo", 1.05)
    # Operating system (id_30) per identity row.
    os_str = per_family("id_30", 1.1)
    # Browser (id_31) per identity row.
    browser = per_family("id_31", 1.2)
    # Screen resolution (id_33) per identity row.
    resolution = per_family("id_33", 1.0)

    # Identity rows of ring users.
    ring_rows = ring[iu]
    # Fraud rings reuse a pool of 3 Android devices.
    ring_pool = rng.choice(len(vocab["DeviceInfo"]["android"]), 3,
                           replace=False)
    # Pick one pool device per ring row.
    pick = rng.integers(0, 3, int(ring_rows.sum()))
    # Overwrite DeviceInfo on ring rows.
    dev_info[ring_rows] = np.asarray(vocab["DeviceInfo"]["android"],
                                     dtype=object)[ring_pool[pick]]
    # Ring rows share one Android version.
    os_str[ring_rows] = vocab["id_30"]["android"][3]
    # Ring rows share one browser.
    browser[ring_rows] = "chrome generic for android"
    # Ring rows share one mobile resolution.
    resolution[ring_rows] = vocab["id_33"]["mobile"][7]
    # Mask the four device columns and repair their level coverage.
    for name, arr, levels in (
            ("DeviceInfo", dev_info, sum(vocab["DeviceInfo"].values(), [])),
            ("id_30", os_str, sum(vocab["id_30"].values(), [])),
            ("id_31", browser, sum(vocab["id_31"].values(), [])),
            ("id_33", resolution, sum(vocab["id_33"].values(), []))):
        # Exact random within-table mask.
        miss = _mask_exact(rng, m, ID_MISSING[name])
        # object copy of the values.
        arr = arr.astype(object)
        # Blank the missing rows.
        arr[miss] = None
        # Ensure every vocabulary level occurs at least once.
        ensure_level_coverage(arr, levels, rng)
        # Store the column.
        ident[name] = arr
    # DeviceType from the OS family (not from the ring override).
    dtype_s = np.where(np.isin(ifam, ["ios", "android"]), "mobile",
                       "desktop").astype(object)
    # Exact random mask (32.45 % within the identity table).
    dtype_s[_mask_exact(rng, m, ID_MISSING["DeviceType"])] = None
    # Store DeviceType.
    ident["DeviceType"] = dtype_s

    def cat(levels: List[str], probs: List[float], shift: List[float],
            name: str) -> ObjectArray:
        """
        Draw a categorical identity field with a fraud tilt and exact mask.

        Parameters
        ----------
        levels : list of str
            Category labels.
        probs : list of float
            Base probabilities of the labels.
        shift : list of float
            Tilt of each label's log-odds on the row propensity.
        name : str
            Column name, used to look up its missing share.

        Returns
        -------
        numpy.ndarray of object
            One label (or None) per identity row.
        """
        # Base log-weights.
        logw = np.log(np.asarray(probs))
        # Gumbel-max choice tilted by the row propensity.
        idx = _gumbel_choice(rng, logw, np.asarray(shift), ifu)
        # Map indices to labels.
        out = np.asarray(levels, dtype=object)[idx]
        # Exact random within-table mask.
        out[_mask_exact(rng, m, ID_MISSING[name])] = None
        # Return the column.
        return out

    # id_12: NotFound / Found.
    ident["id_12"] = cat(["NotFound", "Found"], [0.76, 0.24], [0.2, -0.2],
                         "id_12")
    # id_15: Found / New / Unknown; "New" leans risky.
    id15 = cat(["Found", "New", "Unknown"], [0.62, 0.30, 0.08],
               [-0.3, 0.5, 0.1], "id_15")
    # Store id_15.
    ident["id_15"] = id15
    # id_16: Found / NotFound.
    ident["id_16"] = cat(["Found", "NotFound"], [0.85, 0.15], [-0.1, 0.2],
                         "id_16")
    # id_23: proxy type; anonymous and hidden proxies lean risky.
    ident["id_23"] = cat(["IP_PROXY:TRANSPARENT", "IP_PROXY:ANONYMOUS",
                          "IP_PROXY:HIDDEN"], [0.70, 0.18, 0.12],
                         [0.0, 0.6, 0.3], "id_23")
    # id_27: Found / NotFound, no fraud tilt.
    ident["id_27"] = cat(["Found", "NotFound"], [0.98, 0.02], [0.0, 0.0],
                         "id_27")
    # id_28: "New" where id_15 is "New", otherwise "Found".
    id28 = np.where(id15 == "New", "New", "Found").astype(object)
    # Exact random within-table mask.
    id28[_mask_exact(rng, m, ID_MISSING["id_28"])] = None
    # Store id_28.
    ident["id_28"] = id28
    # id_29: Found / NotFound.
    ident["id_29"] = cat(["Found", "NotFound"], [0.52, 0.48], [-0.2, 0.2],
                         "id_29")
    # id_34: match status; status 1 leans risky.
    ident["id_34"] = cat(["match_status:2", "match_status:1"], [0.85, 0.15],
                         [0.0, 0.3], "id_34")
    # id_35..id_38: T / F flags; "F" leans risky.
    for name, pt in (("id_35", 0.55), ("id_36", 0.15), ("id_37", 0.80),
                     ("id_38", 0.47)):
        # Draw the flag with base P(T) = pt.
        ident[name] = cat(["T", "F"], [pt, 1.0 - pt], [0.0, 0.25], name)

    def num(values: AnyArray, name: str) -> FloatArray:
        """
        Cast a numeric identity field to float64 and apply its mask.

        Parameters
        ----------
        values : numpy.ndarray
            Numeric values, one per identity row.
        name : str
            Column name, used to look up its missing share.

        Returns
        -------
        numpy.ndarray of float64
            Values with an exact random within-table missing mask.
        """
        # float64 copy.
        out = values.astype(np.float64)
        # Exact random within-table mask.
        out[_mask_exact(rng, m, ID_MISSING[name])] = np.nan
        # Return the column.
        return out

    # id_01: -5 on 80 % of rows, else a multiple of -5 in [-100, 0].
    id01 = np.where(rng.random(m) < 0.80, -5.0,
                    -5.0 * rng.integers(0, 21, m))
    # Store id_01.
    ident["id_01"] = num(id01, "id_01")
    # id_02: log-normal, lower for risky rows, in [1, 999,595].
    ident["id_02"] = num(np.clip(np.floor(np.exp(rng.normal(11.6, 1.5, m)
                                                 - 0.3 * ifu)), 1,
                                 999_595), "id_02")
    # id_03: 0 on 90 % of rows, else an integer in [-13, 10].
    ident["id_03"] = num(np.where(rng.random(m) < 0.9, 0.0,
                                  rng.integers(-13, 11, m)), "id_03")
    # id_04: 0 on 95 % of rows, else an integer in [-28, -1].
    ident["id_04"] = num(np.where(rng.random(m) < 0.95, 0.0,
                                  rng.integers(-28, 0, m)), "id_04")
    # id_05: an integer in [-72, 52] on ~40 % of rows, else 0.
    ident["id_05"] = num(rng.integers(-72, 53, m) * (rng.random(m) < 0.4),
                         "id_05")
    # id_06: an integer in [-99, 0] on ~50 % of rows, else 0.
    ident["id_06"] = num(-rng.integers(0, 100, m) * (rng.random(m) < 0.5),
                         "id_06")
    # id_07: an integer in [-46, 52].
    ident["id_07"] = num(rng.integers(-46, 53, m), "id_07")
    # id_08: an integer in [-100, 0].
    ident["id_08"] = num(-rng.integers(0, 101, m), "id_08")
    # id_09: 0 on 85 % of rows, else an integer in [-36, 25].
    ident["id_09"] = num(np.where(rng.random(m) < 0.85, 0.0,
                                  rng.integers(-36, 26, m)), "id_09")
    # id_10: 0 on 85 % of rows, else an integer in [-100, -1].
    ident["id_10"] = num(np.where(rng.random(m) < 0.85, 0.0,
                                  -rng.integers(1, 101, m)), "id_10")
    # id_11: 100 on 90 % of rows, else U(90, 100) to 2 decimals.
    ident["id_11"] = num(np.where(rng.random(m) < 0.9, 100.0,
                                  np.round(rng.uniform(90, 100, m), 2)),
                         "id_11")
    # id_13: an integer in [10, 64].
    ident["id_13"] = num(rng.integers(10, 65, m), "id_13")
    # id_14: UTC offset in minutes, 60 x an hour in [-11, 12].
    ident["id_14"] = num(60.0 * rng.choice(np.arange(-11, 13), m,
                                           p=_zipf_weights(rng, 24, 1.4)),
                         "id_14")
    # id_17: 166 on 60 % of rows, else an integer in [100, 229].
    ident["id_17"] = num(np.where(rng.random(m) < 0.6, 166.0,
                                  rng.integers(100, 230, m)), "id_17")
    # id_18: an integer in [10, 29].
    ident["id_18"] = num(rng.integers(10, 30, m), "id_18")
    # id_19: an integer in [100, 671].
    ident["id_19"] = num(rng.integers(100, 672, m), "id_19")
    # id_20: an integer in [100, 661].
    ident["id_20"] = num(rng.integers(100, 662, m), "id_20")
    # id_21: an integer in [100, 854].
    ident["id_21"] = num(rng.integers(100, 855, m), "id_21")
    # id_22: an integer in [10, 44].
    ident["id_22"] = num(rng.integers(10, 45, m), "id_22")
    # id_24: an integer in [11, 26].
    ident["id_24"] = num(rng.integers(11, 27, m), "id_24")
    # id_25: an integer in [100, 548].
    ident["id_25"] = num(rng.integers(100, 549, m), "id_25")
    # id_26: an integer in [100, 216].
    ident["id_26"] = num(rng.integers(100, 217, m), "id_26")
    # id_32: colour depth 24, 32, 16 or 0.
    ident["id_32"] = num(rng.choice([24.0, 32.0, 16.0, 0.0], m,
                                    p=[0.55, 0.43, 0.019, 0.001]), "id_32")

    # ---- latent fraud logit and labels -----------------------------------
    # Short alias for the weight table.
    w = LOGIT_WEIGHTS
    # Purchaser domain is one of four risky domains.
    pmail_risky = np.isin(pm, ["anonymous.com", "protonmail.com",
                               "mail.com", "outlook.es"])
    # Both domains present and different.
    mismatch = (pm != rm) & pd.notna(pm) & pd.notna(rm)
    # Mobile device indicator (False on rows without identity).
    mobile = np.zeros(n, dtype=bool)
    # Set it from DeviceType on identity rows.
    mobile[id_rows] = ident["DeviceType"] == "mobile"
    # New-device indicator (False on rows without identity).
    new_dev = np.zeros(n, dtype=bool)
    # Set it from id_15 on identity rows.
    new_dev[id_rows] = ident["id_15"] == "New"
    # Risky-browser indicator (False on rows without identity).
    risky_browser = np.zeros(n, dtype=bool)
    # Browser string matches generic|samsung|android|webview (the
    # pandas stubs cannot tell that the filled Series holds strings).
    risky_browser[id_rows] = pd.Series(
        ident["id_31"]).fillna("").str.contains(  # type: ignore[misc]
            "generic|samsung|android|webview").to_numpy()
    # Amount has a fraction of a cent (more than two decimals).
    cents = np.abs(amt * 100.0 - np.round(amt * 100.0)) > 1e-6
    # Unscaled latent logit: the sum of the terms below.
    logit = (
        # User propensity and fraud-ring membership.
        w["user"] * u_risk[user] + w["ring"] * ring[user]
        # Product effects (W is the reference).
        + w["C"] * (product == "C") + w["S"] * (product == "S")
        + w["H"] * (product == "H") + w["R"] * (product == "R")
        # New account (D1 <= 1 day).
        + w["new_account"] * (d1_days <= 1.0)
        # Burst: C1 >= 4 on an account at most 30 days old.
        + w["burst"] * ((c1 >= 4.0) & (d1_days <= 30.0))
        # Credit card.
        + w["credit"] * (col["card6"] == "credit")
        # Risky purchaser domain and purchaser/recipient mismatch.
        + w["risky_email"] * pmail_risky + w["mismatch"] * mismatch
        # U-shaped effect of log amount around 4.3.
        + w["amount_u"] * (np.log(amt) - 4.3) ** 2
        # Mobile device and new device.
        + w["mobile"] * mobile + w["id15_new"] * new_dev
        # Risky browser.
        + w["risky_browser"] * risky_browser
        # dist1 above 100 (missing counts as 0).
        + w["far"] * (np.nan_to_num(d1, nan=0.0) > 100.0)
        # M4 == "F", and sub-cent amounts.
        + w["m4_f"] * (col["M4"] == "F") + w["cents"] * cents)
    # Exactly 20,663 frauds from the scaled logit, label stream (1, 1).
    col["isFraud"] = logistic_labels(signal_scale * logit, N_POS,
                                     child_rng(STREAM_IEEE, 1))

    # Assemble the transaction frame in canonical order.
    tx = pd.DataFrame({name: col[name] for name in COLUMNS_TX})
    # Integer columns.
    for name in INT_COLUMNS_TX:
        # Cast to int64.
        tx[name] = tx[name].astype(np.int64)
    # Text columns.
    for name in OBJECT_COLUMNS_TX:
        # Cast to object.
        tx[name] = tx[name].astype(object)
    # Every other column is float64.
    for name in COLUMNS_TX:
        # Skip the integer and text columns.
        if name not in INT_COLUMNS_TX + OBJECT_COLUMNS_TX:
            # Cast to float64.
            tx[name] = tx[name].astype(np.float64)
    # Assemble the identity frame in canonical order.
    idf = pd.DataFrame({name: ident[name] for name in COLUMNS_ID})
    # The key is int64.
    idf["TransactionID"] = idf["TransactionID"].astype(np.int64)
    # Float identity columns.
    for name in FLOAT_COLUMNS_ID:
        # Cast to float64.
        idf[name] = idf[name].astype(np.float64)
    # Text identity columns.
    for name in OBJECT_COLUMNS_ID:
        # Cast to object.
        idf[name] = idf[name].astype(object)
    # Diagnostics recorded in the manifest.
    info: Dict[str, object] = {
        "signal_scale": signal_scale,
        "latent_logit_sd": float(np.std(signal_scale * logit)),
        "fraud_rate_identity_rows": float(
            col["isFraud"][has_id].mean()),
        "fraud_rate_no_identity_rows": float(
            col["isFraud"][~has_id].mean())}
    # Return both frames and the diagnostics.
    return tx, idf, info
