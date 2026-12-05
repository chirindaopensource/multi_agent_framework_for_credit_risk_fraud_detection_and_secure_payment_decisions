"""
Independent validator for the SYNTHETIC input tables.

Re-reads the CSVs exactly as the study's Task 3 reader does and checks
them against ``study_revised_inputs_20261118_132748.md``: shapes,
column order and dtype partitions, class counts and base rates, the
DAYS_EMPLOYED sentinel, missing totals, the M-block ``NaN`` tokens,
identity coverage and the 434-column join, distinct-level counts,
Task 11 retention self-checks, determinism (regenerating in memory and
comparing content hashes) and, with ``--learnability``, the baseline
scores, the encoded width p and the Home Credit SHAP top-20 overlap.

Every check is recorded with expected, observed and pass/fail; a check
that cannot run counts as a failure. Results are written to
``validation_report.json`` and merged into ``SYNTHETIC_MANIFEST.json``.

Usage::

    python validate_synthetic_inputs.py [--dir DIR] [--learnability]
"""

# Postpone evaluation of annotations (no run-time cost for the hints).
from __future__ import annotations

# Command-line parsing.
import argparse
# Manifest loading.
import json
# Check logging.
import logging
# Process exit code.
import sys
# Wall-clock timing of the whole run.
import time
# Filesystem paths.
from pathlib import Path
# Generic typing constructs used in the signatures of this module.
from typing import Any, Callable, Dict, List, Tuple

# NumPy for the TransactionID gap test.
import numpy as np
# pandas reads the CSVs and runs the checks.
import pandas as pd

# Home Credit generator (schema constants and regeneration).
import tfd_synthetic_home_credit as hc
# IEEE-CIS generator (schema constants and regeneration).
import tfd_synthetic_ieee as ieee
# Default directory, manifest name, content hash and JSON writer.
from build_synthetic_inputs import (DEFAULT_OUT, MANIFEST_NAME,
                                    _frame_digest, write_json_atomic)
# File hashing.
from tfd_synthetic_common import sha256_file

# Module logger.
LOGGER: logging.Logger = logging.getLogger("tfd_synthetic.validate")

# The paper's Figure 9 SHAP top 5 (Home Credit).
FIG9_TOP5: List[str] = ["EXT_SOURCE_3", "EXT_SOURCE_2", "AMT_GOODS_PRICE",
                        "AMT_CREDIT", "EXT_SOURCE_1"]
# The paper's Figure 9 SHAP top 20, as encoded feature names.
FIG9_TOP20: List[str] = FIG9_TOP5 + [
    "DAYS_EMPLOYED", "DAYS_BIRTH", "AMT_ANNUITY", "CODE_GENDER_F",
    "DAYS_ID_PUBLISH", "NAME_EDUCATION_TYPE_Higher education",
    "NAME_FAMILY_STATUS_Married", "FLAG_OWN_CAR_N", "FLAG_DOCUMENT_3",
    "DAYS_LAST_PHONE_CHANGE", "OWN_CAR_AGE", "CODE_GENDER_M",
    "NAME_CONTRACT_TYPE_Cash loans", "AMT_REQ_CREDIT_BUREAU_QRT",
    "REGION_RATING_CLIENT_W_CITY"]
# IEEE-CIS columns frequency-encoded by the learnability check.
IEEE_HIGH_CARD: List[str] = ["card1", "card2", "card3", "card5", "addr1",
                             "id_30", "id_31", "id_33", "DeviceInfo"]

# Paper targets and tolerances (AGENTS.md section 7.1): key ->
# (target value, absolute tolerance).
TARGETS: Dict[str, Tuple[float, float]] = {
    "hc_xgb_roc_auc": (0.7607, 0.005), "hc_lr_roc_auc": (0.7487, 0.005),
    "hc_lgbm_roc_auc": (0.7606, 0.005), "hc_lgbm_ap": (0.2522, 0.005),
    "ieee_lr_roc_auc": (0.8596, 0.005), "ieee_xgb_pr_auc": (0.6962, 0.005),
    "ieee_lgbm_roc_auc": (0.9486, 0.005)}


class Report:
    """
    Accumulate named checks.

    Attributes
    ----------
    rows : list of dict of str to object
        One record per check with the keys ``name``, ``expected``,
        ``observed``, ``passed`` and ``kind``.
    """

    def __init__(self) -> None:
        """Start an empty report."""
        # No checks recorded yet.
        self.rows: List[Dict[str, object]] = []

    def check(self, name: str, expected: object, observed: object,
              passed: bool, kind: str = "hard") -> None:
        """
        Record one check.

        Parameters
        ----------
        name : str
            Check name.
        expected, observed : object
            JSON-serialisable values.
        passed : bool
            Outcome.
        kind : {"hard", "target"}
            ``target`` rows compare against paper scores and are
            reported, not counted as structural failures.
        """
        # Append the record (``passed`` coerced to a Python bool).
        self.rows.append({"name": name, "expected": expected,
                          "observed": observed, "passed": bool(passed),
                          "kind": kind})
        # Passes log at INFO, failures at ERROR.
        level = logging.INFO if passed else logging.ERROR
        # Log one line per check.
        LOGGER.log(level, "%-4s %s: expected %s, observed %s",
                   "PASS" if passed else "FAIL", name, expected, observed)

    def run(self, name: str, fn: Callable[[], None]) -> None:
        """
        Run a check group; an exception is recorded as a failure.

        Parameters
        ----------
        name : str
            Group name.
        fn : callable
            Group body, called with no arguments.

        Notes
        -----
        Only ``AssertionError``, ``KeyError``, ``ValueError``,
        ``TypeError``, ``OSError`` and ``RuntimeError`` are caught; any
        other exception propagates.
        """
        # Run the group.
        try:
            # Call the group body.
            fn()
        # A group that raises one of these errors could not run.
        except (AssertionError, KeyError, ValueError, TypeError,
                OSError, RuntimeError) as exc:
            # Record it as a failed hard check.
            self.check(f"{name} (could not run)", "runs", repr(exc), False)


def _is_text(series: pd.Series) -> bool:
    """
    Tell whether a column is text (``object`` or the pandas 3 ``str``).

    Parameters
    ----------
    series : pandas.Series
        Column to test.

    Returns
    -------
    bool
        True when the dtype is not numeric.
    """
    # Any non-numeric dtype counts as text.
    return not pd.api.types.is_numeric_dtype(series)


def _eq(rep: Report, name: str, expected: object, observed: object) -> None:
    """
    Record an exact-equality check.

    Parameters
    ----------
    rep : Report
        Report to append to.
    name : str
        Check name.
    expected, observed : object
        Values compared with ``==``.
    """
    # Pass when the two values are equal.
    rep.check(name, expected, observed, expected == observed)


def _close(rep: Report, name: str, expected: float, observed: float,
           tol: float) -> None:
    """
    Record an absolute-tolerance check.

    Parameters
    ----------
    rep : Report
        Report to append to.
    name : str
        Check name.
    expected : float
        Target value.
    observed : float
        Measured value (recorded rounded to 6 decimals).
    tol : float
        Largest allowed absolute difference.
    """
    # Pass when |observed - expected| <= tol.
    rep.check(name, f"{expected} +/- {tol}", round(float(observed), 6),
              abs(float(observed) - expected) <= tol)


def read_tables(d: Path) -> Dict[str, pd.DataFrame]:
    """
    Read the three tables with the study's Task 3 reader settings.

    Parameters
    ----------
    d : pathlib.Path
        Directory holding the CSVs.

    Returns
    -------
    dict of str to pandas.DataFrame
        Keys ``hc``, ``tx``, ``id``.
    """
    # Home Credit: strip the BOM; "", "NA" and "NaN" are null.
    hc_raw = pd.read_csv(d / "application_train.csv", encoding="utf-8-sig",
                         na_values=["", "NA", "NaN"], keep_default_na=False,
                         low_memory=False)
    # Transactions: only "" and "NA" are null, so "NaN" stays a string.
    tx_raw = pd.read_csv(d / "train_transaction.csv", keep_default_na=False,
                         na_values=["", "NA"], low_memory=False)
    # Identity: pandas defaults.
    id_raw = pd.read_csv(d / "train_identity.csv", low_memory=False)
    # Return the three frames.
    return {"hc": hc_raw, "tx": tx_raw, "id": id_raw}


def check_home_credit(rep: Report, df: pd.DataFrame) -> None:
    """
    Run the structural checks on ``application_train.csv``.

    Parameters
    ----------
    rep : Report
        Report to append to.
    df : pandas.DataFrame
        The table as read by ``read_tables``.
    """
    # Shape 307,511 x 122.
    _eq(rep, "hc.shape", [307_511, 122], list(df.shape))
    # Canonical column order.
    _eq(rep, "hc.column_order", True, list(df.columns) == hc.COLUMNS)
    # Unique key.
    _eq(rep, "hc.SK_ID_CURR unique", True, bool(df["SK_ID_CURR"].is_unique))
    # Exact positive count.
    _eq(rep, "hc.TARGET sum", 24_825, int(df["TARGET"].sum()))
    # Base rate 24,825 / 307,511.
    _close(rep, "hc.base_rate", 0.080729, df["TARGET"].mean(), 1e-4)
    # Columns read as text.
    obj = [c for c in df.columns if _is_text(df[c])]
    # They must be exactly the 16 object columns.
    _eq(rep, "hc.object columns", sorted(hc.OBJECT_COLUMNS), sorted(obj))
    # Flag columns that are integer and hold only 0 and 1.
    flags = [c for c in hc.BINARY_FLAG_COLUMNS
             if pd.api.types.is_integer_dtype(df[c])
             and set(df[c].unique()) <= {0, 1}]
    # All 32 must qualify.
    _eq(rep, "hc.int64 binary flags", 32, len(flags))
    # Numeric predictive columns: not text, flag, key or label.
    num = [c for c in df.columns if c not in obj + hc.BINARY_FLAG_COLUMNS
           + ["SK_ID_CURR", "TARGET"]]
    # There must be 72.
    _eq(rep, "hc.numeric predictive columns", 72, len(num))
    # Exact sentinel count.
    _eq(rep, "hc.DAYS_EMPLOYED == 365243", 55_374,
        int((df["DAYS_EMPLOYED"] == 365_243).sum()))
    # Exact total of missing cells.
    _eq(rep, "hc.total missing cells", 9_152_465, int(df.isna().sum().sum()))
    # Predictive columns (everything but key and label).
    pred = [c for c in df.columns if c not in ("SK_ID_CURR", "TARGET")]
    # There must be 120.
    _eq(rep, "hc.predictive width p0", 120, len(pred))
    # Per-row missing share U_i over the predictive columns.
    u = df[pred].isna().sum(axis=1) / len(pred)
    # Diagnostic band for mean U (a target check, not a hard one).
    rep.check("hc.U mean in [0.25, 0.30] (diagnostic, AGENTS 4.3)",
              "[0.25, 0.30]", round(float(u.mean()), 4),
              0.25 <= u.mean() <= 0.30, kind="target")
    # Coverage of the three bureau scores.
    for col, rate in (("EXT_SOURCE_1", 0.436), ("EXT_SOURCE_2", 0.998),
                      ("EXT_SOURCE_3", 0.802)):
        # Within 0.002 of the canonical coverage.
        _close(rep, f"hc.{col} coverage", rate, df[col].notna().mean(), 2e-3)
    # OWN_CAR_AGE missing share (below the 0.95 drop threshold).
    _close(rep, "hc.OWN_CAR_AGE missing (survives 0.95 filter)", 0.6599,
           df["OWN_CAR_AGE"].isna().mean(), 1e-3)
    # City-adjusted rating takes the levels 1, 2, 3.
    _eq(rep, "hc.REGION_RATING_CLIENT_W_CITY levels", [1, 2, 3],
        sorted(df["REGION_RATING_CLIENT_W_CITY"].unique().tolist()))
    # Money amounts are positive wherever present.
    for col in ("AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"):
        # All non-null values > 0.
        _eq(rep, f"hc.{col} > 0 where present", True,
            bool((df[col].dropna() > 0).all()))
    # Both genders occur (for the CODE_GENDER_F / _M dummies).
    _eq(rep, "hc.CODE_GENDER has F and M", True,
        {"F", "M"} <= set(df["CODE_GENDER"].dropna()))
    # The "Higher education" level exists (a Figure 9 dummy).
    _eq(rep, "hc.'Higher education' level present", True,
        "Higher education" in set(df["NAME_EDUCATION_TYPE"]))
    # FLAG_OWN_CAR is text, so it is one-hot encoded (FLAG_OWN_CAR_N).
    _eq(rep, "hc.FLAG_OWN_CAR is text (OHE branch)", True,
        _is_text(df["FLAG_OWN_CAR"]))


def check_ieee(rep: Report, tx: pd.DataFrame, idf: pd.DataFrame) -> None:
    """
    Run the structural checks on the IEEE-CIS tables and their join.

    Parameters
    ----------
    rep : Report
        Report to append to.
    tx : pandas.DataFrame
        Transaction table as read by ``read_tables``.
    idf : pandas.DataFrame
        Identity table as read by ``read_tables``.
    """
    # Shape 590,540 x 394.
    _eq(rep, "tx.shape", [590_540, 394], list(tx.shape))
    # Canonical column order.
    _eq(rep, "tx.column_order", True, list(tx.columns) == ieee.COLUMNS_TX)
    # Exact fraud count.
    _eq(rep, "tx.isFraud == 1", 20_663, int((tx["isFraud"] == 1).sum()))
    # Exact non-fraud count.
    _eq(rep, "tx.isFraud == 0", 569_877, int((tx["isFraud"] == 0).sum()))
    # Base rate 20,663 / 590,540.
    _close(rep, "tx.base_rate", 0.034990, tx["isFraud"].mean(), 1e-4)
    # The key column.
    tid = tx["TransactionID"]
    # Unique key.
    _eq(rep, "tx.TransactionID unique", True, bool(tid.is_unique))
    # Canonical key range.
    _eq(rep, "tx.TransactionID range", [2_987_000, 3_577_539],
        [int(tid.min()), int(tid.max())])
    # Non-contiguity (a gap > 1 exists); unsatisfiable, so a target check.
    rep.check("tx.TransactionID non-contiguous (unsatisfiable, see "
              "manifest)", True,
              bool((np.diff(np.sort(tid.to_numpy())) > 1).any()),
              bool((np.diff(np.sort(tid.to_numpy())) > 1).any()),
              kind="target")
    # Canonical time range.
    _eq(rep, "tx.TransactionDT range", [86_400, 15_811_131],
        [int(tx["TransactionDT"].min()), int(tx["TransactionDT"].max())])
    # Canonical amount range.
    _eq(rep, "tx.TransactionAmt range", [0.251, 31_937.391],
        [float(tx["TransactionAmt"].min()),
         float(tx["TransactionAmt"].max())])
    # Share of product W.
    _close(rep, "tx.ProductCD W share", 0.889,
           (tx["ProductCD"] == "W").mean(), 1e-4)
    # The M block: literal "NaN" tokens instead of nulls.
    for i in range(1, 10):
        # Column name.
        m = f"M{i}"
        # Number of literal "NaN" strings.
        tok = int((tx[m] == "NaN").sum())
        # Must equal the exact missing count.
        _eq(rep, f"tx.{m} literal 'NaN' tokens == expected share",
            round(ieee.TX_MISSING[m] * len(tx)), tok)
        # The reader must produce no genuine nulls.
        _eq(rep, f"tx.{m} has no genuine nulls", 0, int(tx[m].isna().sum()))
        # Levels other than the token.
        levels = set(tx[m].unique()) - {"NaN"}
        # Must be a subset of the allowed values.
        _eq(rep, f"tx.{m} value levels", True,
            levels <= {"T", "F", "M0", "M1", "M2"})
    # Non-M object columns.
    others = [c for c in ieee.OBJECT_COLUMNS_TX if not c.startswith("M")]
    # Missing share counting both the token and genuine nulls.
    for c in others:
        # Share of "NaN" or null.
        rate = float(((tx[c] == "NaN") | tx[c].isna()).mean())
        # Key into TX_MISSING ("addr" covers addr1 and addr2).
        key = "addr" if c.startswith("addr") else c
        # ProductCD has no entry and is skipped.
        if key in ieee.TX_MISSING:
            # Within 1e-4 of the specified share.
            _close(rep, f"tx.{c} missing share", ieee.TX_MISSING[key],
                   rate, 1e-4)
    # Exact distinct-level counts of the card and address columns.
    for c, k in (("card1", ieee.N_CARD1), ("card2", ieee.N_CARD2),
                 ("card3", ieee.N_CARD3), ("card5", ieee.N_CARD5),
                 ("addr1", ieee.N_ADDR1), ("addr2", ieee.N_ADDR2)):
        # Non-null distinct values.
        _eq(rep, f"tx.{c} distinct levels", k, int(tx[c].nunique()))
    # Missing shares of the columns near the 0.95 threshold.
    for c in ("C5", "D9", "dist2"):
        # Within 1e-4 of the specified share.
        _close(rep, f"tx.{c} missing share", ieee.TX_MISSING[c],
               tx[c].isna().mean(), 1e-4)
    # Task 11 retention: C5 is above 0.95 missing and is dropped.
    _eq(rep, "tx.Task11: C5 > 0.95 (drops)", True,
        bool(tx["C5"].isna().mean() > 0.95))
    # Task 11 retention: D9 and dist2 are kept.
    _eq(rep, "tx.Task11: D9 and dist2 <= 0.95 (survive)", True,
        bool(tx["D9"].isna().mean() <= 0.95
             and tx["dist2"].isna().mean() <= 0.95))

    # Identity shape 144,233 x 41.
    _eq(rep, "id.shape", [144_233, 41], list(idf.shape))
    # Canonical column order.
    _eq(rep, "id.column_order", True, list(idf.columns) == ieee.COLUMNS_ID)
    # Unique key.
    _eq(rep, "id.TransactionID unique", True,
        bool(idf["TransactionID"].is_unique))
    # Number of float columns.
    n_float = sum(pd.api.types.is_float_dtype(idf[c]) for c in idf.columns)
    # Number of text columns.
    n_obj = sum(_is_text(idf[c]) for c in idf.columns)
    # Partition 23 float / 17 object / 1 integer key.
    _eq(rep, "id.dtype partition float/object/int", [23, 17, 1],
        [n_float, n_obj, int(pd.api.types.is_integer_dtype(
            idf["TransactionID"]))])
    # Every identity key exists in the transaction table.
    _eq(rep, "id.keys subset of tx keys", True,
        bool(idf["TransactionID"].isin(tid).all()))
    # Identity coverage kappa.
    kappa = idf["TransactionID"].nunique() / tid.nunique()
    # Must be 144,233 / 590,540.
    _close(rep, "id.coverage kappa", 0.24425, kappa, 1e-4)
    # id_35..id_38 take exactly the levels F and T.
    for c in ("id_35", "id_36", "id_37", "id_38"):
        # Sorted non-null levels.
        _eq(rep, f"id.{c} levels", ["F", "T"],
            sorted(idf[c].dropna().unique().tolist()))
    # Exact distinct-level counts of the device columns.
    for c, k in (("DeviceInfo", ieee.N_DEVICEINFO), ("id_30", ieee.N_ID30),
                 ("id_31", ieee.N_ID31), ("id_33", ieee.N_ID33)):
        # Non-null distinct values.
        _eq(rep, f"id.{c} distinct levels", k, int(idf[c].nunique()))

    # Left-outer one-to-one join on the key.
    merged = tx.merge(idf, on="TransactionID", how="left",
                      validate="one_to_one")
    # Shape 590,540 x 434.
    _eq(rep, "merged.shape", [590_540, 434], list(merged.shape))
    # No overlapping column names.
    _eq(rep, "merged no _x/_y suffixes", 0,
        sum(c.endswith(("_x", "_y")) for c in merged.columns))
    # The join keeps every fraud.
    _eq(rep, "merged isFraud sum", 20_663, int(merged["isFraud"].sum()))
    # DeviceType missing share in the joined frame.
    _close(rep, "merged DeviceType missing share", 0.835,
           merged["DeviceType"].isna().mean(), 1e-3)
    # Predictive columns of the joined frame.
    pred = [c for c in merged.columns if c not in ("TransactionID",
                                                   "isFraud")]
    # There must be 432.
    _eq(rep, "merged predictive width", 432, len(pred))
    # Missing = genuine null or the literal "NaN" token.
    is_null = merged[pred].isna() | (merged[pred] == "NaN")
    # Per-row missing share U_i.
    u = is_null.sum(axis=1) / len(pred)
    # Diagnostic band for mean U (a target check, not a hard one).
    rep.check("ieee.U mean in [0.55, 0.70] (diagnostic, spec band)",
              "[0.55, 0.70]",
              round(float(u.mean()), 4), 0.55 <= u.mean() <= 0.70,
              kind="target")


def check_files(rep: Report, d: Path, manifest: Dict[str, Any]) -> None:
    """
    Check the file hashes against the manifest and a fresh regeneration.

    Parameters
    ----------
    rep : Report
        Report to append to.
    d : pathlib.Path
        Directory holding the CSVs.
    manifest : dict of str to object
        The parsed ``SYNTHETIC_MANIFEST.json``.
    """
    # Regenerate Home Credit at the signal scale in the manifest.
    hc_frame, _ = hc.generate_home_credit(manifest["signal_scale"]
                                          ["home_credit"])
    # Regenerate the IEEE-CIS tables likewise.
    tx, idf, _ = ieee.generate_ieee(manifest["signal_scale"]["ieee_cis"])
    # File name -> regenerated frame.
    regen = {"application_train.csv": hc_frame,
             "train_transaction.csv": tx, "train_identity.csv": idf}
    # Two checks per file.
    for name, rec in manifest["files"].items():
        # The file on disk matches the recorded SHA-256.
        _eq(rep, f"{name} sha256 matches manifest", rec["sha256"],
            sha256_file(d / name))
        # The regenerated frame matches the recorded content hash.
        _eq(rep, f"{name} regenerates identically (determinism)",
            rec["frame_sha256"], _frame_digest(regen[name]))
    # Open the Home Credit file in binary mode.
    with open(d / "application_train.csv", "rb") as handle:
        # Its first three bytes are the UTF-8 BOM.
        _eq(rep, "application_train.csv starts with UTF-8 BOM", True,
            handle.read(3) == b"\xef\xbb\xbf")


def check_learnability(rep: Report, t: Dict[str, pd.DataFrame]
                       ) -> Dict[str, Dict[str, Any]]:
    """
    Check the baseline scores, width p and SHAP overlap.

    Parameters
    ----------
    rep : Report
        Report to append to.
    t : dict of str to pandas.DataFrame
        The read-back tables from ``read_tables``.

    Returns
    -------
    dict of str to dict of str to Any
        ``{"home_credit": ..., "ieee_cis": ...}``, the result
        dictionaries of ``tfd_synthetic_learnability.evaluate``.
    """
    # Imported here so the model libraries are needed only on request.
    from tfd_synthetic_learnability import evaluate
    # Results per dataset.
    out: Dict[str, Dict[str, Any]] = {}
    # Home Credit: LR, XGBoost, LightGBM and TreeSHAP on 20,000 rows.
    r_hc = evaluate(t["hc"], "TARGET", ["SK_ID_CURR", "TARGET"], [],
                    fit_lgbm=True, shap_rows=20_000)
    # Keep the Home Credit results.
    out["home_credit"] = r_hc
    # Encoded width in [200, 260] (a hard check).
    rep.check("hc.p in [200, 260]", "[200, 260]", r_hc["p"],
              200 <= r_hc["p"] <= 260)
    # The synthetic SHAP top 20.
    top20 = r_hc["shap_top_20"]
    # Overlap of the top 5 with Figure 9's top 5.
    ov5 = len(set(top20[:5]) & set(FIG9_TOP5))
    # Overlap of the top 20 with Figure 9's top 20.
    ov20 = len(set(top20) & set(FIG9_TOP20))
    # At least 4 of 5.
    rep.check("hc.SHAP top-5 overlap with Fig. 9", ">= 4", ov5, ov5 >= 4,
              kind="target")
    # At least 12 of 20.
    rep.check("hc.SHAP top-20 overlap with Fig. 9", ">= 12", ov20,
              ov20 >= 12, kind="target")
    # Left-outer join of the IEEE-CIS tables.
    merged = t["tx"].merge(t["id"], on="TransactionID", how="left",
                           validate="one_to_one")
    # The study maps non-M literal 'NaN' to null before modelling.
    for c in ieee.OBJECT_COLUMNS_TX:
        # The M columns keep "NaN" as a level.
        if not c.startswith("M"):
            # Replace the token with a null.
            merged[c] = merged[c].where(merged[c] != "NaN")
    # IEEE-CIS: LR, XGBoost and LightGBM with frequency encoding.
    r_ieee = evaluate(merged, "isFraud", ["TransactionID", "isFraud"],
                      IEEE_HIGH_CARD, fit_lgbm=True)
    # Keep the IEEE-CIS results.
    out["ieee_cis"] = r_ieee
    # Encoded width in [400, 650] (a hard check).
    rep.check("ieee.p in [400, 650]", "[400, 650]", r_ieee["p"],
              400 <= r_ieee["p"] <= 650)
    # Observed scores keyed like TARGETS.
    observed: Dict[str, float] = {
        "hc_xgb_roc_auc": r_hc["xgb_roc_auc"],
        "hc_lr_roc_auc": r_hc["lr_roc_auc"],
        "hc_lgbm_roc_auc": r_hc["lgbm_roc_auc"],
        "hc_lgbm_ap": r_hc["lgbm_ap"],
        "ieee_lr_roc_auc": r_ieee["lr_roc_auc"],
        "ieee_xgb_pr_auc": r_ieee["xgb_ap"],
        "ieee_lgbm_roc_auc": r_ieee["lgbm_roc_auc"]}
    # Compare each score with its paper target.
    for key, (target, tol) in TARGETS.items():
        # Target check within the tolerance.
        rep.check(f"score {key}", f"{target} +/- {tol}",
                  round(observed[key], 4),
                  abs(observed[key] - target) <= tol, kind="target")
    # Return the full results.
    return out


def main() -> int:
    """
    Run the command-line entry point.

    Parses ``--dir`` (default ``DEFAULT_OUT``) and ``--learnability``,
    runs every check group, writes ``validation_report.json`` and
    merges the summary into the manifest.

    Returns
    -------
    int
        Process exit code: 0 when no hard check failed, else 1.
    """
    # Command-line parser.
    parser = argparse.ArgumentParser(description="Validate synthetic CSVs")
    # Directory holding the CSVs and the manifest.
    parser.add_argument("--dir", type=Path, default=DEFAULT_OUT)
    # Also run the model-based checks.
    parser.add_argument("--learnability", action="store_true")
    # Parse the command line.
    args = parser.parse_args()
    # Log INFO and above with a timestamp and level.
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    # Absolute data directory.
    d = args.dir.resolve()
    # Start the timer.
    t0 = time.perf_counter()
    # Empty report.
    rep = Report()
    # Open the manifest.
    with open(d / MANIFEST_NAME, encoding="utf-8") as handle:
        # Parse it.
        manifest = json.load(handle)
    # Filled by the read group.
    tables: Dict[str, pd.DataFrame] = {}

    def _read() -> None:
        """Read the three tables into ``tables``."""
        # Read with the Task 3 settings.
        tables.update(read_tables(d))

    def _home_credit() -> None:
        """Run the Home Credit structural checks."""
        # Check the Home Credit table.
        check_home_credit(rep, tables["hc"])

    def _ieee() -> None:
        """Run the IEEE-CIS structural checks."""
        # Check the transaction and identity tables.
        check_ieee(rep, tables["tx"], tables["id"])

    def _files() -> None:
        """Run the hash and determinism checks."""
        # Check the files against the manifest and a regeneration.
        check_files(rep, d, manifest)

    # Read the tables (a failure is recorded, not raised).
    rep.run("read", _read)
    # Home Credit structural checks.
    rep.run("home_credit", _home_credit)
    # IEEE-CIS structural checks.
    rep.run("ieee", _ieee)
    # Hash and determinism checks.
    rep.run("files", _files)
    # Learnability results (empty unless requested).
    learn: Dict[str, Dict[str, Any]] = {}

    def _learnability() -> None:
        """Run the learnability checks and keep their results."""
        # Fit the models and store the results in ``learn``.
        learn.update(check_learnability(rep, tables))

    # Model-based checks only on request.
    if args.learnability:
        # Run them as one group.
        rep.run("learnability", _learnability)
    # Hard (structural) checks.
    hard = [r for r in rep.rows if r["kind"] == "hard"]
    # Target (paper-score and diagnostic) checks.
    target = [r for r in rep.rows if r["kind"] == "target"]
    # Run summary.
    summary = {
        "hard_checks": len(hard),
        "hard_failed": sum(not r["passed"] for r in hard),
        "target_checks": len(target),
        "target_missed": [r["name"] for r in target if not r["passed"]],
        "seconds": round(time.perf_counter() - t0, 1)}
    # Full report.
    report = {"summary": summary, "checks": rep.rows,
              "learnability": learn}
    # Write the report next to the CSVs.
    write_json_atomic(report, d / "validation_report.json")
    # Merge the summary into the manifest.
    manifest["validation"] = summary
    # Merge the learnability results when they exist.
    if learn:
        # Store them under "learnability".
        manifest["learnability"] = learn
    # Rewrite the manifest atomically.
    write_json_atomic(manifest, d / MANIFEST_NAME)
    # Log the summary.
    LOGGER.info("summary: %s", summary)
    # Exit code 0 only when every hard check passed.
    return 0 if summary["hard_failed"] == 0 else 1


# Run only when executed as a script, not when imported.
if __name__ == "__main__":
    # Exit with the validator's code.
    sys.exit(main())
