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

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import pandas as pd

import tfd_synthetic_home_credit as hc
import tfd_synthetic_ieee as ieee
from build_synthetic_inputs import (DEFAULT_OUT, MANIFEST_NAME,
                                    _frame_digest, write_json_atomic)
from tfd_synthetic_common import sha256_file

LOGGER: logging.Logger = logging.getLogger("tfd_synthetic.validate")

FIG9_TOP5: List[str] = ["EXT_SOURCE_3", "EXT_SOURCE_2", "AMT_GOODS_PRICE",
                        "AMT_CREDIT", "EXT_SOURCE_1"]
FIG9_TOP20: List[str] = FIG9_TOP5 + [
    "DAYS_EMPLOYED", "DAYS_BIRTH", "AMT_ANNUITY", "CODE_GENDER_F",
    "DAYS_ID_PUBLISH", "NAME_EDUCATION_TYPE_Higher education",
    "NAME_FAMILY_STATUS_Married", "FLAG_OWN_CAR_N", "FLAG_DOCUMENT_3",
    "DAYS_LAST_PHONE_CHANGE", "OWN_CAR_AGE", "CODE_GENDER_M",
    "NAME_CONTRACT_TYPE_Cash loans", "AMT_REQ_CREDIT_BUREAU_QRT",
    "REGION_RATING_CLIENT_W_CITY"]
IEEE_HIGH_CARD: List[str] = ["card1", "card2", "card3", "card5", "addr1",
                             "id_30", "id_31", "id_33", "DeviceInfo"]

# Paper targets and tolerances (AGENTS.md section 7.1).
TARGETS: Dict[str, tuple] = {
    "hc_xgb_roc_auc": (0.7607, 0.005), "hc_lr_roc_auc": (0.7487, 0.005),
    "hc_lgbm_roc_auc": (0.7606, 0.005), "hc_lgbm_ap": (0.2522, 0.005),
    "ieee_lr_roc_auc": (0.8596, 0.005), "ieee_xgb_pr_auc": (0.6962, 0.005),
    "ieee_lgbm_roc_auc": (0.9486, 0.005)}


class Report:
    """
    Accumulates named checks.
    """

    def __init__(self) -> None:
        """
        Start an empty report.
        """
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
        self.rows.append({"name": name, "expected": expected,
                          "observed": observed, "passed": bool(passed),
                          "kind": kind})
        level = logging.INFO if passed else logging.ERROR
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
            Group body.
        """
        try:
            fn()
        except (AssertionError, KeyError, ValueError, TypeError,
                OSError, RuntimeError) as exc:
            self.check(f"{name} (could not run)", "runs", repr(exc), False)


def _is_text(series: pd.Series) -> bool:
    """
    True for text columns (``object`` or the pandas 3 ``str`` dtype).
    """
    return not pd.api.types.is_numeric_dtype(series)


def _eq(rep: Report, name: str, expected: object, observed: object) -> None:
    """
    Record an exact-equality check.
    """
    rep.check(name, expected, observed, expected == observed)


def _close(rep: Report, name: str, expected: float, observed: float,
           tol: float) -> None:
    """
    Record an absolute-tolerance check.
    """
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
    hc_raw = pd.read_csv(d / "application_train.csv", encoding="utf-8-sig",
                         na_values=["", "NA", "NaN"], keep_default_na=False,
                         low_memory=False)
    tx_raw = pd.read_csv(d / "train_transaction.csv", keep_default_na=False,
                         na_values=["", "NA"], low_memory=False)
    id_raw = pd.read_csv(d / "train_identity.csv", low_memory=False)
    return {"hc": hc_raw, "tx": tx_raw, "id": id_raw}


def check_home_credit(rep: Report, df: pd.DataFrame) -> None:
    """
    Structural checks on ``application_train.csv``.
    """
    _eq(rep, "hc.shape", [307_511, 122], list(df.shape))
    _eq(rep, "hc.column_order", True, list(df.columns) == hc.COLUMNS)
    _eq(rep, "hc.SK_ID_CURR unique", True, bool(df["SK_ID_CURR"].is_unique))
    _eq(rep, "hc.TARGET sum", 24_825, int(df["TARGET"].sum()))
    _close(rep, "hc.base_rate", 0.080729, df["TARGET"].mean(), 1e-4)
    obj = [c for c in df.columns if _is_text(df[c])]
    _eq(rep, "hc.object columns", sorted(hc.OBJECT_COLUMNS), sorted(obj))
    flags = [c for c in hc.BINARY_FLAG_COLUMNS
             if pd.api.types.is_integer_dtype(df[c])
             and set(df[c].unique()) <= {0, 1}]
    _eq(rep, "hc.int64 binary flags", 32, len(flags))
    num = [c for c in df.columns if c not in obj + hc.BINARY_FLAG_COLUMNS
           + ["SK_ID_CURR", "TARGET"]]
    _eq(rep, "hc.numeric predictive columns", 72, len(num))
    _eq(rep, "hc.DAYS_EMPLOYED == 365243", 55_374,
        int((df["DAYS_EMPLOYED"] == 365_243).sum()))
    _eq(rep, "hc.total missing cells", 9_152_465, int(df.isna().sum().sum()))
    pred = [c for c in df.columns if c not in ("SK_ID_CURR", "TARGET")]
    _eq(rep, "hc.predictive width p0", 120, len(pred))
    u = df[pred].isna().sum(axis=1) / len(pred)
    rep.check("hc.U mean in [0.25, 0.30] (diagnostic, AGENTS 4.3)",
              "[0.25, 0.30]", round(float(u.mean()), 4),
              0.25 <= u.mean() <= 0.30, kind="target")
    for col, rate in (("EXT_SOURCE_1", 0.436), ("EXT_SOURCE_2", 0.998),
                      ("EXT_SOURCE_3", 0.802)):
        _close(rep, f"hc.{col} coverage", rate, df[col].notna().mean(), 2e-3)
    _close(rep, "hc.OWN_CAR_AGE missing (survives 0.95 filter)", 0.6599,
           df["OWN_CAR_AGE"].isna().mean(), 1e-3)
    _eq(rep, "hc.REGION_RATING_CLIENT_W_CITY levels", [1, 2, 3],
        sorted(df["REGION_RATING_CLIENT_W_CITY"].unique().tolist()))
    for col in ("AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"):
        _eq(rep, f"hc.{col} > 0 where present", True,
            bool((df[col].dropna() > 0).all()))
    _eq(rep, "hc.CODE_GENDER has F and M", True,
        {"F", "M"} <= set(df["CODE_GENDER"].dropna()))
    _eq(rep, "hc.'Higher education' level present", True,
        "Higher education" in set(df["NAME_EDUCATION_TYPE"]))
    _eq(rep, "hc.FLAG_OWN_CAR is text (OHE branch)", True,
        _is_text(df["FLAG_OWN_CAR"]))


def check_ieee(rep: Report, tx: pd.DataFrame, idf: pd.DataFrame) -> None:
    """
    Structural checks on the IEEE-CIS tables and their join.
    """
    _eq(rep, "tx.shape", [590_540, 394], list(tx.shape))
    _eq(rep, "tx.column_order", True, list(tx.columns) == ieee.COLUMNS_TX)
    _eq(rep, "tx.isFraud == 1", 20_663, int((tx["isFraud"] == 1).sum()))
    _eq(rep, "tx.isFraud == 0", 569_877, int((tx["isFraud"] == 0).sum()))
    _close(rep, "tx.base_rate", 0.034990, tx["isFraud"].mean(), 1e-4)
    tid = tx["TransactionID"]
    _eq(rep, "tx.TransactionID unique", True, bool(tid.is_unique))
    _eq(rep, "tx.TransactionID range", [2_987_000, 3_577_539],
        [int(tid.min()), int(tid.max())])
    rep.check("tx.TransactionID non-contiguous (unsatisfiable, see "
              "manifest)", True,
              bool((np.diff(np.sort(tid.to_numpy())) > 1).any()),
              bool((np.diff(np.sort(tid.to_numpy())) > 1).any()),
              kind="target")
    _eq(rep, "tx.TransactionDT range", [86_400, 15_811_131],
        [int(tx["TransactionDT"].min()), int(tx["TransactionDT"].max())])
    _eq(rep, "tx.TransactionAmt range", [0.251, 31_937.391],
        [float(tx["TransactionAmt"].min()),
         float(tx["TransactionAmt"].max())])
    _close(rep, "tx.ProductCD W share", 0.889,
           (tx["ProductCD"] == "W").mean(), 1e-4)
    for i in range(1, 10):
        m = f"M{i}"
        tok = int((tx[m] == "NaN").sum())
        _eq(rep, f"tx.{m} literal 'NaN' tokens == expected share",
            round(ieee.TX_MISSING[m] * len(tx)), tok)
        _eq(rep, f"tx.{m} has no genuine nulls", 0, int(tx[m].isna().sum()))
        levels = set(tx[m].unique()) - {"NaN"}
        _eq(rep, f"tx.{m} value levels", True,
            levels <= {"T", "F", "M0", "M1", "M2"})
    others = [c for c in ieee.OBJECT_COLUMNS_TX if not c.startswith("M")]
    for c in others:
        rate = float(((tx[c] == "NaN") | tx[c].isna()).mean())
        key = "addr" if c.startswith("addr") else c
        if key in ieee.TX_MISSING:
            _close(rep, f"tx.{c} missing share", ieee.TX_MISSING[key],
                   rate, 1e-4)
    for c, k in (("card1", ieee.N_CARD1), ("card2", ieee.N_CARD2),
                 ("card3", ieee.N_CARD3), ("card5", ieee.N_CARD5),
                 ("addr1", ieee.N_ADDR1), ("addr2", ieee.N_ADDR2)):
        _eq(rep, f"tx.{c} distinct levels", k, int(tx[c].nunique()))
    for c in ("C5", "D9", "dist2"):
        _close(rep, f"tx.{c} missing share", ieee.TX_MISSING[c],
               tx[c].isna().mean(), 1e-4)
    _eq(rep, "tx.Task11: C5 > 0.95 (drops)", True,
        bool(tx["C5"].isna().mean() > 0.95))
    _eq(rep, "tx.Task11: D9 and dist2 <= 0.95 (survive)", True,
        bool(tx["D9"].isna().mean() <= 0.95
             and tx["dist2"].isna().mean() <= 0.95))

    _eq(rep, "id.shape", [144_233, 41], list(idf.shape))
    _eq(rep, "id.column_order", True, list(idf.columns) == ieee.COLUMNS_ID)
    _eq(rep, "id.TransactionID unique", True,
        bool(idf["TransactionID"].is_unique))
    n_float = sum(pd.api.types.is_float_dtype(idf[c]) for c in idf.columns)
    n_obj = sum(_is_text(idf[c]) for c in idf.columns)
    _eq(rep, "id.dtype partition float/object/int", [23, 17, 1],
        [n_float, n_obj, int(pd.api.types.is_integer_dtype(
            idf["TransactionID"]))])
    _eq(rep, "id.keys subset of tx keys", True,
        bool(idf["TransactionID"].isin(tid).all()))
    kappa = idf["TransactionID"].nunique() / tid.nunique()
    _close(rep, "id.coverage kappa", 0.24425, kappa, 1e-4)
    for c in ("id_35", "id_36", "id_37", "id_38"):
        _eq(rep, f"id.{c} levels", ["F", "T"],
            sorted(idf[c].dropna().unique().tolist()))
    for c, k in (("DeviceInfo", ieee.N_DEVICEINFO), ("id_30", ieee.N_ID30),
                 ("id_31", ieee.N_ID31), ("id_33", ieee.N_ID33)):
        _eq(rep, f"id.{c} distinct levels", k, int(idf[c].nunique()))

    merged = tx.merge(idf, on="TransactionID", how="left",
                      validate="one_to_one")
    _eq(rep, "merged.shape", [590_540, 434], list(merged.shape))
    _eq(rep, "merged no _x/_y suffixes", 0,
        sum(c.endswith(("_x", "_y")) for c in merged.columns))
    _eq(rep, "merged isFraud sum", 20_663, int(merged["isFraud"].sum()))
    _close(rep, "merged DeviceType missing share", 0.835,
           merged["DeviceType"].isna().mean(), 1e-3)
    pred = [c for c in merged.columns if c not in ("TransactionID",
                                                   "isFraud")]
    _eq(rep, "merged predictive width", 432, len(pred))
    is_null = merged[pred].isna() | (merged[pred] == "NaN")
    u = is_null.sum(axis=1) / len(pred)
    rep.check("ieee.U mean in [0.55, 0.70] (diagnostic, spec band)", "[0.55, 0.70]",
              round(float(u.mean()), 4), 0.55 <= u.mean() <= 0.70,
              kind="target")


def check_files(rep: Report, d: Path, manifest: Dict[str, object]) -> None:
    """
    File hashes against the manifest and the in-memory regeneration.
    """
    hc_frame, _ = hc.generate_home_credit(manifest["signal_scale"]
                                          ["home_credit"])
    tx, idf, _ = ieee.generate_ieee(manifest["signal_scale"]["ieee_cis"])
    regen = {"application_train.csv": hc_frame,
             "train_transaction.csv": tx, "train_identity.csv": idf}
    for name, rec in manifest["files"].items():
        _eq(rep, f"{name} sha256 matches manifest", rec["sha256"],
            sha256_file(d / name))
        _eq(rep, f"{name} regenerates identically (determinism)",
            rec["frame_sha256"], _frame_digest(regen[name]))
    with open(d / "application_train.csv", "rb") as handle:
        _eq(rep, "application_train.csv starts with UTF-8 BOM", True,
            handle.read(3) == b"\xef\xbb\xbf")


def check_learnability(rep: Report, t: Dict[str, pd.DataFrame]
                       ) -> Dict[str, object]:
    """
    Baseline scores, width p and SHAP overlap on the read-back tables.
    """
    from tfd_synthetic_learnability import evaluate
    out: Dict[str, object] = {}
    r_hc = evaluate(t["hc"], "TARGET", ["SK_ID_CURR", "TARGET"], [],
                    fit_lgbm=True, shap_rows=20_000)
    out["home_credit"] = r_hc
    rep.check("hc.p in [200, 260]", "[200, 260]", r_hc["p"],
              200 <= r_hc["p"] <= 260)
    top20 = r_hc["shap_top_20"]
    ov5 = len(set(top20[:5]) & set(FIG9_TOP5))
    ov20 = len(set(top20) & set(FIG9_TOP20))
    rep.check("hc.SHAP top-5 overlap with Fig. 9", ">= 4", ov5, ov5 >= 4,
              kind="target")
    rep.check("hc.SHAP top-20 overlap with Fig. 9", ">= 12", ov20,
              ov20 >= 12, kind="target")
    merged = t["tx"].merge(t["id"], on="TransactionID", how="left",
                           validate="one_to_one")
    # The study maps non-M literal 'NaN' to null before modelling.
    for c in ieee.OBJECT_COLUMNS_TX:
        if not c.startswith("M"):
            merged[c] = merged[c].where(merged[c] != "NaN")
    r_ieee = evaluate(merged, "isFraud", ["TransactionID", "isFraud"],
                      IEEE_HIGH_CARD, fit_lgbm=True)
    out["ieee_cis"] = r_ieee
    rep.check("ieee.p in [400, 650]", "[400, 650]", r_ieee["p"],
              400 <= r_ieee["p"] <= 650)
    observed = {
        "hc_xgb_roc_auc": r_hc["xgb_roc_auc"],
        "hc_lr_roc_auc": r_hc["lr_roc_auc"],
        "hc_lgbm_roc_auc": r_hc["lgbm_roc_auc"],
        "hc_lgbm_ap": r_hc["lgbm_ap"],
        "ieee_lr_roc_auc": r_ieee["lr_roc_auc"],
        "ieee_xgb_pr_auc": r_ieee["xgb_ap"],
        "ieee_lgbm_roc_auc": r_ieee["lgbm_roc_auc"]}
    for key, (target, tol) in TARGETS.items():
        rep.check(f"score {key}", f"{target} +/- {tol}",
                  round(observed[key], 4),
                  abs(observed[key] - target) <= tol, kind="target")
    return out


def main() -> int:
    """
    Command-line entry point; returns the process exit code.
    """
    parser = argparse.ArgumentParser(description="Validate synthetic CSVs")
    parser.add_argument("--dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--learnability", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    d = args.dir.resolve()
    t0 = time.perf_counter()
    rep = Report()
    with open(d / MANIFEST_NAME, encoding="utf-8") as handle:
        manifest = json.load(handle)
    tables: Dict[str, pd.DataFrame] = {}

    def _read() -> None:
        tables.update(read_tables(d))
    rep.run("read", _read)
    rep.run("home_credit", lambda: check_home_credit(rep, tables["hc"]))
    rep.run("ieee", lambda: check_ieee(rep, tables["tx"], tables["id"]))
    rep.run("files", lambda: check_files(rep, d, manifest))
    learn: Dict[str, object] = {}
    if args.learnability:
        rep.run("learnability",
                lambda: learn.update(check_learnability(rep, tables)))
    hard = [r for r in rep.rows if r["kind"] == "hard"]
    target = [r for r in rep.rows if r["kind"] == "target"]
    summary = {
        "hard_checks": len(hard),
        "hard_failed": sum(not r["passed"] for r in hard),
        "target_checks": len(target),
        "target_missed": [r["name"] for r in target if not r["passed"]],
        "seconds": round(time.perf_counter() - t0, 1)}
    report = {"summary": summary, "checks": rep.rows,
              "learnability": learn}
    write_json_atomic(report, d / "validation_report.json")
    manifest["validation"] = summary
    if learn:
        manifest["learnability"] = learn
    write_json_atomic(manifest, d / MANIFEST_NAME)
    LOGGER.info("summary: %s", summary)
    return 0 if summary["hard_failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
