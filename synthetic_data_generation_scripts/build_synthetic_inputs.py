"""
Build the three SYNTHETIC input tables and their manifest.

Writes, into ``synthetic_csv/`` next to this file:

* ``application_train.csv``  307,511 x 122, UTF-8 with BOM, nulls empty
* ``train_transaction.csv``  590,540 x 394, UTF-8, numeric nulls empty,
  object-column nulls written as the literal token ``NaN`` (the
  convention the study's reader, ``keep_default_na=False`` with
  ``na_values=['', 'NA']``, is built around)
* ``train_identity.csv``     144,233 x 41, UTF-8, nulls empty
* ``SYNTHETIC_MANIFEST.json`` provenance, hashes and spec resolutions

Every value is synthetic. These files are unit fixtures for exercising
the pipeline; they must never be used to validate R2 reproduction
targets (AGENTS.md, section 1.3).

Usage::

    python build_synthetic_inputs.py [--out DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

import tfd_synthetic_home_credit as hc
import tfd_synthetic_ieee as ieee
from tfd_synthetic_common import MASTER_SEED, sha256_file, write_csv_atomic

LOGGER: logging.Logger = logging.getLogger("tfd_synthetic.build")

HERE: Path = Path(__file__).resolve().parent
DEFAULT_OUT: Path = HERE / "synthetic_csv"
MANIFEST_NAME: str = "SYNTHETIC_MANIFEST.json"

# Recorded deliberately so nobody mistakes these files for Kaggle data.
SYNTHETIC_TAG: str = (
    "SYNTHETIC FIXTURE - generated data, not the Kaggle Home Credit or "
    "IEEE-CIS files. Use only for pipeline/unit-fixture tests clearly "
    "tagged as synthetic; never to validate R2 reproduction targets.")

SPEC_RESOLUTIONS: List[Dict[str, str]] = [
    {"item": "TransactionID range",
     "spec": "unique, within [2,987,000, 3,577,539], non-contiguous "
             "(Task 4 Step 1)",
     "resolution": "Contiguous 2,987,000..3,577,539. The closed range "
                   "holds exactly 590,540 integers, so a unique 590,540-"
                   "row key inside it cannot be non-contiguous. The "
                   "Task 4 non-contiguity check is unsatisfiable and "
                   "will also fail on the canonical file."},
    {"item": "DeviceType missingness",
     "spec": "83.5 % missing (joined frame) vs ~65 % within identity",
     "resolution": "Within-identity share 0.3245 so that the joined-frame "
                   "share is (0.75575 + 0.24425 x 0.3245) = 0.835."},
    {"item": "Badly-empty (>93 %) columns",
     "spec": "listed as > 93 % missing",
     "resolution": "Read as joined-frame missingness; identity columns "
                   "are generated at within-table rates that compose to "
                   "the stated joined share."},
    {"item": "Home Credit U_i mean band",
     "spec": "[0.25, 0.30]",
     "resolution": "Synthetic U mean is 0.248, matching the canonical "
                   "missingness totals; logged, not halted on "
                   "(AGENTS.md 4.3)."},
    {"item": "IEEE-CIS U_i mean band",
     "spec": "[0.55, 0.70]",
     "resolution": "Synthetic U mean is 0.469; the spec's own per-column "
                   "missing shares compose to this value over the 432 "
                   "predictive columns. Logged as a diagnostic."},
    {"item": "card4 / card6 level strings",
     "spec": "'amex', 'deferred debit' per spec text",
     "resolution": "Spec strings used (canonical file reads "
                   "'american express', 'debit or credit')."},
    {"item": "M1-M3 missingness",
     "spec": "0 % missing",
     "resolution": "Followed (0 %)."},
    {"item": "id_07 / id_08 dtype",
     "spec": "23 float64 identity columns",
     "resolution": "Float64, completing the 23/17/1 partition."},
    {"item": "id_35-id_38",
     "spec": "2-level T/F",
     "resolution": "No nulls, levels {T, F}."},
    {"item": "M4 level strings",
     "spec": "M1-M9 treated as T/F match flags; the canonical Kaggle M4 "
             "takes the levels M0, M1, M2",
     "resolution": "Departure: the generator writes M4 as T/F only, like "
                   "M1-M3 and M5-M9. The validator's allowed level set "
                   "admits M0/M1/M2, but none occur. Encoded widths and "
                   "the M4 = 'F' fraud term depend on this choice."},
    {"item": "M-block missingness by ProductCD",
     "spec": "per-column missing shares only (M4 0.773 ... M9 0.920)",
     "resolution": "Departure: shares are exact, but the mask score is "
                   "-1.0 * non_W + N(0, 1), so W rows go missing "
                   "preferentially and non-W rows mostly keep their M "
                   "values. This may be the reverse of the source pattern "
                   "and was not calibrated against it."},
    {"item": "Home Credit label drivers",
     "spec": "Figure 9 SHAP ranking (EXT_SOURCE_3, EXT_SOURCE_2, "
             "AMT_GOODS_PRICE, AMT_CREDIT, EXT_SOURCE_1, ...)",
     "resolution": "The latent logit uses Figure 9 features, but its "
                   "weights are not in Figure 9 order: goods/credit "
                   "(+/-2.20) dominate and AMT_ANNUITY's linear weight is "
                   "0 (it enters only via a squared ratio term). The "
                   "realised ranking is in learnability.home_credit."},
    {"item": "Minor generator limitations",
     "spec": "none stated",
     "resolution": "Among numeric identity fields only id_02 carries a "
                   "fraud tilt; TransactionDT carries no signal (no time "
                   "drift); level-coverage repair rewrites a few rows, "
                   "slightly breaking per-user consistency; the search "
                   "that chose the signal scales (0.50, 1.45) is not "
                   "recorded, only the final values; byte-identical "
                   "rebuilds hold only on the recorded library versions."},
]


def _frame_digest(df: pd.DataFrame) -> str:
    """
    Content hash of an in-memory frame, independent of CSV formatting.

    Parameters
    ----------
    df : pandas.DataFrame
        Frame to hash.

    Returns
    -------
    str
        SHA-256 over the column names, dtypes and the row hashes of
        ``pandas.util.hash_pandas_object``.
    """
    digest = hashlib.sha256()
    digest.update("|".join(f"{c}:{df[c].dtype}" for c in df.columns)
                  .encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(df, index=False)
                  .to_numpy().tobytes())
    return digest.hexdigest()


def write_json_atomic(obj: Dict[str, object], path: Path) -> None:
    """
    Write JSON through a temporary file and ``os.replace``.

    Parameters
    ----------
    obj : dict
        JSON-serialisable mapping.
    path : pathlib.Path
        Destination file.
    """
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(obj, handle, indent=2, sort_keys=False)
        handle.write("\n")
    os.replace(tmp, path)


def build(out_dir: Path) -> Dict[str, object]:
    """
    Generate, write and hash the three synthetic tables.

    Parameters
    ----------
    out_dir : pathlib.Path
        Output directory (created if absent).

    Returns
    -------
    dict
        The manifest that was written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    timings: Dict[str, float] = {}

    t0 = time.perf_counter()
    hc_frame, hc_info = hc.generate_home_credit(hc.DEFAULT_SIGNAL_SCALE)
    tx, idf, ieee_info = ieee.generate_ieee(ieee.DEFAULT_SIGNAL_SCALE)
    timings["generate_s"] = round(time.perf_counter() - t0, 1)
    LOGGER.info("generated in %.1f s", timings["generate_s"])

    files = {
        "application_train.csv": (hc_frame, True, None),
        "train_transaction.csv": (
            tx, False, {c: "NaN" for c in ieee.OBJECT_COLUMNS_TX}),
        "train_identity.csv": (idf, False, None),
    }
    record: Dict[str, Dict[str, object]] = {}
    for name, (frame, bom, tokens) in files.items():
        t1 = time.perf_counter()
        path = out_dir / name
        write_csv_atomic(frame, path, bom=bom, object_na_rep=tokens)
        record[name] = {
            "rows": int(frame.shape[0]), "columns": int(frame.shape[1]),
            "bytes": path.stat().st_size, "sha256": sha256_file(path),
            "frame_sha256": _frame_digest(frame),
            "encoding": "utf-8-sig" if bom else "utf-8",
            "null_convention": (
                "object nulls -> literal 'NaN'; numeric nulls -> empty"
                if tokens else "all nulls -> empty field")}
        timings[f"write_{name}_s"] = round(time.perf_counter() - t1, 1)
        LOGGER.info("wrote %s (%d bytes)", name, record[name]["bytes"])

    manifest: Dict[str, object] = {
        "SYNTHETIC": True,
        "tag": SYNTHETIC_TAG,
        "built_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "guideline": "study_revised_inputs_20261118_132748.md",
        "master_seed": MASTER_SEED,
        "rng": "numpy.random.SeedSequence(42, spawn_key=(stream, sub)); "
               "stream 0 = Home Credit, stream 1 = IEEE-CIS",
        "signal_scale": {"home_credit": hc.DEFAULT_SIGNAL_SCALE,
                         "ieee_cis": ieee.DEFAULT_SIGNAL_SCALE},
        "generator_info": {"home_credit": hc_info, "ieee_cis": ieee_info},
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__, "pandas": pd.__version__,
            "platform": platform.platform()},
        "files": record,
        "reader_settings": {
            "application_train.csv": "encoding='utf-8-sig', "
                                     "na_values=['', 'NA', 'NaN'], "
                                     "keep_default_na=False",
            "train_transaction.csv": "keep_default_na=False, "
                                     "na_values=['', 'NA']",
            "train_identity.csv": "pandas defaults"},
        "spec_resolutions": SPEC_RESOLUTIONS,
        "timings": timings,
    }
    write_json_atomic(manifest, out_dir / MANIFEST_NAME)
    return manifest


def main() -> None:
    """
    Command-line entry point.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(message)s")
    manifest = build(args.out.resolve())
    for name, rec in manifest["files"].items():
        LOGGER.info("%s sha256=%s", name, rec["sha256"])


if __name__ == "__main__":
    main()
