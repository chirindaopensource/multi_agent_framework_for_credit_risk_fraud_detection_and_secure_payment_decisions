## **Usage Example**

Here is the granular, step-by-step guide to executing the end-to-end pipeline for **"Trusted Financial Data for Agentic Commerce: A Multi-Agent Framework for Credit Risk, Fraud Detection, and Secure Payment Decisions"**. This example builds synthetic stand-ins for the three Kaggle tables the study consumes with the generators in this repository's [`synthetic_data_generation_scripts/`](synthetic_data_generation_scripts/) folder, loads the study configuration from `config.yaml`, ingests the tables through the notebook's own Task 3 reader, and executes the complete research pipeline through the top-level orchestrator `reproduce_study_task_35`.

> **Assumption: a single notebook.** Every callable and module-level constant used below (`run_task_3`, `STUDY_RAW_READER_SCHEMAS`, `reproduce_study_task_35`, the 38 task modules and their helpers) is defined in the one Jupyter notebook of this repository, `multi_agent_framework_for_credit_risk_fraud_detection_and_secure_payment_decisions_draft.ipynb`. There is no package or folder of `.py` modules to import for the pipeline. Run the notebook's cells from the top through the Task 38 cell, then run the cells of this example in the same kernel, with the repository root as the working directory, so that `config.yaml` is found.

**Resources.** The configuration declares a 32 GB RAM minimum (`compute_and_reproducibility.ram_gb_min`): the merged IEEE-CIS frame is about 2 GB before encoding. A full run fits five baselines per dataset, runs a 10,000-resample paired bootstrap and TreeSHAP over the Home Credit test partition, and executes the whole pipeline twice for the determinism check, so it takes hours, not minutes. The three synthetic CSV files take about 874 MB of disk.

### **Step 1: Building the Synthetic Input Tables (`synthetic_data_generation_scripts/`)**

The Home Credit and IEEE-CIS tables are distributed under Kaggle competition rules and are not redistributed here. The generators in `synthetic_data_generation_scripts/` write three synthetic files with the same file names, column names, column order, dtypes, row counts, class counts, missing-cell counts, distinct-level counts and on-disk encodings as the study's input specification:

| File | Shape | Encoding and nulls |
|---|---|---|
| `application_train.csv` | 307,511 × 122 | UTF-8 with BOM; nulls are empty fields |
| `train_transaction.csv` | 590,540 × 394 | UTF-8; numeric nulls are empty; nulls in the object columns are the literal token `NaN` |
| `train_identity.csv` | 144,233 × 41 | UTF-8; nulls are empty fields |
| `SYNTHETIC_MANIFEST.json` | — | Seed, signal scales, SHA-256 hashes, specification resolutions, validation summary |

**Methodology:**
1.  **Exact counts:** row and column counts, the dtype partitions, the class counts (24,825 defaults; 20,663 frauds), the 55,374 `DAYS_EMPLOYED` sentinel rows, the per-column missing shares and the distinct-level counts are hit exactly, not approximately.
2.  **Learnable labels:** each label is drawn from a latent logit plus logistic noise, and the exact positive count is taken as the top $k$. The Home Credit drivers are the features of the paper's Fig. 9 SHAP ranking; IEEE-CIS fraud comes from card-holder propensity, fraud rings, new-account and burst behaviour, and e-mail and browser risk.
3.  **Determinism:** the master seed 42 drives `numpy.random.SeedSequence(42, spawn_key=(stream, sub))`, so a rebuild on the same library versions reproduces the manifest's SHA-256 hashes byte for byte.
4.  **Fixture discipline:** every value is generated. Results computed from these files characterise the fixtures, never the paper; they must not be used to validate the study's reproduction targets.

Build the files from the repository root. The output folder `../tfd_synthetic_inputs/synthetic_csv` is a sibling of the clone, because the files are too large to commit:

```sh
python synthetic_data_generation_scripts/build_synthetic_inputs.py --out ../tfd_synthetic_inputs/synthetic_csv
```

On Windows PowerShell:

```powershell
python synthetic_data_generation_scripts\build_synthetic_inputs.py --out ..\tfd_synthetic_inputs\synthetic_csv
```

Optionally, re-read the files with the study's reader settings and run the structural checks (add `--learnability` to fit the baseline models as well):

```sh
python synthetic_data_generation_scripts/validate_synthetic_inputs.py --dir ../tfd_synthetic_inputs/synthetic_csv
```

The folder's own `README.md` documents every generative recipe, the validator's checks and the known departures from the specification.

### **Step 2: Loading the Configuration (`config.yaml`)**

`config.yaml` holds the notebook's `TFD_STUDY_CONFIG` leaf for leaf: 29 sections, from `meta` and `raw_input_schemas` to `verification_targets`, the two governance templates and `compute_and_reproducibility`. Every value carries its provenance tag (R, I, X, A, E or N) as a comment.

**Methodology:**
1.  **Parsing:** `yaml.safe_load` returns plain dictionaries, lists, strings and numbers; no Python object is constructed.
2.  **Equivalence:** YAML has no tuple type, so tuples of the notebook literal load as lists; the pipeline's validators accept both.
3.  **Validation:** the sections the orchestrator reads first are checked before any data are read.

The parameters printed below are the pre-registered primaries of the decision layer: the uncertainty weight $\delta$ of the fusion operator

$$
R_O(x_i)=\alpha R_C(x_i)+\beta R_F(x_i)+\gamma R_B(x_i)+\delta U(x_i),\qquad \alpha+\beta+\gamma+\delta=1,
$$

the Home Credit score penalty $\lambda$ (Mechanism B) and the IEEE-CIS threshold rescale $\kappa$ (Mechanism A).

```python
# Standard library: read the fixture manifest.
import json

# Standard library: filesystem paths for the configuration and fixtures.
from pathlib import Path

# Standard library: typing names for the helper signatures.
from typing import Any, Dict, List, Tuple

# Third-party: the YAML parser that reads config.yaml.
import yaml


def load_study_configuration(path: Path = Path("config.yaml")
                             ) -> Dict[str, Any]:
    """
    Read ``config.yaml`` into the ``config`` dictionary.

    Parameters
    ----------
    path : Path, optional
        Location of the YAML file. Default is ``config.yaml`` in the
        working directory.

    Returns
    -------
    Dict[str, Any]
        The study configuration, with the same keys and leaves as the
        notebook's ``TFD_STUDY_CONFIG`` (tuples appear as lists).

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the document is not a mapping or lacks a required section.
    """
    # Fail early and clearly when the file is absent.
    if not path.is_file():
        # Name the missing file.
        raise FileNotFoundError(f"configuration not found: {path}")
    # Open the file as UTF-8 text.
    with path.open("r", encoding="utf-8") as handle:
        # Parse safely: plain data only, no arbitrary objects.
        loaded: Any = yaml.safe_load(handle)
    # The document must be a mapping of section names.
    if not isinstance(loaded, dict):
        # Report the defect.
        raise ValueError("config.yaml must hold a mapping at top level.")
    # Sections the orchestrator reads before any stage runs.
    required: Tuple[str, ...] = (
        "raw_input_schemas", "arithmetic_foundation", "partition_params",
        "equation_params", "adaptive_mechanism", "verification_targets",
        "decision_log_template", "deviation_register_template",
        "compute_and_reproducibility",
    )
    # Collect any that are absent.
    missing: List[str] = [name for name in required if name not in loaded]
    # Report every absent section at once.
    if missing:
        # Name them.
        raise ValueError(f"config.yaml lacks sections: {missing}")
    # Return the configuration.
    return loaded


# Read the configuration from the working directory.
config: Dict[str, Any] = load_study_configuration(Path("config.yaml"))

# Confirm the pre-registered primaries that drive Eqs. (8) and (9).
print("delta (Eq. 8):", config["equation_params"]["eq8"]["delta_primary"])
# The Home Credit Mechanism B penalty strength.
print("lambda (HC):", config["adaptive_mechanism"]
      ["HOME_CREDIT_lambda_primary"])
# The IEEE-CIS Mechanism A threshold-rescale strength.
print("kappa (IEEE):", config["adaptive_mechanism"]
      ["IEEE_CIS_kappa_primary"])
```

### **Step 3: Ingesting the Tables through the Task 3 Reader (`run_task_3`)**

The three files are read exactly as the notebook's Study Assembly cell reads the Kaggle files: through `run_task_3` with the canonical reader schemas `STUDY_RAW_READER_SCHEMAS`. The reader applies the declared dtypes (72 float64 numeric columns, 16 object columns and 32 int64 binary flags for Home Credit), keeps the literal `"NaN"` token of the IEEE-CIS object columns as a string (`keep_default_na=False`, `na_values=["", "NA"]`), and writes its validation report and runtime manifest beneath `study_outputs/ingestion`. Before reading, the example refuses any folder whose manifest does not mark the files as synthetic, so a fixture is never mistaken for the Kaggle data.

The frames must satisfy the contracts the pipeline asserts before any model is fitted:

- **Home Credit (`hc_raw`):** 307,511 × 122 in the reader schema's column order; exactly 24,825 defaults (base rate 0.080729; odds 11.3872); exactly 55,374 rows with `DAYS_EMPLOYED = 365243` (about 1,000.67 years), the extract's code for pensioners and the unemployed, which the primary arm keeps in place while Task 5 adds the `DAYS_EMPLOYED_IS_SENTINEL` flag.
- **IEEE-CIS transactions (`ieee_tx_raw`):** 590,540 × 394 in nine blocks, $5+6+2+2+2+14+15+9+339=394$; exactly 20,663 frauds (base rate 0.034990; odds 27.5796); `TransactionID` fills the interval [2,987,000, 3,577,539]; `M1`–`M9` hold `T`, `F` or the literal `"NaN"`, which means "not applicable" and which Task 5 maps to `"NOT_APPLICABLE"`, distinct from `"MISSING"`.
- **IEEE-CIS identities (`ieee_id_raw`):** 144,233 × 41 (the key, 23 float64 and 17 object columns), a coverage of $\kappa_{\mathrm{cov}}=144{,}233/590{,}540\approx 0.244242$ (the configuration rounds it to 0.24425 and checks it to within $10^{-4}$).
- **High cardinality:** `card1` (13,553 codes), `DeviceInfo` (1,786), `id_30`, `id_31`, `id_33`, `card2`, `card3`, `card5` and `addr1` all exceed 100 training levels, so Task 12 frequency-encodes them; without this the one-hot width would exceed 10,000 columns.
- **Left outer join:** Task 6 merges the two IEEE-CIS tables on `TransactionID` to $394+41-1=434$ columns (plus the audit indicator `identity_present`), so about 75.6 percent of transactions carry an entirely missing identity block, which lowers their $C_i$.

The reproduction-added columns `DAYS_EMPLOYED_IS_SENTINEL`, `MISSING_COUNT_iT` and `C_i` are **not** in the files: the pipeline derives them (Tasks 5 and 8). For Home Credit, with its 120 predictive columns,

$$
M_i=\sum_{j=1}^{120}\mathbb{1}\left[x_{ij}^{\mathrm{raw}}\ \mathrm{is\ null}\right],\qquad C_i=1-\frac{M_i}{120},
$$

and for IEEE-CIS the same count runs over the 432 predictive columns of the joined frame.

```python
# The folder that build_synthetic_inputs.py wrote in Step 1.
FIXTURE_DIR: Path = Path("../tfd_synthetic_inputs/synthetic_csv")


def require_synthetic_fixtures(directory: Path) -> Dict[str, Any]:
    """
    Read the fixture manifest and refuse anything not marked synthetic.

    Parameters
    ----------
    directory : Path
        The folder holding the three CSV files and
        ``SYNTHETIC_MANIFEST.json``.

    Returns
    -------
    Dict[str, Any]
        The parsed manifest.

    Raises
    ------
    FileNotFoundError
        If the manifest is absent.
    ValueError
        If the manifest does not carry ``"SYNTHETIC": true``.
    """
    # The manifest written beside the three tables.
    manifest_path: Path = directory / "SYNTHETIC_MANIFEST.json"
    # Fail early when the build of Step 1 has not run.
    if not manifest_path.is_file():
        # Name the missing manifest.
        raise FileNotFoundError(f"fixture manifest not found: "
                                f"{manifest_path}")
    # Open the manifest as UTF-8 text.
    with manifest_path.open("r", encoding="utf-8") as handle:
        # Parse it.
        manifest: Dict[str, Any] = json.load(handle)
    # Only files marked as fixtures may be used here.
    if manifest.get("SYNTHETIC") is not True:
        # Refuse files that are not marked synthetic.
        raise ValueError("the manifest does not mark these files as "
                         "synthetic fixtures.")
    # Return the manifest.
    return manifest


# Check that the files are the marked synthetic fixtures.
fixture_manifest: Dict[str, Any] = require_synthetic_fixtures(FIXTURE_DIR)

# The three source files under the dataset names of the reader schemas.
source_paths: Dict[str, Path] = {
    "hc_raw": FIXTURE_DIR / "application_train.csv",
    "ieee_tx_raw": FIXTURE_DIR / "train_transaction.csv",
    "ieee_id_raw": FIXTURE_DIR / "train_identity.csv",
}

# Ingest through the notebook's Task 3 reader, as the Study Assembly
# cell does: declared dtypes, reader null tokens, shape and key checks.
raw_stage: Dict[str, Any] = run_task_3(
    frames=source_paths,
    schemas=STUDY_RAW_READER_SCHEMAS,
    config=config,
    output_dir=Path("study_outputs") / "ingestion",
)

# Halt unless the reader's aggregate validation report passed.
if not bool(raw_stage["validation_report"]["passed"]):
    # Name the persisted report so the failing check can be read.
    raise RuntimeError("Task 3 ingestion did not pass; see "
                       f"{raw_stage['validation_report_path']}.")

# The attested Home Credit application table.
hc_raw = raw_stage["hc_raw"]
# The attested IEEE-CIS transaction table.
ieee_tx_raw = raw_stage["ieee_tx_raw"]
# The attested IEEE-CIS identity table.
ieee_id_raw = raw_stage["ieee_id_raw"]

# Report the three shapes.
print("hc_raw:", hc_raw.shape)
# (590540, 394) is expected for the transactions.
print("ieee_tx_raw:", ieee_tx_raw.shape)
# (144233, 41) is expected for the identities.
print("ieee_id_raw:", ieee_id_raw.shape)
# Defaults: 24,825 of 307,511 (8.0729 percent).
print("Home Credit defaults:", int(hc_raw["TARGET"].sum()))
# Frauds: 20,663 of 590,540 (3.499 percent).
print("IEEE-CIS frauds:", int(ieee_tx_raw["isFraud"].sum()))
# Identity coverage: 144,233 / 590,540 = 0.244242.
print("coverage kappa:", round(float(raw_stage["coverage_kappa"]), 6))
```

### **Step 4: Executing the Study (`reproduce_study_task_35`)**

`reproduce_study_task_35` is the study interface. Its parameters:

| Parameter | Type | Meaning | Value in this example |
|---|---|---|---|
| `hc_raw` | `pd.DataFrame` | Raw Home Credit application table, (307,511, 122) | the frame from Step 3 |
| `ieee_tx_raw` | `pd.DataFrame` | Raw IEEE-CIS transaction table, (590,540, 394) | the frame from Step 3 |
| `ieee_id_raw` | `pd.DataFrame` | Raw IEEE-CIS identity table, (144,233, 41) | the frame from Step 3 |
| `tfd_study_config` | `Dict[str, Any]` | The study configuration | `config` from Step 2 |
| `output_dir` | `Path` | Artefact root; each pass creates its own timestamped run directory beneath it | `study_outputs/study_run` |
| `stage_provider` | `Optional[Mapping[str, Callable]]`, keyword-only | Stand-in callables for a smoke environment | omitted (default `None`: every authored stage runs) |

The orchestrator validates the frames and the configuration, then runs the 34 stages in the order of `stage_execution_sequence_task_35`, each over its declared dataset scope:

1.  **Environment and governance:** `setup_environment` and `initialize_governance` (Tasks 1–2).
2.  **Ingestion and validation:** the caller-supplied frames are attested and the fifteen schema assertions, the arithmetic foundation and the configuration's consistency are checked (Tasks 3–4).
3.  **Join and cleansing:** the IEEE-CIS merge runs before cleansing, so the post-join missingness capture sees the identity block (Tasks 6, 5 and 8).
4.  **Partitions, EDA and features:** the stratified 80/20 split, the 10 percent validation fold carved from its training side and the SHA-256 anchor of the test index, the exploratory report, the training-only feature audit, frequency encoding and the shared two-branch preprocessor, checked at once by the forensic verifier (Tasks 9–13 and 7).
5.  **Baselines:** class weights and the MLP-only undersample, then Logistic Regression, Random Forest, XGBoost, LightGBM and the MLP, and the eight-metric layer (Tasks 14–20).
6.  **The TFD layer:** trust and uncertainty, the component signals, the fusion operator, the recovered thresholds, the fixed policy and the two adaptive mechanisms (Tasks 22–28), then the paired inference and the rank-invariance gate (Tasks 21 and 29).
7.  **Diagnostics and verification:** calibration, global and local SHAP, fairness and the verification harness (Tasks 30–34).

An `AssertionError` in any stage is re-raised as `ReproductionHaltTask35`, naming the stage and the configuration path it enforces, and no study result is emitted. After both passes the results are compared value by value, and a run manifest is written beneath each pass's run directory.

```python
# Directory that receives every artefact of the run.
output_dir: Path = Path("study_outputs") / "study_run"

# Execute the complete study: Tasks 1-34 on both datasets, twice.
study_result: Dict[str, Any] = reproduce_study_task_35(
    hc_raw=hc_raw,
    ieee_tx_raw=ieee_tx_raw,
    ieee_id_raw=ieee_id_raw,
    tfd_study_config=config,
    output_dir=output_dir,
)

# The twelve declared artefacts of the study.
print(sorted(study_result))
```

**What to expect.** The returned mapping has twelve keys: `table5`, `table6`, `fig5_legend`, `fig6_legend`, `fig7_bars`, `fig8_counts`, `fig9_ranking`, `fairness_report`, `calibration_report`, `verification_report`, `decision_log` and `deviation_register`. Before publication, this example's code was run as written on the fixture CSVs: the three tables passed the `run_task_3` reader contracts, and the orchestrator's first pass ran its first fourteen stages, from `setup_environment` to `configure_imbalance`, on both datasets without an error (about 6.4 minutes on 8 logical CPUs). Model training and the later stages were not run in that check; a full two-pass run takes several hours and needs at least 32 GB of RAM. Every number the run produces on these files is a fixture result: the signal strength of the generators was calibrated so that the baselines land near the paper's scores, which shows that the models behave sensibly, not that the paper is reproduced. To run the study on the Kaggle data, place `application_train.csv`, `train_transaction.csv` and `train_identity.csv` in the working directory and run the notebook's Study Assembly and Study Execution cells, which read them through the same `run_task_3` reader and call the same orchestrator.

### **Summary of the Execution Flow**

1.  **Data:** the repository's generators write three synthetic CSV files that reproduce the Kaggle contracts: shapes, column order and dtypes, label totals, the employment sentinel, the identity coverage, the `M1`–`M9` trichotomy and the per-column missingness.
2.  **Notebook:** all pipeline callables and constants are defined once, in the single project notebook; nothing is imported from `.py` files.
3.  **Configuration:** `config.yaml` is read into `config`, the leaf-for-leaf twin of `TFD_STUDY_CONFIG`.
4.  **Ingestion:** the manifest guard admits only files marked synthetic, and `run_task_3` reads them with the study's declared dtypes and null tokens into `hc_raw`, `ieee_tx_raw` and `ieee_id_raw`.
5.  **Orchestration:** `reproduce_study_task_35` runs Tasks 1 to 34 on both datasets in the frozen stage order, twice, halting with the stage name on any failed assertion.
6.  **Decision layer:** trust $T(x_i)=C_i$, uncertainty $U(x_i)=1-T(x_i)$, the fused score $R_O$ and the three-state rule of Eq. (9) produce Approve, Review and Decline for every test record, under the fixed policy and the dataset's adaptive mechanism.
7.  **Evidence:** the twelve-key study result, the Decision Log, the Deviation Register, the verification report and a run manifest per pass are written beneath `study_outputs/study_run`.
