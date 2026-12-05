"""
Shared primitives for the TFD synthetic input generators.

Every helper here is exact by construction: category counts are
allocated with the largest-remainder method, top-k selections never
depend on tie order, and level coverage is repaired deterministically.
The generators in ``tfd_synthetic_home_credit`` and
``tfd_synthetic_ieee`` build on these helpers so that every count the
study specification states (``study_revised_inputs_20261118_132748.md``)
is reproduced exactly rather than approximately.

Notes
-----
The module also defines the array type aliases (``FloatArray``,
``IntArray``, ``BoolArray``, ``ObjectArray`` and ``AnyArray``) that the
other generator modules use in their type hints.
"""

# Postpone evaluation of annotations so the aliases below cost nothing
# at run time and forward references need no quoting.
from __future__ import annotations

# Standard-library hashing, used for the SHA-256 file digests.
import hashlib
# Standard-library logging; the module logger is defined below.
import logging
# ``os.replace`` provides the atomic rename used by the CSV writer.
import os
# Filesystem paths are passed around as ``pathlib.Path`` objects.
from pathlib import Path
# Generic typing constructs used in the signatures of this module.
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

# NumPy supplies the random generators and all vectorised arithmetic.
import numpy as np
# ``numpy.typing`` provides the parametrised ``NDArray`` annotation.
import numpy.typing as npt
# pandas is used for value counts and CSV serialisation.
import pandas as pd

# Type alias: one-dimensional array of 64-bit floats.
FloatArray = npt.NDArray[np.float64]
# Type alias: one-dimensional array of 64-bit signed integers.
IntArray = npt.NDArray[np.int64]
# Type alias: one-dimensional boolean mask.
BoolArray = npt.NDArray[np.bool_]
# Type alias: one-dimensional array of Python objects (str, None, ...).
ObjectArray = npt.NDArray[np.object_]
# Type alias: array whose dtype is not fixed (object or float).
AnyArray = npt.NDArray[Any]

# Module logger shared by the generator modules ("tfd_synthetic").
LOGGER: logging.Logger = logging.getLogger("tfd_synthetic")

# Master seed of the study (TFD_STUDY_CONFIG.partition_params.random_state_s).
MASTER_SEED: int = 42

# Stable child-stream index of the Home Credit table.
STREAM_HOME_CREDIT: int = 0
# Stable child-stream index of the IEEE-CIS tables.
STREAM_IEEE: int = 1


def child_rng(stream: int, sub: int = 0) -> np.random.Generator:
    """
    Return the generator for one named stream of the master seed.

    Parameters
    ----------
    stream : int
        Table-level stream index (``STREAM_HOME_CREDIT`` or
        ``STREAM_IEEE``).
    sub : int, default 0
        Sub-stream index within the table.

    Returns
    -------
    numpy.random.Generator
        A PCG64 generator seeded from ``SeedSequence(42)`` with the
        spawn key ``(stream, sub)``; identical on every run.

    Notes
    -----
    Fixing the spawn key, rather than calling ``SeedSequence.spawn``,
    makes each stream independent of how many other streams exist, so
    adding a stream never changes the draws of an existing one.
    """
    # Derive the seed sequence for this (stream, sub) pair of seed 42.
    seq = np.random.SeedSequence(MASTER_SEED, spawn_key=(stream, sub))
    # Wrap it in NumPy's default bit generator (PCG64).
    return np.random.default_rng(seq)


def largest_remainder(total: int,
                      weights: Union[Sequence[float], FloatArray]
                      ) -> IntArray:
    """
    Split an integer total into parts proportional to weights.

    Each part first receives the floor of its exact share
    ``total * w_i / sum(w)``; the units still missing are then given,
    one each, to the parts with the largest fractional remainders.

    Parameters
    ----------
    total : int
        Non-negative integer to split.
    weights : sequence of float or numpy.ndarray of float64
        Non-negative weights with a positive sum.

    Returns
    -------
    numpy.ndarray of int64
        Array whose entries sum to ``total`` exactly.

    Raises
    ------
    ValueError
        If the weights are negative or sum to zero.

    Notes
    -----
    Ties between equal remainders go to the earlier weight, because
    the sort is stable.
    """
    # Convert the weights to a float64 array.
    w = np.asarray(weights, dtype=np.float64)
    # Reject negative weights and weights that sum to zero or less.
    if (w < 0).any() or w.sum() <= 0:
        # Signal invalid weights to the caller.
        raise ValueError("weights must be non-negative with positive sum")
    # Exact (fractional) share of the total for each weight.
    raw = w / w.sum() * total
    # Integer part of every share.
    base = np.floor(raw).astype(np.int64)
    # Units still to hand out after flooring.
    short = int(total - base.sum())
    # Rank the parts by descending fractional remainder (stable ties).
    order = np.argsort(-(raw - base), kind="stable")
    # Give one extra unit to each of the ``short`` largest remainders.
    base[order[:short]] += 1
    # Return the exact integer allocation.
    return base


def top_k(score: FloatArray, k: int,
          eligible: Optional[BoolArray] = None) -> BoolArray:
    """
    Return a boolean mask of the ``k`` highest-scoring eligible rows.

    Parameters
    ----------
    score : numpy.ndarray of float64
        Score vector of length ``n``.
    k : int
        Number of rows to select; must not exceed the eligible count.
    eligible : numpy.ndarray of bool, optional
        Rows allowed to be selected; all rows when omitted.

    Returns
    -------
    numpy.ndarray of bool
        Mask of length ``n`` with exactly ``k`` True entries.

    Raises
    ------
    ValueError
        If ``k`` exceeds the number of eligible rows.

    Notes
    -----
    Equal scores are broken by row order (stable sort), so the result
    never depends on the sorting algorithm.
    """
    # Number of rows.
    n = score.shape[0]
    # Default to every row being eligible.
    elig = np.ones(n, dtype=bool) if eligible is None else eligible
    # Positions of the eligible rows.
    idx = np.flatnonzero(elig)
    # Selecting more rows than are eligible is impossible.
    if k > idx.size:
        # Report the impossible request.
        raise ValueError(f"top_k: k={k} exceeds eligible={idx.size}")
    # Order the eligible rows by descending score (stable ties).
    order = np.argsort(-score[idx], kind="stable")
    # Start from an all-False mask over every row.
    mask = np.zeros(n, dtype=bool)
    # Mark the first ``k`` rows of that order.
    mask[idx[order[:k]]] = True
    # Return the exact selection.
    return mask


def allocate_by_score(score: FloatArray, labels: Sequence[object],
                      counts: Union[Sequence[int], IntArray],
                      eligible: Optional[BoolArray] = None,
                      fill: object = None) -> ObjectArray:
    """
    Assign labels with exact counts, highest scores to the first label.

    Rows are ranked by descending ``score``; the first ``counts[0]``
    eligible rows receive ``labels[0]``, the next ``counts[1]`` receive
    ``labels[1]`` and so on. Noise in the score controls how strongly
    the assignment follows the latent ordering.

    Parameters
    ----------
    score : numpy.ndarray of float64
        Ranking score, length ``n``.
    labels : sequence of object
        Labels in allocation order.
    counts : sequence of int or numpy.ndarray of int64
        Exact count per label; must sum to the eligible row count.
    eligible : numpy.ndarray of bool, optional
        Rows to allocate; other rows receive ``fill``.
    fill : object, optional
        Value for non-eligible rows (``None`` by default).

    Returns
    -------
    numpy.ndarray of object
        Array of length ``n`` holding the assigned labels.

    Raises
    ------
    ValueError
        If the counts do not sum to the eligible row count.
    """
    # Number of rows.
    n = score.shape[0]
    # Default to every row being eligible.
    elig = np.ones(n, dtype=bool) if eligible is None else eligible
    # Positions of the eligible rows.
    idx = np.flatnonzero(elig)
    # The counts must account for every eligible row exactly.
    if int(np.sum(counts)) != idx.size:
        # Report the mismatch between counts and eligible rows.
        raise ValueError(
            f"allocate_by_score: counts sum {int(np.sum(counts))} "
            f"!= eligible rows {idx.size}")
    # Initialise every row with the fill value.
    out = np.full(n, fill, dtype=object)
    # Eligible row positions ordered by descending score (stable ties).
    order = idx[np.argsort(-score[idx], kind="stable")]
    # Cursor into ``order``.
    start = 0
    # Hand out consecutive blocks of the ranking, one block per label.
    for label, cnt in zip(labels, counts):
        # Write this label into the next ``cnt`` ranked rows.
        out[order[start:start + int(cnt)]] = label
        # Advance the cursor past the block just written.
        start += int(cnt)
    # Return the labelled array.
    return out


def exact_shuffle(rng: np.random.Generator, labels: Sequence[object],
                  counts: Union[Sequence[int], IntArray]) -> ObjectArray:
    """
    Return a random permutation of labels repeated to exact counts.

    Parameters
    ----------
    rng : numpy.random.Generator
        Source of randomness.
    labels : sequence of object
        Distinct labels.
    counts : sequence of int or numpy.ndarray of int64
        Exact count per label.

    Returns
    -------
    numpy.ndarray of object
        Array of length ``sum(counts)`` in random order.
    """
    # Repeat each label its exact number of times.
    arr = np.repeat(np.asarray(labels, dtype=object),
                    np.asarray(counts, dtype=np.int64))
    # Permute the repeated labels in place.
    rng.shuffle(arr)
    # Return the shuffled labels.
    return arr


def ensure_level_coverage(values: AnyArray, levels: Sequence[object],
                          rng: np.random.Generator) -> int:
    """
    Make every level appear at least once among the non-null values.

    Absent levels are written over randomly chosen non-null rows whose
    current level occurs at least twice, so no other level is lost.
    The array is modified in place.

    Parameters
    ----------
    values : numpy.ndarray
        Object or float array; nulls are ``None`` or NaN.
    levels : sequence of object
        Every level that must be present.
    rng : numpy.random.Generator
        Source of randomness.

    Returns
    -------
    int
        Number of rows that were rewritten.

    Raises
    ------
    RuntimeError
        If there are too few donor rows to place the absent levels.
    """
    # View the values as a Series to use pandas' null-aware counting.
    ser = pd.Series(values)
    # Occurrences of every non-null level.
    counts = ser.value_counts(dropna=True)
    # Levels that already occur at least once.
    present = set(counts.index.tolist())
    # Required levels that do not occur yet, in the caller's order.
    absent = [lv for lv in levels if lv not in present]
    # Nothing to repair when every level is present.
    if not absent:
        # Report that no row was rewritten.
        return 0
    # Levels with at least two rows can give one row away.
    donors_levels = set(counts[counts >= 2].index.tolist())
    # Positions of rows holding a donor level.
    donor_rows = np.flatnonzero(ser.isin(donors_levels).to_numpy())
    # Visit the donor rows in random order.
    rng.shuffle(donor_rows)
    # Running count of every level, updated as rows are rewritten.
    used: Dict[object, int] = dict(counts.items())
    # Number of rows rewritten so far.
    placed = 0
    # Next donor row to inspect.
    cursor = 0
    # Place each absent level on one donor row.
    for lv in absent:
        # Scan forward until a row that can still give itself away.
        while cursor < donor_rows.size:
            # Candidate donor row.
            row = donor_rows[cursor]
            # Never inspect the same row twice.
            cursor += 1
            # Level currently held by the candidate row.
            cur = values[row]
            # Donate only if the current level keeps at least one row.
            if used.get(cur, 0) >= 2:
                # The donor level loses one row.
                used[cur] -= 1
                # Overwrite the row with the missing level.
                values[row] = lv
                # The missing level now occurs once.
                used[lv] = 1
                # Count the rewrite.
                placed += 1
                # Move on to the next absent level.
                break
        # The loop ran out of donor rows without a ``break``.
        else:
            # Report that the coverage repair cannot be completed.
            raise RuntimeError("ensure_level_coverage: donors exhausted")
    # Return how many rows were rewritten.
    return placed


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    """
    Stream a file through SHA-256.

    Parameters
    ----------
    path : pathlib.Path
        File to hash.
    chunk : int, default 8 MiB
        Read size in bytes.

    Returns
    -------
    str
        Lower-case hexadecimal digest.
    """
    # Fresh SHA-256 state.
    digest = hashlib.sha256()
    # Open the file in binary mode so the bytes are hashed verbatim.
    with open(path, "rb") as handle:

        def _next_block() -> bytes:
            """
            Read the next block of the open file.

            Returns
            -------
            bytes
                Up to ``chunk`` bytes; ``b""`` at end of file.
            """
            # Read at most ``chunk`` bytes.
            return handle.read(chunk)

        # Read fixed-size blocks until ``_next_block`` returns b"" (EOF).
        for block in iter(_next_block, b""):
            # Feed the block to the hash.
            digest.update(block)
    # Return the hexadecimal digest.
    return digest.hexdigest()


def write_csv_atomic(df: pd.DataFrame, path: Path, *, bom: bool,
                     object_na_rep: Optional[Mapping[str, str]] = None,
                     chunk_rows: int = 50_000) -> None:
    """
    Write a frame to CSV through a temporary file and ``os.replace``.

    Numeric nulls are written as empty fields. Object columns listed in
    ``object_na_rep`` have their nulls written as the given literal
    token instead (used for the IEEE-CIS ``NaN`` token convention).

    Parameters
    ----------
    df : pandas.DataFrame
        Frame to write; column order is preserved.
    path : pathlib.Path
        Destination file.
    bom : bool
        Prefix the file with a UTF-8 byte-order mark.
    object_na_rep : mapping of str to str, optional
        Column name to literal null token.
    chunk_rows : int, default 50,000
        Rows per write call, bounding peak memory.

    Notes
    -----
    Rows are written with LF line endings and without the index.
    The destination appears only once it is complete, because the
    temporary file ``<name>.tmp`` replaces it in a single rename.
    """
    # Temporary sibling path, e.g. ``train_transaction.csv.tmp``.
    tmp = path.with_suffix(path.suffix + ".tmp")
    # "utf-8-sig" writes the BOM once at the start of the file.
    encoding = "utf-8-sig" if bom else "utf-8"
    # Private copy of the null-token mapping (empty when not given).
    tokens = dict(object_na_rep or {})
    # Open the temporary file; newline="" leaves line endings to pandas.
    with open(tmp, "w", encoding=encoding, newline="") as handle:
        # Iterate over row blocks of ``chunk_rows`` rows.
        for start in range(0, len(df), chunk_rows):
            # Current block of rows.
            part = df.iloc[start:start + chunk_rows]
            # Substitute literal null tokens only when some are requested.
            if tokens:
                # Copy the block so the caller's frame is not modified.
                part = part.copy()
                # Replace nulls column by column with their token.
                for col, tok in tokens.items():
                    # Keep non-null values; nulls become the token text.
                    part[col] = part[col].astype(object).where(
                        part[col].notna(), tok)
            # Append the block; the header is written with the first one.
            part.to_csv(handle, index=False, header=(start == 0),
                        lineterminator="\n")
    # Atomically move the finished file into place.
    os.replace(tmp, path)


def round_half(x: FloatArray) -> FloatArray:
    """
    Round to the nearest multiple of 0.5.

    Parameters
    ----------
    x : numpy.ndarray of float64
        Values to round.

    Returns
    -------
    numpy.ndarray of float64
        Values on the half-unit grid (ties to even, as ``np.round``).
    """
    # Double, round to an integer, then halve.
    return np.round(x * 2.0) / 2.0


def standardise(x: FloatArray) -> FloatArray:
    """
    Z-score a vector, ignoring NaN in the moments.

    Parameters
    ----------
    x : numpy.ndarray of float64
        Values to standardise.

    Returns
    -------
    numpy.ndarray of float64
        Z-scores; NaN stays NaN. A constant vector is only centred.
    """
    # Mean over the non-null values.
    mu = np.nanmean(x)
    # Population standard deviation over the non-null values.
    sd = np.nanstd(x)
    # Centre and scale; a zero spread is replaced by 1 to avoid 0/0.
    return (x - mu) / (sd if sd > 0 else 1.0)


def logistic_labels(logit: FloatArray, n_pos: int,
                    rng: np.random.Generator) -> IntArray:
    """
    Draw binary labels with an exact positive count.

    A standard-logistic disturbance is added to the latent logit and
    the ``n_pos`` largest perturbed values are labelled 1. This is the
    threshold form of a logistic Bernoulli model whose intercept is
    fixed by the exact class count.

    Parameters
    ----------
    logit : numpy.ndarray of float64
        Latent log-odds, length ``n``.
    n_pos : int
        Exact number of positives.
    rng : numpy.random.Generator
        Source of randomness.

    Returns
    -------
    numpy.ndarray of int64
        Labels in {0, 1} with ``sum == n_pos``.
    """
    # Perturb every logit with an independent Logistic(0, 1) draw.
    noisy = logit + rng.logistic(size=logit.shape[0])
    # Label the ``n_pos`` largest perturbed values 1, the rest 0.
    return top_k(noisy, n_pos).astype(np.int64)


def list_levels(prefix: str, n: int) -> List[str]:
    """
    Build ``n`` distinct synthetic level strings.

    Parameters
    ----------
    prefix : str
        Leading text of every level.
    n : int
        Number of levels.

    Returns
    -------
    list of str
        ``[f"{prefix}{i}" for i in range(n)]``.
    """
    # Append the indices 0 .. n-1 to the prefix.
    return [f"{prefix}{i}" for i in range(n)]
