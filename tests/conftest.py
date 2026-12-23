"""Shared helpers: tiny CSV writers and a naive pure-Python reference implementation."""

import csv
import math
from collections.abc import Mapping, Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

import pytest

type Record = Mapping[str, Any]
type Row = tuple[Any, ...]

DATA_DIR = Path(__file__).parent.parent / "data"
# The sdist has the tests but not the survey files, which would more than double its size.
NO_DATA = "needs the survey CSVs in data/, which the sdist leaves out"
needs_data = pytest.mark.skipif(not DATA_DIR.is_dir(), reason=NO_DATA)

WOMEN_HEADER = (
    "Cluster number",
    "Household number",
    "Age in 5-year groups",
    "Total children ever born",
    "Sons who have died",
    "Daughters who have died",
)
HOUSEHOLD_HEADER = (
    "Cluster number",
    "Household number",
    "Type of place of residence",
    "Age in 5-year groups",
)


def write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[str]]) -> Path:
    """Write a plain CSV file."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def write_indexed_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[str]]) -> Path:
    """Write a CSV with an unnamed leading pandas-style index column."""
    return write_csv(path, ("", *header), [(str(i + 1), *row) for i, row in enumerate(rows)])


def render_value(value: object) -> str | None:
    """A dimension value as the cube's String column shows it, written out per type.

    Enum and Categorical values arrive from ``to_dicts`` as str. Any other type raises, so a new
    dtype needs its own rule here rather than whatever ``str()`` would print.
    """
    match value:
        case None:
            return None
        case str():
            return value
        case bool():  # before int: bool is a subclass of it
            return "true" if value else "false"
        case int():
            return f"{value:d}"
        case float():
            # Two decimals with trailing zeros trimmed to at least one: 10.0, 1.5, 0.25.
            text = f"{value:.2f}"
            assert float(text) == value, f"no rendering rule for {value!r}"
            trimmed = text.rstrip("0")
            return f"{trimmed}0" if trimmed.endswith(".") else trimmed
        case _:
            raise TypeError(f"no rendering rule for {type(value).__name__}")


def _sort_key(
    values: Sequence[object], orders: Sequence[Sequence[str] | None]
) -> tuple[tuple[int, Any], ...]:
    """The order of cells, given their raw values: ascending, then NaN, then missing.

    The rule lives here only. An Enum value arrives as str, so its dimension's declared categories
    are passed in ``orders`` (None for every other dimension).
    """

    def one(value: Any, order: Sequence[str] | None) -> tuple[int, Any]:
        if value is None:
            return 2, 0
        if order is not None:
            return 0, order.index(value)
        if isinstance(value, float) and math.isnan(value):
            return 1, 0
        return 0, value

    return tuple(one(v, o) for v, o in zip(values, orders, strict=True))


def naive_cube(
    records: Sequence[Record],
    dims: Sequence[str],
    numerator: str,
    denominator: str,
    *,
    max_dims: int | None = None,
    min_rows: int = 1,
    null_measures: str = "error",
    enum_orders: Mapping[str, Sequence[str]] | None = None,
) -> list[Row]:
    """Reference implementation: group every cut straight from the raw records.

    Cells are keyed by the raw values, which are rendered as text only in the output.

    ``null_measures`` is the policy for a null numerator or denominator: "error" raises
    ValueError, "drop" skips the whole record, "zero" counts the null as 0 on its own side.
    ``enum_orders`` gives the categories, in declared order, of each Enum dimension.

    Returns tuples shaped like ``ratio_cube(...).rows()``.
    """
    if null_measures not in ("error", "drop", "zero"):
        raise ValueError(null_measures)

    def incomplete(rec: Record) -> bool:
        return rec[numerator] is None or rec[denominator] is None

    if null_measures == "error" and any(incomplete(rec) for rec in records):
        raise ValueError("null measure")
    if null_measures == "drop":
        records = [rec for rec in records if not incomplete(rec)]
    if null_measures == "zero":
        records = [
            {**rec, **{m: 0 for m in (numerator, denominator) if rec[m] is None}} for rec in records
        ]
    # From here no measure is None: a None would fail the sums below rather than count as 0.
    depth = len(dims) if max_dims is None else max_dims
    out: list[Row] = []
    for size in range(1, depth + 1):
        for cut in combinations(dims, size):
            cells: dict[tuple[object, ...], list[float]] = {}
            for rec in records:
                key = tuple(rec[d] for d in cut)
                acc = cells.setdefault(key, [0, 0, 0])
                acc[0] += 1
                acc[1] += rec[numerator]
                acc[2] += rec[denominator]
            orders = [(enum_orders or {}).get(d) for d in cut]
            for key in sorted(cells, key=lambda k: _sort_key(k, orders)):
                rows, num, den = cells[key]
                if rows < min_rows:
                    continue
                values = {d: render_value(v) for d, v in zip(cut, key, strict=True)}
                out.append(
                    (
                        size,
                        "|".join(cut),
                        *[values.get(d) for d in dims],
                        int(rows),
                        float(num),
                        float(den),
                        num / den if den else None,
                    )
                )
    return out


# Some polars builds (seen: 2.0.0 on Linux x86-64) divide via a reciprocal, one ulp off the
# correctly rounded quotient Python computes, so ratios are compared with a relative tolerance.
RATIO_REL_TOL = 1e-12


def ratio_matches(actual: float | None, expected: float | None) -> bool:
    """Both null, or equal within ``RATIO_REL_TOL``."""
    if actual is None or expected is None:
        return actual is expected
    return math.isclose(actual, expected, rel_tol=RATIO_REL_TOL, abs_tol=0.0)


def assert_matches_oracle(
    actual: Sequence[Row], expected: Sequence[Row], *, float_measures: bool = False
) -> None:
    """Every column equal, the last one (``ratio``) within ``RATIO_REL_TOL``.

    With ``float_measures`` the two sums before it get the same tolerance: inexact float addition
    depends on the order of the rows, and the cube adds in a different order from the oracle.
    """
    assert len(actual) == len(expected)
    exact = -3 if float_measures else -1
    for got, want in zip(actual, expected, strict=True):
        assert got[:exact] == want[:exact], (got, want)
        for value, reference in zip(got[exact:], want[exact:], strict=True):
            assert ratio_matches(value, reference), (got, want)


@pytest.fixture
def women_csv(tmp_path: Path) -> Path:
    """Four women in three households; one has NA counts, one has no household."""
    rows = [
        ("1", "1", "20-24", "2", "1", "0"),
        ("1", "1", "25-29", "3", "0", "2"),
        ("1", "2", "20-24", "NA", "NA", "NA"),
        ("9", "9", "30-34", "4", "NA", "1"),
    ]
    return write_indexed_csv(tmp_path / "women.csv", WOMEN_HEADER, rows)


@pytest.fixture
def households_csv(tmp_path: Path) -> Path:
    rows = [
        ("1", "1", "Urban", "40"),
        ("1", "2", "NA", ""),
        ("2", "1", "Rural", "50"),
    ]
    return write_indexed_csv(tmp_path / "household.csv", HOUSEHOLD_HEADER, rows)
