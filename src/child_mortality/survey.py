"""Under-5 mortality proxy from household surveys: CD/CEB = children died / children ever born.

Names outside ``child_mortality.__all__`` are internal and can change in any release.
"""

import contextlib
import csv
import errno
import itertools
import logging
import os
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path

lazy import polars as pl

from child_mortality.cube import (
    Bins,
    Check,
    Counts,
    NullMeasures,
    OnInvalid,
    Tally,
    apply_policies,
    check_bins,
    check_limits,
    check_sum_range,
    collect_cube,
    column,
    cube_blocks,
    finest_grain,
    finite_check,
    log_row_report,
    order_number_text,
    validate_inputs,
    weight_checks,
)

__all__ = [
    "DIMENSIONS",
    "cd_ceb_cube",
    "iter_cd_ceb_cube",
    "load_households",
    "load_women",
]

type StrPath = str | os.PathLike[str]

JOIN_KEYS: tuple[str, str] = ("Cluster number", "Household number")
NUMERATOR = "Children died"  # derived: Sons who have died + Daughters who have died
DENOMINATOR = "Total children ever born"
DIMENSIONS: tuple[str, ...] = (
    "Age in 5-year groups",
    "Type of place of residence",
    "Number of household members",
    "Source of drinking water",
    "Time to get to water source (minutes)",
    "Type of toilet facility",
    "Has electricity",
    "Has radio",
    "Age of head of household",
)
NA_VALUES: tuple[str, ...] = ("NA", "")
# The women's sample weight as DHS files write it: an integer with 6 implied decimals.
WEIGHT = "Women's individual sample weight (6 decimals)"
_WEIGHT_SCALE = 1_000_000
# Identifies a woman in DHS files; only used to report repeats.
WOMAN_ID = "caseid"
# Identifiers, never categories: NA or empty in one is missing whatever the null tokens, or two
# women without an id would repeat it and a missing join key would match another. A token of digits
# is a real number in one: with 99 for a missing answer, cluster 99 is still a cluster.
_IDENTIFIERS = (*JOIN_KEYS, WOMAN_ID)

logger = logging.getLogger(__name__)

_DEATH_COLUMNS = ("Sons who have died", "Daughters who have died")
_WOMEN_COUNTS = (DENOMINATOR, *_DEATH_COLUMNS)


def read_strings(path: StrPath, null_values: Sequence[str] = NA_VALUES) -> pl.LazyFrame:
    """Read the named CSV with every column as String, the ``null_values`` as null.

    A value is null if it is one of ``null_values``, quoted or not. An empty field is null only
    if ``""`` is one of them, and the empty string otherwise.

    The whole file is parsed here: reading only the columns a query needs would skip polars'
    check for surplus fields, and the shifted values would be summed.

    Raises:
        ValueError: if a row has more fields than the header, or the header repeats a name, or
            ``null_values`` is not a sequence of strings.
        IsADirectoryError: if ``path`` is a directory.
    """
    tokens = _null_tokens(null_values)
    # Expand "~" exactly as polars does, so that the checks here look at the file polars reads.
    name = os.path.expanduser(path)  # noqa: PTH111 (the Path method raises for "~name.csv")
    if Path(name).is_dir():  # polars would read and concatenate every file in it
        raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), name)
    try:
        frame = _parse(name, tokens)
        _check_last_field(name, tokens)
    except pl.exceptions.DuplicateError as exc:  # polars' renaming clashed with a header name
        raise ValueError(_repeated_header(name) or str(exc)) from exc
    except pl.exceptions.ComputeError as exc:
        if "found more fields than defined" not in str(exc):
            raise
        row = _first_long_row(name)
        subject = "a row" if row is None else f"row {row}"
        raise ValueError(
            f"{name}: {subject} has more fields than the header (perhaps an unquoted comma)"
        ) from exc
    # polars renames a repeated name to "x_duplicated_0"; only then is the header worth rereading
    renamed = any("_duplicated_" in column for column in frame.columns)
    if renamed and (problem := _repeated_header(name)):
        raise ValueError(problem)
    return frame.lazy()


def _null_tokens(null_values: Sequence[str]) -> tuple[str, ...]:
    """``null_values`` as a tuple, read once: it may be needed for two files.

    Raises:
        ValueError: if it is a single string or a mapping (polars' own ``null_values`` may be one,
            by column), or holds anything but strings of valid Unicode.
    """
    if isinstance(null_values, Iterable) and not isinstance(null_values, (str, Mapping)):
        tokens = tuple(null_values)
        if all(isinstance(token, str) for token in tokens):
            for token in tokens:  # an argument in another encoding reaches Python as surrogates
                if token.encode(errors="ignore").decode() != token:
                    raise ValueError(f"null value {token!r} is not valid UTF-8")
            return tokens
    raise ValueError(f"null_values must be a sequence of strings, got {null_values!r}")


def _parse(source: str | bytes, null_values: tuple[str, ...]) -> pl.DataFrame:
    # polars compares a token with the field as written, where a quote inside it is doubled
    quoting = [token for token in null_values if '"' in token]
    frame = pl.scan_csv(
        source,
        infer_schema=False,
        null_values=[token for token in null_values if token not in quoting],
        # polars reads an unquoted empty field as null unless told otherwise, listed or not
        empty_string_is_null="" in null_values,
        glob=False,  # "data[1].csv" is a file name, not a pattern matching "data1.csv"
    ).collect()
    if quoting:
        frame = frame.with_columns(_without(name, quoting) for name in frame.columns)
    return frame


def _without(name: str, tokens: Sequence[str]) -> pl.Expr:
    """The String column ``name`` with the values in ``tokens`` as null."""
    text = column(name)
    return pl.when(~text.is_in(tokens)).then(text).alias(name)


def _check_last_field(name: str, null_values: tuple[str, ...]) -> None:
    """Raise polars' own error if the file ends in a surplus empty field and no newline.

    polars misses that one field, and so accepts the shifted values before it. It is found by
    parsing the file again with the newline added, which only a file ending in a comma needs.
    """
    # OSError: a URL, or compressed data whose last byte happens to be a comma
    with contextlib.suppress(OSError), Path(name).open("rb") as file:
        file.seek(-1, os.SEEK_END)
        if file.read() == b",":
            file.seek(0)
            _parse(file.read() + b"\n", null_values)


def _repeated_header(name: str) -> str | None:
    """The message if the header row as written repeats a name, the empty name included.

    polars reads the header as data here, so quoting, a BOM and compression are handled as in the
    load itself, and a column really called "x_duplicated_0" is not mistaken for a repeat.
    """
    rows = (
        pl.read_csv(
            name,
            has_header=False,
            n_rows=1,
            skip_lines=skip,
            infer_schema=False,
            truncate_ragged_lines=True,  # a long data row is reported by the load, not here
            glob=False,
        ).row(0)
        for skip in itertools.count()
    )
    header = next(row for row in rows if row != (None,))  # blank lines can precede it
    repeated = [column for column, count in Counter(c or "" for c in header).items() if count > 1]
    if not repeated:
        return None
    return f"{name}: the header repeats the column name {', '.join(map(repr, repeated))}"


def _first_long_row(name: str) -> int | None:
    """The 1-based data row of the first row longer than the header, or None if unsure.

    Only used to word an error. The csv module and polars can split a file differently at a quote
    inside a value or a bare carriage return, so give up on either rather than name the wrong row.
    """
    try:
        # newline="\n" keeps a bare carriage return inside its line, where csv rejects it
        with Path(name).open(encoding="utf-8-sig", newline="\n") as file:
            file.seek(0)  # /dev/stdin can be a partly read file; polars reads it from the start
            records = csv.reader(file, strict=True)
            header = next(records, [])
            for row, record in enumerate(records, start=1):
                if not header or '"' in "".join(header + record):
                    return None
                if len(record) > len(header):
                    return row
    except csv.Error, OSError, UnicodeError:
        return None
    return None


def _scan(path: StrPath, null_values: Sequence[str]) -> pl.LazyFrame:
    """Read a survey CSV as String columns, without its unnamed leading pandas index."""
    tokens = _null_tokens(null_values)
    digits = [token for token in tokens if re.fullmatch(r"[0-9][0-9.]*", token)]
    others = [token for token in tokens if token not in digits]
    frame = read_strings(path, others).select(pl.exclude(""))
    missing = {
        name: NA_VALUES if name in _IDENTIFIERS else digits
        for name in frame.collect_schema().names()
    }
    return frame.with_columns(_without(name, found) for name, found in missing.items() if found)


def not_a_number(name: str) -> tuple[pl.Expr, pl.Expr]:
    """The first value of the String column ``name`` that is no number, and its 1-based row."""
    text = column(name)
    unreadable = text.is_not_null() & text.cast(pl.Float64, strict=False).is_null()
    return (
        text.filter(unreadable).first().alias("value"),
        (unreadable.arg_true().min() + 1).alias("row"),
    )


def check_number(name: str, value: str | None, row: int | None) -> None:
    """Raise if ``not_a_number`` found a value in the column ``name``.

    Raises:
        ValueError: if it did.
    """
    if value is None:
        return
    found, token = ("an empty field", '""') if not value else (repr(value), "it")
    raise ValueError(
        f"column {name!r} has {found}, which is not a number (first at row {row}); clean the"
        f" file, or if it means missing list {token} in null_values (CLI: --null-value), together"
        " with the file's other null tokens"
    )


def load_women(path: StrPath, *, null_values: Sequence[str] = NA_VALUES) -> pl.LazyFrame:
    """Read the women's file; the three count columns are Int64, the rest String.

    ``null_values`` are the texts read as null, quoted or not; an empty field is null only if
    ``""`` is one of them. In the join keys and ``caseid``, ``NA`` and the empty field are null
    whatever it says, and a token of digits (``"99"``) is not: there it is a number like any other.

    A count column with a NaN or infinite value is Float64, because Int64 cannot hold one and
    ``on_invalid`` decides what it means. Any other value that is not a whole number is an error.

    Raises:
        ValueError: if a row has more fields than the header, the header repeats a name,
            ``null_values`` is not a sequence of strings, or a count is text that is no number.
        IsADirectoryError: if ``path`` is a directory.
    """
    frame = _scan(path, null_values)
    return frame.with_columns(_counts(frame).values())


def _counts(frame: pl.LazyFrame) -> dict[str, pl.Expr]:
    """The three count columns of ``frame``, which are still text, as ``load_women`` reads them.

    Raises:
        ValueError: if a count is text that is no number.
    """
    counts = {}
    for name in _WOMEN_COUNTS:
        text = pl.col(name)
        number = text.cast(pl.Float64, strict=False)
        ordinary = number.is_finite().fill_null(True)  # null: missing, or text that is no number
        checks = frame.select(ordinary.all(), *not_a_number(name)).collect()
        all_ordinary, value, row = checks.row(0)
        check_number(name, value, row)
        # both casts to Int64 fail on "1.5"
        if all_ordinary:
            counts[name] = text.cast(pl.Int64)
        else:
            counts[name] = pl.coalesce(pl.when(ordinary).then(text).cast(pl.Int64), number)
    return counts


def load_households(path: StrPath, *, null_values: Sequence[str] = NA_VALUES) -> pl.LazyFrame:
    """Read the household file; every column is String. ``null_values`` as in ``load_women``."""
    return _scan(path, null_values)


def _join_women_households(women: pl.LazyFrame, households: pl.LazyFrame) -> pl.LazyFrame:
    """Left-join household columns onto each woman and add the ``Children died`` column.

    ``Children died`` is sons plus daughters who died, and null if either count is null.

    Raises:
        ValueError: if the household keys are not unique.
    """
    duplicated = households.group_by(JOIN_KEYS).len().filter(pl.col("len") > 1).head(1).collect()
    if not duplicated.is_empty():
        raise ValueError(f"household keys {JOIN_KEYS} are not unique")
    joined = women.join(households, on=list(JOIN_KEYS), how="left", suffix="_household")
    sons, daughters = _DEATH_COLUMNS
    # plain +: one unknown count makes the total unknown (sum_horizontal would skip it)
    return joined.with_columns((pl.col(sons) + pl.col(daughters)).alias(NUMERATOR))


def _scale_weight(women: pl.LazyFrame) -> pl.LazyFrame:
    """Turn the sample weight column from text into the weight itself, as Float64.

    Raises:
        ValueError: if there is no such column, or a value in it is text that is no number.
    """
    if WEIGHT not in women.collect_schema():
        raise ValueError(f"columns not found in data: {[WEIGHT]}")
    check_number(WEIGHT, *women.select(not_a_number(WEIGHT)).collect().row(0))
    return women.with_columns(column(WEIGHT).cast(pl.Float64) / _WEIGHT_SCALE)


def _count_checks(counts: Mapping[str, pl.Expr]) -> list[Check]:
    """No count is NaN, infinite or negative, and no more children died than were born.

    ``counts`` reads each count column as a number.

    An unknown count (null or NaN) is left out of the comparison, so the known ones can still be
    too many and the answer does not depend on what ``null_measures`` later makes of a null.
    """
    born = counts[DENOMINATOR]
    sons, daughters = (counts[name].fill_nan(None).fill_null(0) for name in _DEATH_COLUMNS)
    finite = [finite_check(name, counts[name]) for name in _WOMEN_COUNTS]
    negative = [(f"column {name!r} is negative", counts[name] < 0) for name in _WOMEN_COUNTS]
    # not sons + daughters, which could overflow; a negative birth count is reported as that only
    too_many = (born >= 0) & (sons > born - daughters)
    rule = " + ".join(map(repr, _DEATH_COLUMNS)) + f" is more than {DENOMINATOR!r}"
    return [*finite, *negative, (rule, too_many)]


def _check_matches(women: pl.LazyFrame, households: pl.LazyFrame, require_match: bool) -> int:
    """Count the women whose household is not in the household file; warn or raise if any.

    Raises:
        ValueError: if there are any and ``require_match``.
    """
    count, first = (
        women.select(JOIN_KEYS)
        .with_row_index("row", offset=1)
        .join(households.select(JOIN_KEYS), on=list(JOIN_KEYS), how="anti")
        .select(pl.len(), pl.col("row").min())
        .collect()
        .row(0)
    )
    if not count:
        return 0
    subject = "1 woman has" if count == 1 else f"{count:,} women have"
    message = f"{subject} no matching household (first at row {first})"
    if require_match:
        raise ValueError(
            f"{message}; check {' and '.join(map(repr, JOIN_KEYS))} in both files, or unset"
            " require_match (CLI: --require-match) to keep them with missing household values"
        )
    logger.warning("%s; their household values are missing", message)
    return int(count)


def _log_report(
    women: pl.LazyFrame,
    households: pl.LazyFrame,
    unmatched: int,
    counts: Counts,
    finest: pl.DataFrame,
    dims: tuple[str, ...],
) -> None:
    """Log the data-quality summary at INFO; ``women`` are all of them, before any is dropped."""
    joined = women.join(households.select(JOIN_KEYS), on=list(JOIN_KEYS), how="left")
    logger.info("women rows: %s", f"{counts.rows:,}")
    logger.info("household rows: %s", f"{households.select(pl.len()).collect().item():,}")
    logger.info("joined rows: %s", f"{joined.select(pl.len()).collect().item():,}")
    logger.info("unmatched women: %s", f"{unmatched:,}")
    if WOMAN_ID in women.collect_schema():
        known = pl.col(WOMAN_ID).drop_nulls()
        repeats = women.select(known.len() - known.n_unique()).collect().item()
        logger.info("duplicate women ids: %s", f"{repeats:,}")
    else:
        logger.info("duplicate women ids: not checked (no %r column)", WOMAN_ID)
    log_row_report(logger, counts, finest, dims)


def cd_ceb_cube(
    women_path: StrPath,
    households_path: StrPath,
    *,
    dimensions: Sequence[str] = DIMENSIONS,
    max_dims: int | None = None,
    min_rows: int = 1,
    null_measures: NullMeasures = "error",
    on_invalid: OnInvalid = "error",
    require_match: bool = False,
    max_cuts: int | None = None,
    max_cells: int | None = None,
    bins: Bins | None = None,
    null_values: Sequence[str] = NA_VALUES,
    weighted: bool = False,
) -> pl.DataFrame:
    """Children died / children ever born for every cut of the survey dimensions.

    ``null_measures`` is the policy for null counts, as in ``ratio_cube``. It is applied to the
    three count columns of the women's file before the join, so an error names the column as it
    appears in that file and its row there, ``"drop"`` and ``"zero"`` log every woman with an
    unknown count, and under ``"zero"`` each unknown count is 0 on its own.

    ``on_invalid`` says what a NaN, infinite or negative count, or more children died than born,
    means; it is applied with ``null_measures``, to the same file. ``"error"`` (default) raises,
    ``"drop"`` leaves the woman out, ``"warn"`` keeps her values as they are.

    The files are read as text, so a dimension whose values are all plain numbers (household size,
    say) is ordered by number; the others are ordered as strings. ``bins`` is that of
    ``ratio_cube``.

    Without ``weighted``, ``numerator`` and ``denominator`` are Int64. Only a NaN or infinite count
    that ``"warn"`` keeps makes the sum that reads its column a Float64.

    Women without a matching household keep missing household values and are logged at WARNING;
    with ``require_match`` they are an error. A data-quality summary is logged at INFO.

    ``null_values`` are the texts that both files write for a missing value, ``NA`` and the empty
    field by default; see ``load_women``. A value left out of it is kept as a value: it gets its
    own cell, it is not counted as a null by the report, and a column of numbers holding it is
    ordered as strings.

    ``weighted`` applies the women's sample weight, the column ``Women's individual sample weight
    (6 decimals)`` divided by 1,000,000, as ``weight`` does in ``ratio_cube``: ``numerator`` and
    ``denominator`` are Float64 weighted sums and ``weight_sum`` follows ``rows``. A null weight
    follows ``null_measures`` (``"zero"`` raises for it) and a NaN, infinite or negative one
    ``on_invalid``.

    ``max_cuts`` and ``max_cells`` are the limits of ``ratio_cube``. With ``min_rows == 1``, too
    many cuts are refused before either file is read.

    This is the concatenation of the blocks of ``iter_cd_ceb_cube``.

    Raises:
        ValueError: if the arguments or the files are invalid, or a limit is passed.
    """
    blocks = iter_cd_ceb_cube(
        women_path,
        households_path,
        dimensions=dimensions,
        max_dims=max_dims,
        min_rows=min_rows,
        null_measures=null_measures,
        on_invalid=on_invalid,
        require_match=require_match,
        max_cuts=max_cuts,
        max_cells=max_cells,
        bins=bins,
        null_values=null_values,
        weighted=weighted,
    )
    return collect_cube(blocks)


def iter_cd_ceb_cube(
    women_path: StrPath,
    households_path: StrPath,
    *,
    dimensions: Sequence[str] = DIMENSIONS,
    max_dims: int | None = None,
    min_rows: int = 1,
    null_measures: NullMeasures = "error",
    on_invalid: OnInvalid = "error",
    require_match: bool = False,
    max_cuts: int | None = None,
    max_cells: int | None = None,
    bins: Bins | None = None,
    null_values: Sequence[str] = NA_VALUES,
    weighted: bool = False,
) -> Iterator[pl.DataFrame]:
    """``cd_ceb_cube`` one block at a time, as ``iter_ratio_cube`` is to ``ratio_cube``.

    The call itself reads, checks and joins the two files; the cube is computed as its blocks are
    asked for.

    Raises:
        ValueError: as ``cd_ceb_cube``.
    """
    check_limits(dimensions, max_dims, min_rows, max_cuts, max_cells)
    check_bins(dimensions, bins)
    tokens = _null_tokens(null_values)
    everyone = _scan(women_path, tokens)
    households = load_households(households_path, null_values=tokens)
    read = _counts(everyone)
    # A fraction fails here, once per column. In the many expressions of the checks it would fail
    # several times at once, and then polars' threads can panic on stderr.
    everyone.select(read.values()).collect()
    weight = WEIGHT if weighted else None
    measures: tuple[str, ...] = _WOMEN_COUNTS
    checks = _count_checks(read)
    if weighted:
        everyone = _scale_weight(everyone)
        measures, checks = (*measures, WEIGHT), [*checks, *weight_checks(WEIGHT)]
    kept, counts = apply_policies(everyone, measures, null_measures, on_invalid, checks, weight)
    # Read as numbers again: without the women left out, a column may hold only whole numbers.
    women = kept.with_columns(_counts(kept).values())
    if not weighted:
        for summed in ((DENOMINATOR,), _DEATH_COLUMNS):
            check_sum_range(women, summed)
    joined = _join_women_households(women, households)
    if weighted:  # weighted sums are Float64, so sons + daughters is too, and cannot wrap
        # only the total: a death count can be a dimension, whose cells must read "1", not "1.0"
        sons, daughters = (pl.col(name).cast(pl.Float64) for name in _DEATH_COLUMNS)
        joined = joined.with_columns((sons + daughters).alias(NUMERATOR))
    depth = validate_inputs(
        joined.collect_schema(), dimensions, NUMERATOR, DENOMINATOR, max_dims, min_rows, weight
    )
    unmatched = _check_matches(everyone, households, require_match)
    dims = tuple(dimensions)
    finest = finest_grain(
        order_number_text(joined, dims), dims, NUMERATOR, DENOMINATOR, bins, weight
    )
    if logger.isEnabledFor(logging.INFO):
        _log_report(everyone, households, unmatched, counts, finest, dims)
    return cube_blocks(finest, dims, depth, min_rows, Tally(max_cuts, max_cells))
