"""Ratio metrics over every dimensional cut of a table, with iceberg pruning.

Names outside ``child_mortality.__all__`` are internal and can change in any release.
"""

import logging
import math
import operator
from collections import Counter
from collections.abc import Generator, Iterator, Mapping, Sequence
from itertools import combinations, pairwise
from time import monotonic
from typing import Literal, NamedTuple, get_args

lazy import polars as pl

__all__ = ["iter_ratio_cube", "ratio_cube"]

# A cut is a subset of the dimensions, kept in the caller's dimension order.
type Cut = tuple[str, ...]
# What a null numerator or denominator means; see ``ratio_cube``.
type NullMeasures = Literal["error", "drop", "zero"]
# What a row with an invalid value means; see ``ratio_cube``.
type OnInvalid = Literal["error", "drop", "warn"]
# A rule for a row: what to say when it fails, naming the column, and the test that is true then.
type Check = tuple[str, pl.Expr]
# Ascending bin edges by dimension name; see ``ratio_cube``.
type Bins = Mapping[str, Sequence[float]]

_NULL_POLICIES = get_args(NullMeasures.__value__)
_INVALID_POLICIES = get_args(OnInvalid.__value__)

logger = logging.getLogger(__name__)

# A cut as ascending indices into the dimension list.
type Node = tuple[int, ...]

CUT_SEPARATOR = "|"
_MEASURES = ("rows", "numerator", "denominator")
# Rows of the source in a rolled-up cell; the separator keeps it apart from every dimension name.
_GROUPS = f"{CUT_SEPARATOR}groups"
# The sum of the weights inside a weighted cube, written out as "weight_sum". Likewise apart from
# every dimension name, because without weights a dimension may be called "weight_sum".
_WEIGHT = f"{CUT_SEPARATOR}weight_sum"
_NOT_FINITE = "is NaN or infinite"
# Text that reads as a plain integer or decimal: digits, with an optional sign and point.
_PLAIN_NUMBER = r"^[+-]?([0-9]+(\.[0-9]*)?|\.[0-9]+)$"
# Integer measures are summed as Int64, and polars wraps a sum that passes it without a word.
_INT64_MAX = 2**63 - 1
# Seconds between the running lines of a long walk.
_PROGRESS_SECONDS = 5.0
# Marks the log records of progress, so that the CLI can tell them from the report's.
_PROGRESS = {"progress": True}
# Output column names a dimension may not take.
_RESERVED = ("cut_size", "cut", *_MEASURES, "ratio")


class Counts(NamedTuple):
    """Rows read, rows that failed a check, and rows left out: by each policy and in all.

    A row that is null and invalid counts for both policies, and once in ``dropped``.
    """

    rows: int
    invalid: int
    dropped_null: int
    dropped_invalid: int
    dropped: int


class Tally:
    """Count the cuts and cells of one cube, enforce the limits on them and log the progress.

    Call ``count`` once after each roll-up and ``summary`` at the end. A cut is examined when it is
    rolled up and kept when it has a frequent cell. Progress is logged at INFO, and nothing is
    timed unless that level is enabled when the tally is made.
    """

    def __init__(self, max_cuts: int | None = None, max_cells: int | None = None) -> None:
        self.max_cuts, self.max_cells = max_cuts, max_cells
        self.cuts = self.cells = 0  # kept
        # by cut size
        self._examined: Counter[int] = Counter()
        self._kept: Counter[int] = Counter()
        self._cells: Counter[int] = Counter()
        self._logging = logger.isEnabledFor(logging.INFO)
        self._start = self._last = monotonic() if self._logging else 0.0

    def count(self, size: int, cells: int) -> None:
        """Record a rolled-up cut of ``size`` dimensions with ``cells`` frequent cells.

        Raises:
            ValueError: if the cuts or the cells kept so far pass their limit.
        """
        self._examined[size] += 1
        if cells:
            self.cuts += 1
            self.cells += cells
            self._kept[size] += 1
            self._cells[size] += cells
            if self.max_cuts is not None and self.cuts > self.max_cuts:
                raise ValueError(
                    f"stopped at {self.cuts:,} cuts with a frequent cell, more than"
                    f" max_cuts={self.max_cuts:,}; raise min_rows (--min-rows), lower max_dims"
                    " (--max-dims) or raise max_cuts (--max-cuts)"
                )
            if self.max_cells is not None and self.cells > self.max_cells:
                cuts = "1 cut" if self.cuts == 1 else f"{self.cuts:,} cuts"
                raise ValueError(
                    f"stopped at {self.cells:,} cells after {cuts}, more than"
                    f" max_cells={self.max_cells:,}; raise min_rows (--min-rows), lower max_dims"
                    " (--max-dims) or raise max_cells (--max-cells)"
                )
        if self._logging and (now := monotonic()) - self._last >= _PROGRESS_SECONDS:
            self._last = now
            self._log_totals("so far", now)

    def summary(self) -> None:
        """Log one line for each cut size that was examined, then the totals."""
        if not self._logging:
            return
        for size in sorted(self._examined):
            logger.info(
                "cuts of size %d: %s examined, %s kept, %s cells",
                size,
                f"{self._examined[size]:,}",
                f"{self._kept[size]:,}",
                f"{self._cells[size]:,}",
                extra=_PROGRESS,
            )
        self._log_totals("in total", monotonic())

    def _log_totals(self, when: str, now: float) -> None:
        logger.info(
            "cuts %s: %s examined, %s kept, %s cells, %.1f s elapsed",
            when,
            f"{self._examined.total():,}",
            f"{self.cuts:,}",
            f"{self.cells:,}",
            now - self._start,
            extra=_PROGRESS,
        )


def column(name: str) -> pl.Expr:
    """The column called ``name``, whatever the name looks like.

    ``pl.col`` reads "*" as every column and "^...$" as a regular expression, so a caller's name
    goes through here.
    """
    return pl.selectors.by_name(name) if _is_pattern(name) else pl.col(name)


def _is_pattern(name: str) -> bool:
    """Whether polars would read ``name`` as more than the one column."""
    return name == "*" or (name.startswith("^") and name.endswith("$"))


def _keys(names: Sequence[str]) -> list[str | pl.Expr]:
    """``names`` for ``select``, ``group_by``, ``sort`` and ``join``, which read patterns too.

    Plain names stay strings: polars 2.0 is much slower with expressions, over many small cuts.
    """
    return [column(name) if _is_pattern(name) else name for name in names]


def ratio_cube(
    data: pl.LazyFrame | pl.DataFrame,
    dimensions: Sequence[str],
    numerator: str,
    denominator: str,
    *,
    max_dims: int | None = None,
    min_rows: int = 1,
    null_measures: NullMeasures = "error",
    on_invalid: OnInvalid = "error",
    max_cuts: int | None = None,
    max_cells: int | None = None,
    bins: Bins | None = None,
    weight: str | None = None,
) -> pl.DataFrame:
    """Compute ``sum(numerator) / sum(denominator)`` for every cell of every cut.

    A cut is a subset of 1..``max_dims`` of ``dimensions``; its cells are the value combinations
    that occur in ``data``. Only cells with at least ``min_rows`` input rows are returned.

    The result has columns ``cut_size``, ``cut`` (names joined with ``"|"``), one String column
    per dimension (null when the dimension is not in the cut; a null inside the cut means a
    missing value), ``rows``, ``numerator``, ``denominator`` and ``ratio`` (null when the
    denominator is exactly 0). Rows are ordered by cut size, then cut, then cell values (nulls
    last).

    Values are grouped and ordered in their own dtype and written as text only in the output:
    numbers numerically (-0.0 and 0.0 are one cell; NaN is one cell, after the numbers), an Enum in
    its declared order, False before True, dates and times by time, and strings and Categorical
    values as strings (a Categorical's own order depends on how its values were first seen). A
    String column of numbers is ordered as strings. A Struct is grouped and ordered by its text.

    ``bins`` maps a dimension to strictly ascending edges and replaces its values with the interval
    they fall in, written ``"< a"``, ``"[a, b)"`` (a included, b not) or ``">= z"`` and ordered as
    intervals. A null is still its own cell, and so is NaN, written ``"NaN"``, after the intervals.
    The column must be numeric, or text that reads as numbers.

    Without ``weight``, an integer measure (signed or unsigned, any width) is summed exactly, as
    Int64; any other numeric measure (Float, Decimal) as Float64, so its sums can differ in the
    last digits between runs. ``ratio`` is Float64. The absolute values of an integer measure, in
    the rows left, must add up to less than 2**63, so that no sum can pass Int64.

    ``null_measures`` says what a null numerator or denominator means. ``"error"`` (default)
    raises. ``"drop"`` leaves the whole row out of ``rows``, ``numerator`` and ``denominator``
    (complete-case). ``"zero"`` counts each null as 0 on its own side. For ``"drop"`` and
    ``"zero"`` the number of affected rows is logged at WARNING.

    ``on_invalid`` says what a NaN or infinite numerator or denominator means (negative and
    fractional values are allowed). ``"error"`` (default) raises. ``"drop"`` leaves the whole row
    out. ``"warn"`` keeps it, so a NaN makes the ratio of its cells NaN. For ``"drop"`` and
    ``"warn"`` the number of affected rows is logged at WARNING. A null is not invalid.

    ``weight`` names a numeric column of row weights, and ``ratio`` becomes
    ``sum(weight * numerator) / sum(weight * denominator)``. ``numerator`` and ``denominator`` are
    then those two weighted sums, Float64 even for integers, and a column ``weight_sum`` (Float64),
    the sum of the weights of the rows counted, follows ``rows``. All three can differ in the last
    digits between runs. ``rows``, and so ``min_rows``, stay unweighted: they count rows, not an
    effective sample size. The weight column cannot be a dimension or a measure, and no dimension
    may then be called ``weight_sum``. A weight of 0 is allowed. A null weight follows
    ``null_measures``, except that ``"zero"`` raises for it, and a NaN, infinite or negative one
    follows ``on_invalid``.

    ``max_cuts`` and ``max_cells`` bound the cuts with a returned cell and the returned cells;
    None (default) is no limit. A cube over a limit raises instead of being returned in part.
    With ``min_rows == 1`` the number of cuts is known from the arguments, so too many are refused
    before the data is aggregated; otherwise the walk stops when it passes the limit.

    Row counts, and the nulls per dimension in the rows left, are logged at INFO, and so is the
    progress of the walk: a line every few seconds and, at the end, one for each cut size.

    This is the concatenation of the blocks of ``iter_ratio_cube``, which takes less memory when
    the blocks can be used one at a time.

    Raises:
        ValueError: if the arguments or the columns of ``data`` are invalid, or a limit is passed.
    """
    blocks = iter_ratio_cube(
        data,
        dimensions,
        numerator,
        denominator,
        max_dims=max_dims,
        min_rows=min_rows,
        null_measures=null_measures,
        on_invalid=on_invalid,
        max_cuts=max_cuts,
        max_cells=max_cells,
        bins=bins,
        weight=weight,
    )
    return collect_cube(blocks)


def iter_ratio_cube(
    data: pl.LazyFrame | pl.DataFrame,
    dimensions: Sequence[str],
    numerator: str,
    denominator: str,
    *,
    max_dims: int | None = None,
    min_rows: int = 1,
    null_measures: NullMeasures = "error",
    on_invalid: OnInvalid = "error",
    max_cuts: int | None = None,
    max_cells: int | None = None,
    bins: Bins | None = None,
    weight: str | None = None,
) -> Iterator[pl.DataFrame]:
    """``ratio_cube`` one block at a time: a frame for each cut that has a cell, in output order.

    The arguments, and the result of concatenating the blocks, are those of ``ratio_cube``. An
    empty cube has no blocks.

    The call itself checks the arguments, applies the two policies and aggregates ``data``, so
    their errors are raised before any block is asked for. With ``min_rows == 1`` each cut is then
    computed when its block is asked for and nothing is kept, so ``max_cells`` can raise after
    some blocks have been returned. With ``min_rows > 1`` the whole pruned walk runs before the
    first block, and its limits raise there.

    Raises:
        ValueError: as ``ratio_cube``.
    """
    lazy = data.lazy()
    depth = validate_inputs(
        lazy.collect_schema(), dimensions, numerator, denominator, max_dims, min_rows, weight
    )
    check_limits(dimensions, max_dims, min_rows, max_cuts, max_cells)
    check_bins(dimensions, bins)
    dims = tuple(dimensions)
    measures: Cut = (numerator, denominator)
    checks = [finite_check(numerator), finite_check(denominator)]
    if weight is not None:
        measures = (*measures, weight)
        checks += weight_checks(weight)
    rows, counts = apply_policies(lazy, measures, null_measures, on_invalid, checks, weight)
    finest = finest_grain(rows, dims, numerator, denominator, bins, weight)
    if logger.isEnabledFor(logging.INFO):
        logger.info("rows read: %s", f"{counts.rows:,}")
        log_row_report(logger, counts, finest, dims)
    return cube_blocks(finest, dims, depth, min_rows, Tally(max_cuts, max_cells))


def cube_blocks(
    finest: pl.DataFrame, dims: Cut, depth: int, min_rows: int, tally: Tally
) -> Generator[pl.DataFrame, None, pl.DataFrame]:
    """Roll the finest grain up into every cut's frequent cells, a block per cut in output order.

    That order is by cut size, then ``itertools.combinations(dims, k)`` order. The generator
    returns the empty cube, with the measure types of ``finest``, for when it yields no block.
    """
    # min_rows above the table size can never be met: skip every cut.
    if not finest.is_empty() and min_rows <= finest["rows"].sum():
        if min_rows == 1:
            # Nothing can be pruned: each cut comes straight from the finest grain, so they can
            # be taken in output order and none has to be kept.
            for size in range(1, depth + 1):
                for node in combinations(range(len(dims)), size):
                    cut = tuple(dims[i] for i in node)
                    cells = _roll_up(finest, cut)
                    tally.count(size, cells.height)
                    yield _format_cells(_order_cells(cells, cut), cut, dims)
        else:
            # The walk's order is not the output order, so its cells are all kept until it ends.
            parts = _walk_cuts(finest, dims, depth, min_rows, tally)
            for node in sorted(parts, key=lambda n: (len(n), n)):
                yield parts.pop(node)
    tally.summary()
    schema = finest.schema
    return _empty_cube(dims, schema["numerator"], schema["denominator"], _WEIGHT in schema)


def or_empty(blocks: Iterator[pl.DataFrame]) -> Iterator[pl.DataFrame]:
    """``blocks``, or if there are none the one empty frame their generator returns."""
    try:
        first = next(blocks)
    except StopIteration as end:
        yield end.value
    else:
        yield first
        yield from blocks


def collect_cube(blocks: Iterator[pl.DataFrame]) -> pl.DataFrame:
    """Concatenate the blocks of a cube; an empty frame with the schema if there are none."""
    return pl.concat(list(or_empty(blocks)))


def validate_inputs(
    schema: pl.Schema,
    dimensions: Sequence[str],
    numerator: str,
    denominator: str,
    max_dims: int | None,
    min_rows: int,
    weight: str | None = None,
) -> int:
    """Check the arguments against ``schema``; return the resolved ``max_dims``."""
    if max_dims is not None:
        _require_int("max_dims", max_dims)
    _require_int("min_rows", min_rows)
    if not dimensions:
        raise ValueError("at least one dimension is required")
    if len(set(dimensions)) != len(dimensions):
        duplicated = sorted({d for d in dimensions if list(dimensions).count(d) > 1})
        raise ValueError(f"duplicate dimensions: {duplicated}")
    if bad := [d for d in dimensions if CUT_SEPARATOR in d]:
        raise ValueError(f"dimension names must not contain {CUT_SEPARATOR!r}: {bad}")
    if clash := [d for d in dimensions if d in _RESERVED]:
        raise ValueError(f"dimension names clash with output columns: {clash}")
    if weight is not None and "weight_sum" in dimensions:
        raise ValueError("dimension names clash with output columns: ['weight_sum']")
    weights = [] if weight is None else [weight]
    used = (*dimensions, numerator, denominator, *weights)
    if missing := [c for c in used if c not in schema]:
        raise ValueError(f"columns not found in data: {sorted(set(missing))}")
    for name in (numerator, denominator, *weights):
        if not schema[name].is_numeric():
            raise ValueError(f"column {name!r} must be numeric, not {schema[name]}")
        if name in dimensions:
            role = "the weight" if name == weight else "a measure"
            raise ValueError(f"column {name!r} cannot be both {role} and a dimension")
    if weight in (numerator, denominator):
        raise ValueError(f"column {weight!r} cannot be both the weight and a measure")
    depth = len(dimensions) if max_dims is None else max_dims
    if not 1 <= depth <= len(dimensions):
        raise ValueError(f"max_dims must be between 1 and {len(dimensions)}, got {max_dims}")
    if min_rows < 1:
        raise ValueError(f"min_rows must be at least 1, got {min_rows}")
    return depth


def check_limits(
    dimensions: Sequence[str],
    max_dims: int | None,
    min_rows: int,
    max_cuts: int | None,
    max_cells: int | None,
) -> None:
    """Check the two limits, and refuse from the arguments alone a cube with too many cuts.

    Only with ``min_rows == 1`` is the number of cuts known in advance. It needs no data, so it
    can be called before any is read. Repeated dimensions and values out of range have no number of
    cuts: they are left to ``validate_inputs``, which names them.

    Raises:
        ValueError: if a limit is not a positive integer or None, ``max_dims`` or ``min_rows`` is
            not an integer, or the cuts exceed ``max_cuts``.
    """
    for name, limit in (("max_cuts", max_cuts), ("max_cells", max_cells)):
        if limit is not None:
            _require_int(name, limit)
            if limit < 1:
                raise ValueError(f"{name} must be at least 1, got {limit}")
    if max_dims is not None:
        _require_int("max_dims", max_dims)
    _require_int("min_rows", min_rows)
    n = len(dimensions)
    depth = n if max_dims is None else max_dims
    if max_cuts is None or min_rows != 1 or len(set(dimensions)) != n or not 1 <= depth <= n:
        return
    cuts = sum(math.comb(n, k) for k in range(1, depth + 1))
    if cuts > max_cuts:
        raise ValueError(
            f"max_dims={depth} over {n} dimensions gives {cuts:,} cuts, more than"
            f" max_cuts={max_cuts:,}; lower max_dims (--max-dims), raise min_rows (--min-rows)"
            " or raise max_cuts (--max-cuts)"
        )


def check_bins(dimensions: Sequence[str], bins: Bins | None) -> None:
    """Check that ``bins`` names dimensions and gives each one strictly ascending finite edges.

    Raises:
        ValueError: if it does not.
    """
    for name, edges in (bins or {}).items():
        if name not in dimensions:
            raise ValueError(f"bins given for {name!r}, which is not one of the dimensions")
        if not edges:
            raise ValueError(f"no bin edges for {name!r}")
        if not all(_is_edge(edge) for edge in edges):
            raise ValueError(
                f"bin edges for {name!r} must be finite numbers (an integer must fit in an Int64),"
                f" got {list(edges)}"
            )
        if any(low >= high for low, high in pairwise(edges)):
            raise ValueError(
                f"bin edges for {name!r} must be strictly ascending, got {list(edges)}"
            )


def _is_edge(value: object) -> bool:
    """A number polars can compare a column with."""
    match value:
        case bool():
            return False
        case int():
            return -_INT64_MAX <= value <= _INT64_MAX
        case float():
            return math.isfinite(value)
    return False


def _require_int(name: str, value: object) -> None:
    """A count must be an int: a bool or a float would pass the range checks and act as one."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if isinstance(value, int):
        return
    try:
        number = operator.index(value)  # type: ignore[arg-type]
    except TypeError:
        raise ValueError(f"{name} must be an integer, got {value!r}") from None
    # A NumPy integer is one too, so say what is wrong with it and what to do.
    kind = f"{type(value).__module__}.{type(value).__qualname__}"
    raise ValueError(f"{name} must be a Python int, got {kind}; pass int({number}) instead")


def finite_check(name: str, value: pl.Expr | None = None) -> Check:
    """A measure, or its ``value`` if the column is still text, must be finite as a Float64."""
    number = (column(name) if value is None else value).cast(pl.Float64)
    return (f"column {name!r} {_NOT_FINITE}", number.is_finite().not_())


def weight_checks(name: str) -> list[Check]:
    """A weight is finite and not negative; 0 is allowed."""
    return [finite_check(name), (f"column {name!r} is negative", column(name) < 0)]


def apply_policies(
    data: pl.LazyFrame,
    measures: Cut,
    null_measures: NullMeasures,
    on_invalid: OnInvalid,
    checks: Sequence[Check],
    weight: str | None = None,
) -> tuple[pl.LazyFrame, Counts]:
    """Apply ``null_measures`` to null measures and ``on_invalid`` to rows that fail a check.

    Both are decided on the values as read, in one pass: a null is never invalid, ``"zero"``
    does not turn it into a value to check, and a row that is null and invalid is dropped once.
    An error names each column, its number of rows and the first one, a 1-based position in
    ``data`` (for a CSV, the data row, not counting the header).

    ``weight`` is the one of ``measures`` that weighs the rows, if any. ``"zero"`` raises for a
    null in it: a row of weight 0 would count in ``rows`` and add nothing to either sum.

    Without a weight, each integer measure must be small enough to sum as Int64 over the rows left
    (weighted sums are Float64). A measure can still be text, with checks that read it as a number:
    then the caller converts the rows left, so that their type does not depend on the rows dropped,
    and calls ``check_sum_range``.

    Raises:
        ValueError: if a policy is unknown, or it is ``"error"`` and a row needs it, or a weight
            is null under ``"zero"``, or an integer measure is too large to sum.
    """
    if null_measures not in _NULL_POLICIES:
        raise ValueError(f"null_measures must be one of {_NULL_POLICIES}, got {null_measures!r}")
    if on_invalid not in _INVALID_POLICIES:
        raise ValueError(f"on_invalid must be one of {_INVALID_POLICIES}, got {on_invalid!r}")
    measures = tuple(dict.fromkeys(measures))  # the numerator may also be the denominator
    rules = dict(checks)
    missing = [column(m).is_null() for m in measures]
    failing = [fails.fill_null(False) for fails in rules.values()]
    is_null = pl.any_horizontal(*missing)
    is_invalid = pl.any_horizontal(*failing)
    # No row-index column, so no clash with a measure of that name; arg_true is 0-based.
    flags = {f"null{i}": flag for i, flag in enumerate(missing)}
    flags |= {f"invalid{i}": flag for i, flag in enumerate(failing)}
    schema = data.collect_schema()
    integers = [m for m in measures if weight is None and schema[m].is_integer()]
    stats = (
        data.select(
            pl.len().alias("rows"),
            *[flag.sum().alias(f"{key}.count") for key, flag in flags.items()],
            *[(flag.arg_true().min() + 1).alias(f"{key}.first") for key, flag in flags.items()],
            is_null.sum().alias("null"),
            is_invalid.sum().alias("invalid"),
            (is_null & is_invalid).sum().alias("both"),
            *[column(m).min().alias(f"min{i}") for i, m in enumerate(integers)],
            *[column(m).max().alias(f"max{i}") for i, m in enumerate(integers)],
        )
        .collect()
        .row(0, named=True)
    )

    def found(kind: str, problems: Sequence[str]) -> str:
        return "; ".join(
            f"{problem} in {_rows(stats[f'{kind}{i}.count'])}"
            f" (first at row {stats[f'{kind}{i}.first']})"
            for i, problem in enumerate(problems)
            if stats[f"{kind}{i}.count"]
        )

    nulls = found("null", [f"column {m!r} is null" for m in measures])
    null_weight = weight is not None and bool(stats[f"null{measures.index(weight)}.count"])
    if stats["null"] and null_measures == "error":
        ways = "'drop'" if null_weight else "'drop' or 'zero'"
        raise ValueError(f"{nulls}; set null_measures (CLI: --null-measures) to {ways} to proceed")
    if null_weight and null_measures == "zero":
        raise ValueError(
            f"{nulls}; a null weight cannot be counted as 0, so set null_measures"
            " (CLI: --null-measures) to 'drop' to leave those rows out"
        )
    invalid = found("invalid", list(rules))
    if invalid and on_invalid == "error":
        note = " (a NaN makes the ratio of its cells NaN)" if _NOT_FINITE in invalid else ""
        raise ValueError(
            f"{invalid}; clean the values at the source, or set on_invalid (CLI: --on-invalid)"
            f" to 'drop' to leave those rows out or 'warn' to keep them as they are{note}"
        )

    dropped_null = stats["null"] if null_measures == "drop" else 0
    dropped_invalid = stats["invalid"] if on_invalid == "drop" else 0
    # Invalid rows that are still there once null_measures has dropped its own.
    left = stats["invalid"] - (stats["both"] if dropped_null else 0)
    if stats["null"]:
        logger.warning(
            "null_measures=%r: %d rows have a null measure%s",
            null_measures,
            stats["null"],
            "" if weight is None else " or weight",
        )
    if dropped_invalid:
        logger.warning("on_invalid='drop': %s; leaving out %s", invalid, _rows(dropped_invalid))
        data = data.filter(~is_invalid)  # before "zero" changes the values it looks at
    elif left:
        logger.warning("on_invalid='warn': %s; keeping %s as read", invalid, _rows(left))
    if dropped_null:
        data = data.filter(~is_null)
    elif stats["null"]:
        data = data.with_columns(column(m).fill_null(0) for m in measures)  # "0" in text
    for i, m in enumerate(integers):
        # No sum can pass rows * the largest value, so the data is read again only if that does.
        if stats["rows"] * _magnitude(stats[f"min{i}"], stats[f"max{i}"]) > _INT64_MAX:
            check_sum_range(data, [m])
    return data, Counts(
        rows=stats["rows"],
        invalid=stats["invalid"],
        dropped_null=dropped_null,
        dropped_invalid=dropped_invalid,
        dropped=dropped_null + (left if dropped_invalid else 0),
    )


def _magnitude(low: int | None, high: int | None) -> int:
    """The largest absolute value between ``low`` and ``high``; 0 if there is none (all null)."""
    return 0 if low is None or high is None else max(-low, high)


def check_sum_range(data: pl.LazyFrame, names: Sequence[str]) -> None:
    """Raise if the columns ``names``, summed together, are integers that could pass an Int64.

    Their absolute values over all rows must add up to less than 2**63, which bounds the sum of
    every cell. A sum that a Float64 column takes part in is a Float64 and cannot wrap.

    Raises:
        ValueError: if they do not.
    """
    schema = data.collect_schema()
    if not all(schema[m].is_integer() for m in names):
        return
    ends = data.select(
        *[column(m).min().alias(f"min{i}") for i, m in enumerate(names)],
        *[column(m).max().alias(f"max{i}") for i, m in enumerate(names)],
    )
    row = ends.collect().row(0, named=True)
    fits = all(_magnitude(row[f"min{i}"], row[f"max{i}"]) <= _INT64_MAX for i in range(len(names)))
    if fits:  # each value is an Int64, so their Int128 sum is exact
        totals = [
            column(m).cast(pl.Int128).abs().sum().alias(f"sum{i}") for i, m in enumerate(names)
        ]
        fits = sum(data.select(totals).collect().row(0)) <= _INT64_MAX
    if not fits:
        subject = "column " if len(names) == 1 else "columns "
        verb = "is" if len(names) == 1 else "are"
        raise ValueError(
            f"{subject}{' and '.join(map(repr, names))} {verb} too large to sum exactly: the"
            f" absolute values add up to more than {_INT64_MAX:,} (the Int64 limit); rescale, or"
            " use Float64 (CLI ratio-cube: write a value with a decimal point) to sum"
            " approximately"
        )


def log_row_report(log: logging.Logger, counts: Counts, finest: pl.DataFrame, dims: Cut) -> None:
    """Log at INFO the nulls per dimension in the rows left, then the invalid and dropped rows."""
    for d in dims:
        nulls = finest.filter(column(d).is_null())["rows"].sum()
        log.info("nulls in dimension %r: %s", d, f"{nulls:,}")
    log.info("invalid rows: %s", f"{counts.invalid:,}")
    log.info("dropped by null_measures: %s", f"{counts.dropped_null:,}")
    log.info("dropped by on_invalid: %s", f"{counts.dropped_invalid:,}")
    log.info("dropped rows: %s", f"{counts.dropped:,}")


def _rows(count: int) -> str:
    """``"1 row"`` or ``"N rows"``."""
    return f"{count} row" if count == 1 else f"{count} rows"


def finest_grain(
    data: pl.LazyFrame,
    dims: Cut,
    numerator: str,
    denominator: str,
    bins: Bins | None = None,
    weight: str | None = None,
) -> pl.DataFrame:
    """Aggregate once to every distinct dimension combination: rows, numerator, denominator.

    The policies for nulls and invalid values have been applied to ``data`` already. An integer
    measure becomes Int64, any other Float64. A dimension in ``bins`` becomes an Enum of its
    intervals. With ``weight`` the two sums are of weight times measure, Float64, and the sum of
    the weights is kept as well.

    Raises:
        ValueError: if a dimension to be binned holds anything but numbers.
    """
    schema = data.collect_schema()
    bins = bins or {}
    _check_binnable(data, schema, list(bins))
    named = ((numerator, "numerator"), (denominator, "denominator"))
    if weight is None:
        measures = [
            column(name).cast(pl.Int64 if schema[name].is_integer() else pl.Float64).alias(alias)
            for name, alias in named
        ]
    else:
        factor = column(weight).cast(pl.Float64)
        measures = [(column(name).cast(pl.Float64) * factor).alias(alias) for name, alias in named]
        measures.append(factor.alias(_WEIGHT))
    finest = (
        data.select(
            *[_bin(d, schema[d], bins[d]) if d in bins else _key(d, schema[d]) for d in dims],
            *measures,
        )
        .group_by(_keys(dims))
        .agg(
            pl.len().cast(pl.Int64).alias("rows"),
            *[pl.col(measure.meta.output_name()).sum() for measure in measures],
        )
        .collect()
    )
    # A value that cannot be written as text fails here, not when its block is asked for.
    finest.select(_text(d, finest.schema[d]) for d in dims if finest.schema[d] != pl.String)
    return finest


def _key(name: str, dtype: pl.DataType) -> pl.Expr:
    """The dimension ``name`` as it is grouped and sorted."""
    # A Categorical's physical order depends on what was seen first. A Struct is keyed by its text,
    # because two different ones can have the same text and would look like one cell given twice.
    if dtype == pl.Categorical or dtype.is_nested():
        return column(name).cast(pl.String)
    if dtype.is_float():
        # -0.0 becomes 0.0, or a cell could be written as either; adding 0.0 does not always do it
        value = column(name)
        return pl.when(value == 0).then(0.0).otherwise(value).alias(name)
    return column(name)


def _is_text(dtype: pl.DataType) -> bool:
    return dtype in (pl.String, pl.Categorical, pl.Enum, pl.Null)


def _check_binnable(data: pl.LazyFrame, schema: pl.Schema, names: Sequence[str]) -> None:
    """Raise unless each column in ``names`` is numeric, or text whose every value is a number."""
    for name in names:
        if not (schema[name].is_numeric() or _is_text(schema[name])):
            raise ValueError(f"cannot bin dimension {name!r} of type {schema[name]}")
    texts = [name for name in names if _is_text(schema[name])]
    if not texts:
        return
    wrong = []
    for i, name in enumerate(texts):
        text = column(name).cast(pl.String)
        unreadable = text.is_not_null() & text.cast(pl.Float64, strict=False).is_null()
        wrong.append(text.filter(unreadable).first().alias(str(i)))
    for name, value in zip(texts, data.select(wrong).collect().row(0), strict=True):
        if value is not None:
            raise ValueError(f"cannot bin dimension {name!r}: {value!r} is not a number")


def _bin(name: str, dtype: pl.DataType, edges: Sequence[float]) -> pl.Expr:
    """The interval between ``edges`` of each value of ``name``, as an Enum in interval order."""
    value = column(name)
    number = value
    if _is_text(dtype):
        number = value.cast(pl.String).cast(pl.Float64, strict=False)
    elif dtype in (pl.Float16, pl.Float32):
        # as written: polars would round the edge to the column's type, and 16777217 to 16777216
        number = value.cast(pl.String).cast(pl.Float64)
    ends = [_edge_text(edge) for edge in edges]
    inner = [f"[{low}, {high})" for low, high in pairwise(ends)]
    labels = [f"< {ends[0]}", *inner, f">= {ends[-1]}", "NaN"]
    # how many edges the value has reached is the position of its interval
    index = pl.sum_horizontal((number >= edge).cast(pl.UInt32) for edge in edges)
    if _is_text(dtype) or dtype.is_float():
        index = pl.when(number.is_nan()).then(len(labels) - 1).otherwise(index)
    return (
        pl.when(value.is_not_null())
        .then(index)
        .replace_strict(range(len(labels)), labels, return_dtype=pl.Enum(labels))
        .alias(name)
    )


def _edge_text(edge: float) -> str:
    """An edge as a label shows it: 15.0 is written 15."""
    if isinstance(edge, int):
        return str(int(edge))
    number = float(edge)
    return str(int(number)) if number.is_integer() and abs(number) < 2**53 else repr(number)


def _text(name: str, dtype: pl.DataType) -> pl.Expr:
    """The column ``name`` as the output writes it."""
    if dtype == pl.String:
        return column(name)
    if dtype == pl.Time:  # a cast drops the fraction of a second, so two cells would look alike
        return column(name).dt.to_string("%H:%M:%S%.f")
    return column(name).cast(pl.String)


def order_number_text(data: pl.LazyFrame, names: Sequence[str]) -> pl.LazyFrame:
    """Make each String column in ``names`` that holds only plain numbers sort by number.

    For CSV input, where every column is read as a String. Such a column becomes an Enum of its own
    texts, so no text changes and different texts ("1", "01", "1.0") stay different values; equal
    numbers are ordered by their text. Every value of the column decides. Names that are not String
    columns of ``data`` are left alone.

    The order is by the Float64 nearest the number, then, for long codes that share one, by the
    part before the decimal point as an integer (up to 38 digits).
    """
    schema = data.collect_schema()
    texts = [name for name in dict.fromkeys(names) if schema.get(name) == pl.String]
    if not texts:
        return data
    # numbered, because polars reads a name such as "^a.*$" as a pattern wherever it names a column
    distinct = data.select(
        column(name).drop_nulls().unique().implode().alias(str(i)) for i, name in enumerate(texts)
    ).collect()
    enums = []
    for i, name in enumerate(texts):
        values = distinct.get_column(str(i)).explode(empty_as_null=False)
        if values.is_empty() or not values.str.contains(_PLAIN_NUMBER).all():
            continue
        frame = values.to_frame("text")
        integer = pl.col("text").str.extract(r"^([+-]?[0-9]+)").cast(pl.Int128, strict=False)
        ordered = frame.sort(
            pl.col("text").cast(pl.Float64),
            integer.fill_null(0),  # ".5" has no digit there, as "0.5" has a zero
            "text",
        )["text"]
        enums.append(column(name).cast(pl.Enum(ordered)))
    return data.with_columns(enums)


def _summed_columns(source: pl.DataFrame) -> tuple[str, ...]:
    """The columns of a source that a roll-up adds up."""
    return (*_MEASURES, _WEIGHT) if _WEIGHT in source.columns else _MEASURES


def _roll_up(source: pl.DataFrame, cut: Cut) -> pl.DataFrame:
    """Sum the measures of ``source`` (finest grain or a subset of it) over the cut's cells.

    Also counts the rows of ``source`` in each cell: what a restriction to the cell keeps.
    """
    sums = pl.col(*_summed_columns(source)).sum()
    return source.group_by(_keys(cut)).agg(sums, pl.len().alias(_GROUPS))


def _restrict_to_cells(source: pl.DataFrame, cut: Cut, cells: pl.DataFrame) -> pl.DataFrame:
    """Keep the rows of ``source`` inside the cut's frequent ``cells`` (iceberg pruning).

    A finer cell can reach ``min_rows`` only inside a frequent cell of each of its sub-cuts, so
    everything outside them is dead weight for every cut below this one in the walk.
    """
    # nulls_equal: a missing value is a cell of its own, not an unmatched key
    on = _keys(cut)
    return source.join(cells.select(on), on=on, how="semi", nulls_equal=True)


def _walk_cuts(
    finest: pl.DataFrame, dims: Cut, depth: int, min_rows: int, tally: Tally | None = None
) -> dict[Node, pl.DataFrame]:
    """Format the frequent cells of every cut, keyed by the cut's dimension indices.

    Depth-first walk of the set-enumeration tree: a node's children add one dimension with a
    smaller index than the node's smallest. Its preorder is colexicographic, so every subset of a
    cut is visited before the cut, and a cut is skipped unless all its (k-1)-sub-cuts have a
    frequent cell (row counts only shrink as a cut gets finer). Candidates are only the children
    of frequent cuts, never all C(n, k) combinations.

    A frequent cut with at least one candidate child hands its children a source restricted to
    the columns its subtree can read and, when that pays for the semi-join, to its own frequent
    cells, so roll-ups read less data with depth. At most ``depth`` restricted sources are alive
    at once. With ``min_rows == 1`` every cell is frequent and no rows are dropped.

    ``tally`` counts every roll-up and stops the walk, by raising, when a limit is passed.
    """
    parts: dict[Node, pl.DataFrame] = {}
    tally = tally or Tally()

    def visit(source: pl.DataFrame, parent: Node, extensions: Sequence[int]) -> None:
        for j in extensions:
            node = (j, *parent)
            cut = tuple(dims[i] for i in node)
            cells = _roll_up(source, cut).filter(pl.col("rows") >= min_rows)
            tally.count(len(node), cells.height)
            if cells.is_empty():
                continue
            parts[node] = _format_cells(_order_cells(cells, cut), cut, dims)
            if len(node) == depth:
                continue
            # A child adds i < j. Its sub-cuts other than this node all precede the node in
            # colexicographic order, so they are decided already: keep the children whose every
            # sub-cut is frequent, and skip the others with their whole subtrees.
            children = [
                i
                for i in range(j)
                if all((i, *node[:m], *node[m + 1 :]) in parts for m in range(len(node)))
            ]
            if children:  # no restriction for a cut whose children are all ruled out
                # Every cut below this one adds only dims of candidate children (its sub-cut
                # "this cut + that dim" must be frequent), so the other columns are dropped.
                kept = (*(dims[i] for i in children), *cut, *_summed_columns(source))
                child_source = source.select(_keys(kept))
                # A semi-join costs about one roll-up of the source and saves each child's roll-up
                # the rows it drops: make it only when that adds up to at least its cost.
                dropped = source.height - cells[_GROUPS].sum()
                if dropped * len(children) >= source.height:
                    child_source = _restrict_to_cells(child_source, cut, cells)
                visit(child_source, node, children)

    visit(finest, (), range(len(dims)))
    return parts


def _order_cells(cells: pl.DataFrame, cut: Cut) -> pl.DataFrame:
    """Sort a cut's cells by their values ascending, nulls last."""
    return cells.sort(_keys(cut), nulls_last=True)


def _format_cells(cells: pl.DataFrame, cut: Cut, dims: Cut) -> pl.DataFrame:
    """Shape one cut's cells into the output schema."""
    schema = cells.schema  # built anew at each access
    return cells.select(
        pl.lit(len(cut), dtype=pl.Int64).alias("cut_size"),
        pl.lit(CUT_SEPARATOR.join(cut)).alias("cut"),
        *[
            _text(d, schema[d]) if d in cut else pl.lit(None, dtype=pl.String).alias(d)
            for d in dims
        ],
        pl.col("rows"),
        *([pl.col(_WEIGHT).alias("weight_sum")] if _WEIGHT in schema else []),
        pl.col("numerator"),
        pl.col("denominator"),
        pl.when(pl.col("denominator") != 0)
        .then(pl.col("numerator") / pl.col("denominator"))
        .otherwise(None)
        .alias("ratio"),
    )


def _empty_cube(
    dims: Cut,
    numerator: pl.DataType | type[pl.DataType],
    denominator: pl.DataType | type[pl.DataType],
    weighted: bool = False,
) -> pl.DataFrame:
    """An empty frame with the output schema."""
    return pl.DataFrame(
        schema={
            "cut_size": pl.Int64,
            "cut": pl.String,
            **dict.fromkeys(dims, pl.String),
            "rows": pl.Int64,
            **({"weight_sum": pl.Float64} if weighted else {}),
            "numerator": numerator,
            "denominator": denominator,
            "ratio": pl.Float64,
        }
    )
