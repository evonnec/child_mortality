"""Command line interface: ``child-mortality cd-ceb`` and ``child-mortality ratio-cube``.

The public contract is the command line. Names outside ``child_mortality.__all__`` are internal
and can change in any release; ``main`` is listed here because the console script calls it.
"""

import argparse
import contextlib
import errno
import io
import itertools
import logging
import os
import secrets
import shutil
import sys
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import NoReturn, get_args

lazy import polars as pl
lazy from polars.io.plugins import register_io_source

from child_mortality import __version__
from child_mortality.cube import (
    NullMeasures,
    OnInvalid,
    check_bins,
    check_limits,
    column,
    iter_ratio_cube,
    or_empty,
    order_number_text,
)
from child_mortality.survey import (
    DIMENSIONS,
    NA_VALUES,
    check_number,
    iter_cd_ceb_cube,
    not_a_number,
    read_strings,
)

__all__ = ["main"]

PROG = "child-mortality"
EXIT_OK = 0
EXIT_ERROR = 2
EXIT_PIPE = 1  # stdout was closed by the reader (``| head``); nothing to report
_WRITERS = (".csv", ".parquet")
# The library has no limits by default; the command line does, against an accidental wide request.
MAX_CUTS = 100_000
MAX_CELLS = 10_000_000
# Cuts can be a few rows each; they are gathered to at least this many rows before each write.
_WRITE_ROWS = 4096


class _Parser(argparse.ArgumentParser):
    """Argument parser whose errors are one line, ``child-mortality: error: ...``."""

    def error(self, message: str) -> NoReturn:
        raise SystemExit(_fail(message))


def _fail(message: str) -> int:
    """Print a one-line error (the first line of ``message``) and return the error exit code."""
    lines = message.strip().splitlines()
    print(f"{PROG}: error: {lines[0] if lines else 'unknown error'}", file=sys.stderr)
    return EXIT_ERROR


def _build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog=PROG, description="Ratio metrics for every dimensional cut of a table.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    cd_ceb = commands.add_parser(
        "cd-ceb", help="children died / children ever born from a women and a household file"
    )
    cd_ceb.add_argument("--women", required=True, type=Path, help="women's CSV")
    cd_ceb.add_argument("--households", required=True, type=Path, help="household CSV")
    cd_ceb.add_argument(
        "-d",
        "--dimension",
        action="append",
        dest="dimensions",
        metavar="DIM",
        help="dimension column; repeatable (default: the nine survey dimensions)",
    )
    cd_ceb.add_argument(
        "--require-match",
        action="store_true",
        help="fail if a woman's household is not in the household file (default: warn)",
    )
    cd_ceb.add_argument(
        "--weighted",
        action="store_true",
        help="weight each woman by her sample weight (rows and --min-rows stay unweighted)",
    )
    _add_cube_options(cd_ceb)

    generic = commands.add_parser("ratio-cube", help="sum(numerator) / sum(denominator) of a CSV")
    generic.add_argument("input", type=Path, help="input CSV")
    generic.add_argument(
        "-d",
        "--dimension",
        action="append",
        dest="dimensions",
        metavar="DIM",
        required=True,
        help="dimension column; repeatable",
    )
    generic.add_argument("--numerator", required=True, help="numerator column")
    generic.add_argument("--denominator", required=True, help="denominator column")
    generic.add_argument(
        "--weight",
        metavar="COLUMN",
        help="row weight column: sum(w*num) / sum(w*den) (rows and --min-rows stay unweighted)",
    )
    _add_cube_options(generic)
    return parser


def _add_cube_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--max-dims",
        type=int,
        help="largest cut size, over all listed dimensions (default: all of them)",
    )
    parser.add_argument(
        "--min-rows", type=int, default=1, help="drop cells with fewer rows (default: %(default)s)"
    )
    parser.add_argument(
        "--bin",
        action="append",
        dest="bins",
        type=_bin_spec,
        metavar="NAME=EDGE,...",
        help="replace a dimension's numbers with the intervals between ascending edges; "
        "repeatable (the last '=' ends NAME)",
    )
    parser.add_argument(
        "--max-cuts",
        type=int,
        default=MAX_CUTS,
        help="fail if the cube has more cuts than this (default: %(default)s)",
    )
    parser.add_argument(
        "--max-cells",
        type=int,
        default=MAX_CELLS,
        help="fail if the cube has more cells than this (default: %(default)s)",
    )
    parser.add_argument(
        "--null-value",
        action="append",
        dest="null_values",
        metavar="TOKEN",
        help="text the CSV writes for a missing value; repeatable, and replaces the default "
        '(NA and the empty field); "" stands for the empty field',
    )
    parser.add_argument(
        "--null-measures",
        choices=get_args(NullMeasures.__value__),
        default="error",
        help="null numerator or denominator: fail, drop the row (complete-case) or count it as 0; "
        "a null weight cannot be counted as 0 (default: %(default)s)",
    )
    parser.add_argument(
        "--on-invalid",
        choices=get_args(OnInvalid.__value__),
        default="error",
        help="NaN or infinite measure or weight, or a negative weight (cd-ceb: also a negative "
        "count, or more died than born): fail, drop the row or keep it and warn "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--report", action="store_true", help="print a data-quality summary to stderr"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="print the progress of the cube to stderr"
    )
    parser.add_argument(
        "-o", "--output", type=Path, help="write .csv or .parquet (default: CSV on stdout)"
    )


def _bin_spec(text: str) -> tuple[str, list[float]]:
    """``NAME=EDGE,EDGE,...`` of ``--bin``; the library checks the edges themselves."""
    name, separator, listed = text.rpartition("=")  # a name may hold "=" or ","
    if not separator:
        raise argparse.ArgumentTypeError(f"expected NAME=EDGE,EDGE,..., got {text!r}")
    edges: list[float] = []
    for edge in listed.split(",") if listed else []:
        try:
            edges.append(int(edge))
        except ValueError:
            try:
                edges.append(float(edge))
            except ValueError:
                message = f"bin edge {edge!r} for {name!r} is not a number"
                raise argparse.ArgumentTypeError(message) from None
    return name, edges


def _bins(specs: Sequence[tuple[str, list[float]]] | None) -> dict[str, list[float]]:
    bins: dict[str, list[float]] = {}
    for name, edges in specs or []:
        if name in bins:
            raise ValueError(f"--bin is given twice for {name!r}")
        bins[name] = edges
    return bins


def _read_generic(
    path: Path,
    numerator: str,
    denominator: str,
    *,
    null_values: Sequence[str] = NA_VALUES,
    weight: str | None = None,
) -> pl.LazyFrame:
    """Read a CSV as String columns, except the measures and weight; ``null_values`` are null.

    Without a weight, a measure is Int64 if every value in the column is written as a whole number
    (digits, with an optional sign), otherwise Float64. With one, all three are Float64, the type
    of the weighted sums.

    Raises:
        ValueError: as ``read_strings``, or if a measure or the weight is text that is no number,
            or without a weight, such a whole number does not fit in an Int64.
    """
    frame = read_strings(path, null_values)
    names = frame.collect_schema().names()
    weights = () if weight is None else (weight,)
    # the same column may be named twice
    measures = dict.fromkeys((numerator, denominator, *weights))
    return frame.with_columns(
        column(m).cast(
            _measure_type(frame, m, weighted=weight is not None) if m in names else pl.Float64
        )
        for m in measures
    )


def _measure_type(frame: pl.LazyFrame, name: str, *, weighted: bool) -> type[pl.DataType]:
    """Int64 or Float64, decided from every value of the String column ``name``.

    Always Float64 if ``weighted``: the sums are floats then, so no whole number is too large.
    """
    text = column(name)
    whole = text.str.contains(r"^[+-]?[0-9]+$")
    checks = frame.select(
        # a column with no value at all has nothing to say it holds integers
        (whole.all() & text.is_not_null().any()).alias("integers"),
        *not_a_number(name),
    )
    integers, value, row = checks.collect().row(0)
    check_number(name, value, row)
    if weighted or not integers:
        return pl.Float64
    # Float64 would round such a number without a word
    too_large = text.is_not_null() & text.cast(pl.Int64, strict=False).is_null()
    first = frame.select(too_large.arg_true().min() + 1).collect().item()
    if first is not None:
        raise ValueError(
            f"column {name!r} has a whole number outside the Int64 range (first at row {first});"
            " rescale, or write the values with a decimal point to sum approximately"
        )
    return pl.Int64


def _write_cube(cube: pl.DataFrame | Iterable[pl.DataFrame], output: Path | None) -> None:
    """Write the cube to ``output`` (by suffix), or as CSV to stdout.

    ``cube`` is a frame, or its blocks in order (at least one, for the header). Blocks are written
    as they come, so the whole cube is never held, and what is on stdout when a later block fails
    stays there.

    A file is written under a temporary name in the same directory and then moved into place, so
    a failed write never leaves a truncated ``output`` and never damages an existing one. An
    existing ``output`` is replaced.
    """
    blocks = _gather([cube] if isinstance(cube, pl.DataFrame) else cube)
    if output is None:
        _write_stdout(blocks)
        return
    target = output.resolve()  # replace the file a symlink points at, not the link
    # Fail the way a plain open() would, naming the user's path rather than the temporary file.
    if target.is_dir():
        raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), str(output))
    if not target.parent.is_dir():
        raise FileNotFoundError(errno.ENOENT, "no such directory", str(target.parent))
    if target.exists() and not os.access(target, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(output))
    temporary = target.with_name(f".{target.name}.{secrets.token_hex(4)}.tmp")
    try:
        if output.suffix.lower() == ".parquet":
            # Created here first: Python's error carries the path, polars' has it only in its text.
            temporary.open("wb").close()
            _write_parquet(blocks, temporary)
        else:
            with temporary.open("wb") as file:
                for i, block in enumerate(blocks):
                    file.write(_csv_bytes(block, header=i == 0))
        with contextlib.suppress(FileNotFoundError):
            shutil.copymode(target, temporary)  # an existing file keeps its permissions
        temporary.replace(target)
    except BaseException as exc:
        try:
            _discard(temporary)
        except KeyboardInterrupt:
            # One Ctrl-C raises this twice: from the polars call it stops, and then from Python's
            # own signal handler, which runs as soon as the first is being handled.
            _discard(temporary)
            raise
        # The user knows the output, not the temporary file. polars' PermissionError has no
        # filename or errno: the path is only in its text.
        if isinstance(exc, PermissionError) or (
            isinstance(exc, OSError) and exc.filename == str(temporary)
        ):
            code = exc.errno or errno.EACCES
            raise OSError(code, os.strerror(code), str(output)) from exc
        raise


def _discard(path: Path) -> None:
    """Delete ``path`` if possible: failing to (a read-only file system) must not hide the error."""
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)


def _gather(blocks: Iterable[pl.DataFrame]) -> Iterator[pl.DataFrame]:
    """Join neighbouring blocks until each has ``_WRITE_ROWS`` rows: tiny writes are slow."""
    pending: list[pl.DataFrame] = []
    rows = 0
    for block in blocks:
        pending.append(block)
        rows += block.height
        if rows >= _WRITE_ROWS:
            yield pl.concat(pending)
            pending, rows = [], 0
    if pending:
        yield pl.concat(pending)


def _csv_bytes(block: pl.DataFrame, *, header: bool) -> bytes:
    """``block`` as UTF-8 CSV with LF line endings, on every platform."""
    buffer = io.BytesIO()
    block.write_csv(buffer, include_header=header)
    return buffer.getvalue()  # shares the buffer's memory, so no second copy


def _write_stdout(blocks: Iterator[pl.DataFrame]) -> None:
    """Write the blocks to stdout as CSV, as bytes where stdout takes them.

    Text mode would end lines with CRLF on Windows and fail on a character the console's
    encoding lacks.
    """
    if sys.stdout is None:  # started with stdout closed (`>&-`)
        raise OSError(errno.EBADF, "stdout is closed")
    stream = getattr(sys.stdout, "buffer", None)  # a replaced stdout may be text only
    if stream is not None:
        with _closed_pipe():
            sys.stdout.flush()  # text already written goes first
    # The blocks are computed outside _closed_pipe: only a failed write means a closed pipe.
    for i, block in enumerate(blocks):
        if stream is None:
            text = block.write_csv(include_header=i == 0)
            with _closed_pipe():
                sys.stdout.write(text)
        else:
            data = memoryview(_csv_bytes(block, header=i == 0))
            with _closed_pipe():
                while data:  # an unbuffered stdout (python -u) may take only part
                    data = data[stream.write(data) :]
    with _closed_pipe():
        sys.stdout.flush()  # surface a closed pipe here, inside main's handler


@contextlib.contextmanager
def _closed_pipe() -> Iterator[None]:
    """Report a reader of stdout that went away as ``BrokenPipeError``."""
    try:
        yield
    except OSError as exc:
        # Windows reports a reader that went away as EINVAL rather than EPIPE.
        windows_closed = sys.platform == "win32" and exc.errno == errno.EINVAL
        if isinstance(exc, BrokenPipeError) or windows_closed:
            raise BrokenPipeError(errno.EPIPE, "stdout was closed") from exc
        raise


def _write_parquet(blocks: Iterator[pl.DataFrame], path: Path) -> None:
    """Write the blocks to one Parquet file without holding them all.

    ``sink_parquet`` pulls them from an IO source as it writes. polars marks
    ``register_io_source`` unstable; the tests run it on the oldest and the locked version.
    """
    first = next(blocks)
    rest = itertools.chain([first], blocks)

    failed: list[BaseException] = []

    # The whole frame is sunk, so polars asks for no projection, filter or row limit.
    def source(*_pushdown: object) -> Iterator[pl.DataFrame]:
        # An error that leaves here fails the sink while it may still be creating the file, which
        # would then appear after the clean-up. So end the blocks and raise when the sink is done.
        try:
            yield from rest
        except (Exception, KeyboardInterrupt) as exc:
            failed.append(exc)

    register_io_source(source, schema=first.schema).sink_parquet(path)
    if failed:
        raise failed[0]


def _detach_stdout() -> None:
    """Point stdout at the null device, so the interpreter's exit flush cannot fail again.

    This is the recipe from the Python documentation for ``BrokenPipeError``.
    """
    with contextlib.suppress(OSError, ValueError):
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())


class _StderrHandler(logging.Handler):
    """Print library records as ``child-mortality: warning: ...``.

    INFO records are printed only when asked for: the progress of the walk (``progress: ...``)
    with ``verbose``, the rest (``report: ...``) with ``report``.
    """

    def __init__(self, report: bool, verbose: bool) -> None:
        super().__init__()
        self.report, self.verbose = report, verbose

    def emit(self, record: logging.LogRecord) -> None:
        if record.levelno >= logging.WARNING:
            label = "warning"
        elif getattr(record, "progress", False):
            if not self.verbose:
                return
            label = "progress"
        elif self.report:
            label = "report"
        else:
            return
        print(f"{PROG}: {label}: {record.getMessage()}", file=sys.stderr)


@contextlib.contextmanager
def _library_log(report: bool, verbose: bool) -> Iterator[None]:
    """Route the library's warnings, and the INFO records asked for, to stderr."""
    logger = logging.getLogger("child_mortality")
    handler = _StderrHandler(report, verbose)
    level = logger.level
    logger.addHandler(handler)
    if report or verbose:
        logger.setLevel(logging.INFO)
    try:
        yield
    finally:
        logger.setLevel(level)
        logger.removeHandler(handler)


def _run(args: argparse.Namespace) -> Iterator[pl.DataFrame]:
    """The blocks of the cube asked for, or one empty block if it has none."""
    bins = _bins(args.bins)
    null_values = args.null_values or NA_VALUES
    if args.command == "cd-ceb":
        blocks = iter_cd_ceb_cube(
            args.women,
            args.households,
            dimensions=args.dimensions or DIMENSIONS,
            max_dims=args.max_dims,
            min_rows=args.min_rows,
            null_measures=args.null_measures,
            on_invalid=args.on_invalid,
            require_match=args.require_match,
            max_cuts=args.max_cuts,
            max_cells=args.max_cells,
            bins=bins,
            null_values=null_values,
            weighted=args.weighted,
        )
    else:
        # Too many cuts and bad bins can be told from the arguments, so say so before reading the
        # file.
        check_limits(args.dimensions, args.max_dims, args.min_rows, args.max_cuts, args.max_cells)
        check_bins(args.dimensions, bins)
        frame = _read_generic(
            args.input,
            args.numerator,
            args.denominator,
            null_values=null_values,
            weight=args.weight,
        )
        blocks = iter_ratio_cube(
            order_number_text(frame, args.dimensions),
            args.dimensions,
            args.numerator,
            args.denominator,
            max_dims=args.max_dims,
            min_rows=args.min_rows,
            null_measures=args.null_measures,
            on_invalid=args.on_invalid,
            max_cuts=args.max_cuts,
            max_cells=args.max_cells,
            bins=bins,
            weight=args.weight,
        )
    return or_empty(blocks)  # with no cell, a header is still written


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return the exit code.

    0 ok, 2 bad arguments, files or data, 1 stdout closed early by the reader.
    """
    args = _build_parser().parse_args(argv)
    output: Path | None = args.output
    if output is not None and output.suffix.lower() not in _WRITERS:
        return _fail(f"output must end in .csv or .parquet, got {output.name!r}")
    try:
        with _library_log(args.report, args.verbose):
            _write_cube(_run(args), output)  # the cube is computed as it is written
    except BrokenPipeError:
        _detach_stdout()
        return EXIT_PIPE
    except ValueError, OSError, pl.exceptions.PolarsError:
        exc = sys.exception()
        assert exc is not None
        return _fail(str(exc).strip() or type(exc).__name__)
    return EXIT_OK
