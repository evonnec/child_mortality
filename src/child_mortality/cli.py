"""Command line interface: ``child-mortality cd-ceb`` and ``child-mortality ratio-cube``."""

import argparse
import contextlib
import errno
import logging
import os
import secrets
import shutil
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import NoReturn, get_args

lazy import polars as pl

from child_mortality import __version__
from child_mortality.cube import NullMeasures, OnInvalid, check_limits, column, ratio_cube
from child_mortality.survey import (
    DIMENSIONS,
    cd_ceb_cube,
    read_strings,
)

PROG = "child-mortality"
EXIT_OK = 0
EXIT_ERROR = 2
EXIT_PIPE = 1  # stdout was closed by the reader (``| head``); nothing to report
_WRITERS = (".csv", ".parquet")
# The library has no limits by default; the command line does, against an accidental wide request.
MAX_CUTS = 100_000
MAX_CELLS = 10_000_000


class _Parser(argparse.ArgumentParser):
    """Argument parser whose errors are one line, ``child-mortality: error: ...``."""

    def error(self, message: str) -> NoReturn:
        raise SystemExit(fail(message))


def fail(message: str) -> int:
    """Print a one-line error (the first line of ``message``) and return the error exit code."""
    lines = message.strip().splitlines()
    print(f"{PROG}: error: {lines[0] if lines else 'unknown error'}", file=sys.stderr)
    return EXIT_ERROR


def build_parser() -> argparse.ArgumentParser:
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
        "--null-measures",
        choices=get_args(NullMeasures.__value__),
        default="error",
        help="null numerator or denominator: fail, drop the row (complete-case) or count it as 0 "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--on-invalid",
        choices=get_args(OnInvalid.__value__),
        default="error",
        help="NaN or infinite measure (cd-ceb: also a negative count, or more died than born): "
        "fail, drop the row or keep it and warn (default: %(default)s)",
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


def read_generic(path: Path, numerator: str, denominator: str) -> pl.LazyFrame:
    """Read a CSV as String columns, except the two measures (Float64); NA and empty are null."""
    frame = read_strings(path)
    measures = dict.fromkeys((numerator, denominator))  # the same column may be named twice
    return frame.with_columns(column(m).cast(pl.Float64) for m in measures)


def write_cube(cube: pl.DataFrame, output: Path | None) -> None:
    """Write the cube to ``output`` (by suffix), or as CSV to stdout.

    A file is written under a temporary name in the same directory and then moved into place, so
    a failed write never leaves a truncated ``output`` and never damages an existing one. An
    existing ``output`` is replaced.
    """
    if output is None:
        try:
            sys.stdout.write(cube.write_csv())
            sys.stdout.flush()  # surface a closed pipe here, inside main's handler
        except OSError as exc:
            # Windows reports a reader that went away as EINVAL rather than EPIPE.
            windows_closed = sys.platform == "win32" and exc.errno == errno.EINVAL
            if isinstance(exc, BrokenPipeError) or windows_closed:
                raise BrokenPipeError(errno.EPIPE, "stdout was closed") from exc
            raise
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
            cube.write_parquet(temporary)
        else:
            cube.write_csv(temporary)
        with contextlib.suppress(FileNotFoundError):
            shutil.copymode(target, temporary)  # an existing file keeps its permissions
        temporary.replace(target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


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


def run(args: argparse.Namespace) -> pl.DataFrame:
    if args.command == "cd-ceb":
        return cd_ceb_cube(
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
        )
    # Too many cuts can be told from the arguments, so say so before reading the file.
    check_limits(args.dimensions, args.max_dims, args.min_rows, args.max_cuts, args.max_cells)
    data = read_generic(args.input, args.numerator, args.denominator)
    return ratio_cube(
        data,
        args.dimensions,
        args.numerator,
        args.denominator,
        max_dims=args.max_dims,
        min_rows=args.min_rows,
        null_measures=args.null_measures,
        on_invalid=args.on_invalid,
        max_cuts=args.max_cuts,
        max_cells=args.max_cells,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return the exit code.

    0 ok, 2 bad arguments, files or data, 1 stdout closed early by the reader.
    """
    args = build_parser().parse_args(argv)
    output: Path | None = args.output
    if output is not None and output.suffix.lower() not in _WRITERS:
        return fail(f"output must end in .csv or .parquet, got {output.name!r}")
    try:
        with _library_log(args.report, args.verbose):
            cube = run(args)
        write_cube(cube, output)
    except BrokenPipeError:
        _detach_stdout()
        return EXIT_PIPE
    except ValueError, OSError, pl.exceptions.PolarsError:
        exc = sys.exception()
        assert exc is not None
        return fail(str(exc).strip() or type(exc).__name__)
    return EXIT_OK
