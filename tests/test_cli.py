"""Tests for ``child_mortality.cli`` and the package entry points."""

import errno
import importlib
import importlib.metadata
import os
import runpy
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

import polars as pl
import pytest

import child_mortality
from child_mortality import __version__, cd_ceb_cube, ratio_cube
from child_mortality.cli import (
    _build_parser,
    _detach_stdout,
    _fail,
    _read_generic,
    _write_cube,
    main,
)
from conftest import write_csv

DIM = "Type of place of residence"


@pytest.fixture
def generic_csv(tmp_path: Path) -> Path:
    rows = [
        ("x", "p", "1", "2"),
        ("x", "q", "2", "0"),
        ("y", "p", "3", "6"),
        ("NA", "p", "4", "8"),
        ("y", "q", "5", "1"),
    ]
    return write_csv(tmp_path / "in.csv", ("a", "b", "num", "den"), rows)


# The women_csv fixture has two women with an unknown count and one with no household.
ZERO_WARNING = (
    "child-mortality: warning: null_measures='zero': 2 rows have a null measure\n"
    "child-mortality: warning: 1 woman has no matching household (first at row 4);"
    " their household values are missing\n"
)


def run_ok(capsys: pytest.CaptureFixture[str], *argv: str, err: str = "") -> str:
    assert main(argv) == 0
    captured = capsys.readouterr()
    assert captured.err == err
    return captured.out


def assert_one_line_error(capsys: pytest.CaptureFixture[str]) -> str:
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("child-mortality: error: ")
    assert captured.err.count("\n") == 1
    assert "Traceback" not in captured.err
    return captured.err


def expected_generic(generic_csv: Path) -> pl.DataFrame:
    frame = pl.read_csv(generic_csv, infer_schema=False, null_values=["NA", ""])
    frame = frame.with_columns(pl.col("num", "den").cast(pl.Int64))
    return ratio_cube(frame, ["a", "b"], "num", "den")


# --- success paths -------------------------------------------------------------------------


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out == f"child-mortality {__version__}\n"


def test_ratio_cube_to_stdout(capsys: pytest.CaptureFixture[str], generic_csv: Path) -> None:
    out = run_ok(
        capsys, "ratio-cube", str(generic_csv), "-d", "a", "-d", "b", "--numerator", "num",
        "--denominator", "den",
    )  # fmt: skip
    expected = expected_generic(generic_csv)
    assert out == expected.write_csv()
    assert out.splitlines()[0] == "cut_size,cut,a,b,rows,numerator,denominator,ratio"
    # the NA dimension value became a null cell
    assert pl.read_csv(out.encode(), schema=expected.schema).equals(expected)


def test_cd_ceb_to_stdout(
    capsys: pytest.CaptureFixture[str], women_csv: Path, households_csv: Path
) -> None:
    out = run_ok(
        capsys, "cd-ceb", "--women", str(women_csv), "--households", str(households_csv),
        "-d", DIM, "--null-measures", "zero", err=ZERO_WARNING,
    )  # fmt: skip
    expected = cd_ceb_cube(women_csv, households_csv, dimensions=[DIM], null_measures="zero")
    assert out == expected.write_csv()


def test_repeatable_dimension_flag_keeps_order(
    capsys: pytest.CaptureFixture[str], women_csv: Path, households_csv: Path
) -> None:
    out = run_ok(
        capsys, "cd-ceb", "--women", str(women_csv), "--households", str(households_csv),
        "-d", DIM, "--dimension", "Age in 5-year groups", "--max-dims", "2", "--min-rows", "1",
        "--null-measures", "zero", err=ZERO_WARNING,
    )  # fmt: skip
    expected = cd_ceb_cube(
        women_csv,
        households_csv,
        dimensions=[DIM, "Age in 5-year groups"],
        max_dims=2,
        null_measures="zero",
    )
    assert out == expected.write_csv()
    assert out.splitlines()[0].startswith(f"cut_size,cut,{DIM},Age in 5-year groups,rows")


def test_dimension_names_may_contain_commas(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    path = write_csv(tmp_path / "c.csv", ("a, b", "n", "d"), [("x", "1", "2"), ("y", "3", "4")])
    out = run_ok(
        capsys, "ratio-cube", str(path), "-d", "a, b", "--numerator", "n", "--denominator", "d"
    )
    assert out.splitlines()[1] == '1,"a, b",x,1,1,2,0.5'


def test_cd_ceb_defaults_to_survey_dimensions(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def fake(*args: object, **kwargs: object) -> Iterator[pl.DataFrame]:
        seen.update(kwargs)
        return iter([pl.DataFrame({"x": [1]})])

    monkeypatch.setattr("child_mortality.cli.iter_cd_ceb_cube", fake)
    assert main(["cd-ceb", "--women", "w.csv", "--households", "h.csv"]) == 0
    from child_mortality.survey import DIMENSIONS

    assert seen == {
        "dimensions": DIMENSIONS,
        "max_dims": None,
        "min_rows": 1,
        "null_measures": "error",
        "on_invalid": "error",
        "require_match": False,
        "max_cuts": 100_000,
        "max_cells": 10_000_000,
        "bins": {},
        "null_values": ("NA", ""),
        "weighted": False,
    }


def test_min_rows_and_max_dims_options(
    capsys: pytest.CaptureFixture[str], generic_csv: Path
) -> None:
    out = run_ok(
        capsys, "ratio-cube", str(generic_csv), "-d", "a", "-d", "b", "--numerator", "num",
        "--denominator", "den", "--max-dims", "1", "--min-rows", "2",
    )  # fmt: skip
    expected = ratio_cube(
        pl.read_csv(generic_csv, infer_schema=False, null_values=["NA", ""]).with_columns(
            pl.col("num", "den").cast(pl.Int64)
        ),
        ["a", "b"],
        "num",
        "den",
        max_dims=1,
        min_rows=2,
    )
    assert out == expected.write_csv()
    assert set(expected["cut_size"]) == {1}


@pytest.mark.parametrize("suffix", [".csv", ".CSV"])
def test_csv_output_file(
    capsys: pytest.CaptureFixture[str], generic_csv: Path, tmp_path: Path, suffix: str
) -> None:
    out_path = tmp_path / f"out{suffix}"
    out = run_ok(
        capsys, "ratio-cube", str(generic_csv), "-d", "a", "-d", "b", "--numerator", "num",
        "--denominator", "den", "-o", str(out_path),
    )  # fmt: skip
    assert out == ""
    expected = expected_generic(generic_csv)
    assert pl.read_csv(out_path, schema=expected.schema).equals(expected)


@pytest.mark.parametrize("suffix", [".parquet", ".PARQUET"])
def test_parquet_output_file(
    capsys: pytest.CaptureFixture[str],
    women_csv: Path,
    households_csv: Path,
    tmp_path: Path,
    suffix: str,
) -> None:
    out_path = tmp_path / f"out{suffix}"
    out = run_ok(
        capsys, "cd-ceb", "--women", str(women_csv), "--households", str(households_csv),
        "-d", DIM, "-d", "Age in 5-year groups", "--output", str(out_path),
        "--null-measures", "zero", err=ZERO_WARNING,
    )  # fmt: skip
    assert out == ""
    expected = cd_ceb_cube(
        women_csv, households_csv, dimensions=[DIM, "Age in 5-year groups"], null_measures="zero"
    )
    assert pl.read_parquet(out_path).equals(expected)


def test_empty_result_is_still_written(
    capsys: pytest.CaptureFixture[str], generic_csv: Path
) -> None:
    out = run_ok(
        capsys, "ratio-cube", str(generic_csv), "-d", "a", "--numerator", "num",
        "--denominator", "den", "--min-rows", "99",
    )  # fmt: skip
    assert out == "cut_size,cut,a,rows,numerator,denominator,ratio\n"


def test_null_measures_count_is_reported_on_stderr(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rows = [("x", "1", "2"), ("x", "", "4"), ("y", "3", "NA")]
    path = write_csv(tmp_path / "in.csv", ("a", "num", "den"), rows)
    argv = ["ratio-cube", str(path), "-d", "a", "--numerator", "num", "--denominator", "den"]
    assert main([*argv, "--null-measures", "drop"]) == 0
    captured = capsys.readouterr()
    assert (
        captured.err
        == "child-mortality: warning: null_measures='drop': 2 rows have a null measure\n"
    )
    assert captured.out.splitlines()[1:] == ["1,a,x,1,1,2,0.5"]
    assert main(argv) == 2
    assert capsys.readouterr().err.count("\n") == 1


def test_read_generic_types(tmp_path: Path) -> None:
    rows = [("x", "p", "1", "2"), ("NA", "p", "4", "8"), ("y", "q", "", "NA")]
    path = write_csv(tmp_path / "in.csv", ("a", "b", "num", "den"), rows)
    frame = _read_generic(path, "num", "den").collect()
    assert frame.schema == pl.Schema(
        {"a": pl.String, "b": pl.String, "num": pl.Int64, "den": pl.Int64}
    )
    assert frame["a"].null_count() == 1
    assert frame["num"].to_list() == [1, 4, None]
    assert frame["den"].to_list() == [2, 8, None]


def test_write_cube_stdout_and_files(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    cube = pl.DataFrame({"x": [1]})
    _write_cube(cube, None)
    assert capsys.readouterr().out == "x\n1\n"
    _write_cube(cube, tmp_path / "o.csv")
    assert (tmp_path / "o.csv").read_text() == "x\n1\n"
    _write_cube(cube, tmp_path / "o.parquet")
    assert pl.read_parquet(tmp_path / "o.parquet").equals(cube)


def test_build_parser_prog() -> None:
    assert _build_parser().prog == "child-mortality"


# --- error paths ---------------------------------------------------------------------------


def test_bad_output_suffix(
    capsys: pytest.CaptureFixture[str], generic_csv: Path, tmp_path: Path
) -> None:
    code = main(
        ["ratio-cube", str(generic_csv), "-d", "a", "--numerator", "num", "--denominator", "den",
         "-o", str(tmp_path / "out.txt")]
    )  # fmt: skip
    assert code == 2
    err = assert_one_line_error(capsys)
    assert "output must end in .csv or .parquet" in err
    assert "out.txt" in err
    assert not (tmp_path / "out.txt").exists()


def test_missing_input_file(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code = main(
        [
            "ratio-cube",
            str(tmp_path / "nope.csv"),
            "-d",
            "a",
            "--numerator",
            "n",
            "--denominator",
            "d",
        ]
    )
    assert code == 2
    assert_one_line_error(capsys)


def test_missing_survey_file(
    capsys: pytest.CaptureFixture[str], households_csv: Path, tmp_path: Path
) -> None:
    code = main(
        ["cd-ceb", "--women", str(tmp_path / "nope.csv"), "--households", str(households_csv)]
    )
    assert code == 2
    assert_one_line_error(capsys)


def test_unwritable_output_location(
    capsys: pytest.CaptureFixture[str], generic_csv: Path, tmp_path: Path
) -> None:
    code = main(
        ["ratio-cube", str(generic_csv), "-d", "a", "--numerator", "num", "--denominator", "den",
         "-o", str(tmp_path / "missing_dir" / "out.csv")]
    )  # fmt: skip
    assert code == 2
    assert_one_line_error(capsys)


def assert_names_only_the_output(capsys: pytest.CaptureFixture[str], name: str, code: int) -> None:
    message = assert_one_line_error(capsys)
    # the whole message, so neither the temporary file nor the directory it was in can slip in
    assert message == f"child-mortality: error: {OSError(code, os.strerror(code), name)}\n"


@pytest.mark.parametrize("name", ["out.csv", "out.parquet"])
def test_an_unwritable_directory_is_reported_with_the_output_path(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    generic_csv: Path,
    tmp_path: Path,
    name: str,
) -> None:
    target = tmp_path / name
    open_path = Path.open

    def deny_csv(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.suffixes[-3::2] == [".csv", ".tmp"]:  # the Parquet file is denied by polars below
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(self))
        return open_path(self, *args, **kwargs)

    def deny_parquet(self: pl.LazyFrame, path: Path) -> None:
        raise PermissionError(f"Permission denied (os error 13): {path}")  # as polars words it

    monkeypatch.setattr(Path, "open", deny_csv)
    monkeypatch.setattr(pl.LazyFrame, "sink_parquet", deny_parquet)
    code = main(
        ["ratio-cube", str(generic_csv), "-d", "a", "--numerator", "num", "--denominator", "den",
         "-o", str(target)]
    )  # fmt: skip
    assert code == 2
    assert_names_only_the_output(capsys, str(target), errno.EACCES)
    assert list(tmp_path.iterdir()) == [generic_csv]


@pytest.mark.parametrize("name", ["out.csv", "out.parquet"])
def test_a_read_only_file_system_is_reported_with_the_output_path(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    generic_csv: Path,
    tmp_path: Path,
    name: str,
) -> None:
    target = tmp_path / name

    def read_only(self: Path, *args: Any, **kwargs: Any) -> Any:
        raise OSError(errno.EROFS, os.strerror(errno.EROFS), str(self))

    argv = ["ratio-cube", str(generic_csv), "-d", "a", "--numerator", "num", "--denominator", "den"]
    monkeypatch.setattr(Path, "open", read_only)
    monkeypatch.setattr(Path, "unlink", read_only)  # Linux refuses even a missing file
    code = main([*argv, "-o", str(target)])
    assert code == 2
    assert_names_only_the_output(capsys, str(target), errno.EROFS)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows limits the whole path instead")
@pytest.mark.parametrize("name", ["out.csv", "out.parquet"])
def test_a_name_that_is_too_long_is_reported_with_the_output_path(
    capsys: pytest.CaptureFixture[str], generic_csv: Path, tmp_path: Path, name: str
) -> None:
    target = tmp_path / ("x" * 250 + name)
    code = main(
        ["ratio-cube", str(generic_csv), "-d", "a", "--numerator", "num", "--denominator", "den",
         "-o", str(target)]
    )  # fmt: skip
    assert code == 2
    assert_names_only_the_output(capsys, str(target), errno.ENAMETOOLONG)
    assert list(tmp_path.iterdir()) == [generic_csv]


@pytest.mark.skipif(sys.platform == "win32", reason="a mode cannot make a Windows directory locked")
@pytest.mark.parametrize("name", ["out.csv", "out.parquet"])
def test_a_directory_without_write_permission(
    capsys: pytest.CaptureFixture[str], generic_csv: Path, tmp_path: Path, name: str
) -> None:
    directory = tmp_path / "locked"
    directory.mkdir(mode=0o555)
    target = directory / name
    try:
        if os.access(directory, os.W_OK):
            pytest.skip("directory is writable despite mode 555 (root)")
        code = main(
            ["ratio-cube", str(generic_csv), "-d", "a", "--numerator", "num",
             "--denominator", "den", "-o", str(target)]
        )  # fmt: skip
        assert code == 2
        assert_names_only_the_output(capsys, str(target), errno.EACCES)
    finally:
        directory.chmod(0o755)


def test_library_value_error_is_reported(
    capsys: pytest.CaptureFixture[str], generic_csv: Path
) -> None:
    code = main(
        ["ratio-cube", str(generic_csv), "-d", "a", "--numerator", "num", "--denominator", "den",
         "--max-dims", "5"]
    )  # fmt: skip
    assert code == 2
    err = assert_one_line_error(capsys)
    assert "max_dims must be between 1 and 1, got 5" in err


def test_unknown_column_is_a_one_line_error(
    capsys: pytest.CaptureFixture[str], generic_csv: Path
) -> None:
    code = main(
        ["ratio-cube", str(generic_csv), "-d", "zzz", "--numerator", "num", "--denominator", "den"]
    )
    assert code == 2
    assert "columns not found in data: ['zzz']" in assert_one_line_error(capsys)


def test_non_numeric_measure_column_is_a_one_line_error(
    capsys: pytest.CaptureFixture[str], generic_csv: Path
) -> None:
    code = main(
        ["ratio-cube", str(generic_csv), "-d", "b", "--numerator", "a", "--denominator", "den"]
    )
    assert code == 2
    assert_one_line_error(capsys)


def test_polars_error_message_is_trimmed_to_one_line(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    path = write_csv(tmp_path / "bad.csv", ("a", "n", "d"), [("x", "not-a-number", "1")])
    code = main(["ratio-cube", str(path), "-d", "a", "--numerator", "n", "--denominator", "d"])
    assert code == 2
    assert_one_line_error(capsys)


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["bogus"],
        ["--nope"],
        ["cd-ceb"],
        ["cd-ceb", "--women", "w.csv"],
        ["ratio-cube"],
        ["ratio-cube", "in.csv", "-d", "a", "--numerator", "n"],
        ["ratio-cube", "in.csv", "--numerator", "n", "--denominator", "d"],
        ["ratio-cube", "in.csv", "-d", "a", "--numerator", "n", "--denominator", "d",
         "--max-dims", "many"],
        ["ratio-cube", "in.csv", "-d", "a", "--numerator", "n", "--denominator", "d",
         "--min-rows", "1.5"],
    ],
)  # fmt: skip
def test_usage_errors_exit_2_with_single_line(
    capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(argv)
    assert exit_info.value.code == 2
    assert_one_line_error(capsys)


def test_fail_keeps_only_the_first_line(capsys: pytest.CaptureFixture[str]) -> None:
    assert _fail("first\nsecond\nthird") == 2
    assert capsys.readouterr().err == "child-mortality: error: first\n"


def test_fail_with_an_empty_message(capsys: pytest.CaptureFixture[str]) -> None:
    assert _fail("") == 2
    assert _fail("  \n") == 2
    assert capsys.readouterr().err == "child-mortality: error: unknown error\n" * 2


def test_error_with_empty_message_is_still_a_clean_exit(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: object, **kwargs: object) -> pl.DataFrame:
        raise ValueError

    monkeypatch.setattr("child_mortality.cli.iter_cd_ceb_cube", boom)
    assert main(["cd-ceb", "--women", "w.csv", "--households", "h.csv"]) == 2
    err = capsys.readouterr().err
    assert err == "child-mortality: error: ValueError\n"


# --- output files and pipes ----------------------------------------------------------------


@pytest.mark.parametrize("name", ["o.csv", "o.parquet"])
def test_write_cube_leaves_no_temporary_files(tmp_path: Path, name: str) -> None:
    _write_cube(pl.DataFrame({"x": [1]}), tmp_path / name)
    assert [path.name for path in tmp_path.iterdir()] == [name]


@pytest.mark.parametrize("name", ["o.csv", "o.parquet"])
def test_write_cube_replaces_an_existing_file(tmp_path: Path, name: str) -> None:
    target = tmp_path / name
    _write_cube(pl.DataFrame({"x": [1]}), target)
    new = pl.DataFrame({"x": [2, 3]})
    _write_cube(new, target)
    read = pl.read_parquet if name.endswith(".parquet") else pl.read_csv
    assert read(target).equals(new)
    assert [path.name for path in tmp_path.iterdir()] == [name]


@pytest.mark.parametrize("name", ["o.csv", "o.parquet"])
def test_failed_write_keeps_the_previous_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    target = tmp_path / name
    target.write_bytes(b"previous")

    def fail_csv(self: pl.DataFrame, file: IO[bytes], **kwargs: object) -> None:
        file.write(b"trunc")
        raise OSError("disk full")

    def fail_parquet(self: pl.LazyFrame, path: Path) -> None:
        path.write_bytes(b"trunc")
        raise OSError("disk full")

    monkeypatch.setattr(pl.DataFrame, "write_csv", fail_csv)
    monkeypatch.setattr(pl.LazyFrame, "sink_parquet", fail_parquet)
    cube = pl.DataFrame({"x": [1]})
    with pytest.raises(OSError, match="disk full"):
        _write_cube(cube, target)
    assert target.read_bytes() == b"previous"
    assert [path.name for path in tmp_path.iterdir()] == [name]


def test_cli_reports_a_failed_write_and_keeps_the_previous_file(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    generic_csv: Path,
    tmp_path: Path,
) -> None:
    target = tmp_path / "out.csv"
    target.write_text("previous")

    def fail_midway(self: pl.DataFrame, file: IO[bytes], **kwargs: object) -> None:
        file.write(b"trunc")
        raise OSError("disk full")

    monkeypatch.setattr(pl.DataFrame, "write_csv", fail_midway)
    code = main(
        ["ratio-cube", str(generic_csv), "-d", "a", "--numerator", "num", "--denominator", "den",
         "-o", str(target)]
    )  # fmt: skip
    assert code == 2
    assert "disk full" in assert_one_line_error(capsys)
    assert target.read_text() == "previous"


class FailingStdout:
    """A stdout whose writes raise ``error``."""

    def __init__(self, error: OSError) -> None:
        self.error = error

    def write(self, text: str) -> int:
        raise self.error

    def flush(self) -> None:
        raise AssertionError("write fails first")

    def fileno(self) -> int:
        return 99


@pytest.mark.parametrize(
    ("error", "platform"),
    [
        (BrokenPipeError(errno.EPIPE, "Broken pipe"), "linux"),
        (OSError(errno.EINVAL, "Invalid argument"), "win32"),  # how Windows reports a closed pipe
    ],
    ids=["epipe", "windows-einval"],
)
def test_broken_pipe_is_a_quiet_exit(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    generic_csv: Path,
    error: OSError,
    platform: str,
) -> None:
    redirected: list[int] = []
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(sys, "stdout", FailingStdout(error))
    monkeypatch.setattr("os.dup2", lambda source, target: redirected.append(target))
    code = main(
        ["ratio-cube", str(generic_csv), "-d", "a", "--numerator", "num", "--denominator", "den"]
    )
    assert code == 1
    assert capsys.readouterr().err == ""
    assert redirected == [99]  # stdout now points at the null device


@pytest.mark.parametrize(
    ("error", "platform"),
    [
        (OSError(errno.EIO, "I/O error"), "win32"),
        # EINVAL means a closed pipe only on Windows
        (OSError(errno.EINVAL, "Invalid argument"), "linux"),
    ],
    ids=["eio", "posix-einval"],
)
def test_other_stdout_errors_are_reported(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    generic_csv: Path,
    error: OSError,
    platform: str,
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(sys, "stdout", FailingStdout(error))
    code = main(
        ["ratio-cube", str(generic_csv), "-d", "a", "--numerator", "num", "--denominator", "den"]
    )
    assert code == 2
    assert str(error.strerror) in assert_one_line_error(capsys)


def test_detach_stdout_tolerates_a_stdout_without_a_descriptor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class NoFileno:
        def fileno(self) -> int:
            raise ValueError("no descriptor")

    monkeypatch.setattr(sys, "stdout", NoFileno())
    _detach_stdout()


def test_closed_pipe_prints_nothing_to_stderr(generic_csv: Path) -> None:
    read_end, write_end = os.pipe()
    os.close(read_end)  # the reader is gone before the CLI writes
    try:
        # A raw descriptor, not stdout=PIPE: no reader thread, and run() enforces the timeout.
        result = subprocess.run(
            [sys.executable, "-m", "child_mortality", "ratio-cube", str(generic_csv), "-d", "a",
             "--numerator", "num", "--denominator", "den"],
            stdout=write_end,
            stderr=subprocess.PIPE,
            timeout=60,
            check=False,
        )  # fmt: skip
    finally:
        os.close(write_end)
    assert result.stderr == b""
    assert result.returncode == 1


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes and unprivileged symlinks")
def test_write_follows_a_symlink_and_keeps_permissions(tmp_path: Path) -> None:
    real = tmp_path / "real.csv"
    real.write_text("previous")
    real.chmod(0o600)
    link = tmp_path / "link.csv"
    link.symlink_to(real)
    _write_cube(pl.DataFrame({"x": [1]}), link)
    assert link.is_symlink()
    assert pl.read_csv(real).equals(pl.DataFrame({"x": [1]}))
    assert real.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("name", ["missing_dir/out.csv", "a_dir.csv"])
def test_output_errors_name_the_output_not_the_temporary_file(
    capsys: pytest.CaptureFixture[str], generic_csv: Path, tmp_path: Path, name: str
) -> None:
    (tmp_path / "a_dir.csv").mkdir()
    code = main(
        ["ratio-cube", str(generic_csv), "-d", "a", "--numerator", "num", "--denominator", "den",
         "-o", str(tmp_path / name)]
    )  # fmt: skip
    assert code == 2
    message = assert_one_line_error(capsys)
    assert ".tmp" not in message
    # OSError shows the path's repr (backslashes doubled on Windows), so match the user's leaf name.
    assert Path(name).parts[0] in message


def test_a_read_only_output_is_not_replaced(tmp_path: Path) -> None:
    target = tmp_path / "ro.csv"
    target.write_text("previous")
    target.chmod(0o444)
    cube = pl.DataFrame({"x": [1]})
    try:
        with pytest.raises(PermissionError):
            _write_cube(cube, target)
        assert target.read_text() == "previous"
    finally:
        target.chmod(0o644)


def test_whitespace_only_error_message_names_the_exception(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, generic_csv: Path
) -> None:
    def raise_blank(*args: object, **kwargs: object) -> pl.DataFrame:
        raise ValueError("   ")

    monkeypatch.setattr("child_mortality.cli.iter_ratio_cube", raise_blank)
    code = main(
        ["ratio-cube", str(generic_csv), "-d", "a", "--numerator", "num", "--denominator", "den"]
    )
    assert code == 2
    assert "ValueError" in assert_one_line_error(capsys)


# --- package entry points ------------------------------------------------------------------


def test_module_entry_point_in_process(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", ["child-mortality", "--version"])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("child_mortality", run_name="__main__")
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.startswith("child-mortality ")


def test_python_dash_m_help() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "child_mortality", "--help"],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0
    assert result.stdout.startswith("usage: child-mortality")
    assert "cd-ceb" in result.stdout
    assert "ratio-cube" in result.stdout
    assert result.stderr == ""


def test_python_dash_m_error_has_exit_code_2(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "child_mortality", "ratio-cube", str(tmp_path / "nope.csv"),
         "-d", "a", "--numerator", "n", "--denominator", "d"],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )  # fmt: skip
    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr.startswith("child-mortality: error: ")
    assert "Traceback" not in result.stderr


def test_public_exports() -> None:
    assert set(child_mortality.__all__) == {
        "DIMENSIONS",
        "__version__",
        "cd_ceb_cube",
        "iter_cd_ceb_cube",
        "iter_ratio_cube",
        "load_households",
        "load_women",
        "ratio_cube",
    }
    assert child_mortality.ratio_cube is ratio_cube
    assert child_mortality.cd_ceb_cube is cd_ceb_cube


def test_version_matches_installed_metadata() -> None:
    assert __version__ == importlib.metadata.version("child-mortality")


def test_version_falls_back_when_not_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    try:
        reloaded = importlib.reload(child_mortality)
        assert reloaded.__version__ == "0+unknown"
    finally:
        monkeypatch.undo()
        importlib.reload(child_mortality)
    assert child_mortality.__version__ == importlib.metadata.version("child-mortality")


@pytest.mark.parametrize("name", ["^a.*$", "*"])
def test_column_names_shaped_like_patterns_are_literal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    path = tmp_path / "regex.csv"
    path.write_text(f"{name},ab,n,d\nx,1,1,2\ny,2,2,3\n", encoding="utf-8")
    argv = ["ratio-cube", str(path), "-d", name, "--numerator", "n", "--denominator", "d"]
    assert main(argv) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"cut_size,cut,{name},rows,numerator,denominator,ratio"
    assert [line.split(",")[2] for line in lines[1:]] == ["x", "y"]
    as_measure = ["ratio-cube", str(path), "-d", "ab", "--numerator", name, "--denominator", name]
    path.write_text(f"{name},ab\n1,u\n3,u\n", encoding="utf-8")
    assert main(as_measure) == 0
    assert capsys.readouterr().out.splitlines()[1] == "1,ab,u,2,4,4,1.0"
