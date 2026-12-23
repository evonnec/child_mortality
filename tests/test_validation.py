"""Invalid values, unmatched women and the data-quality report."""

import logging
from decimal import Decimal
from itertools import product
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from child_mortality.cli import main
from child_mortality.cube import NullMeasures, OnInvalid, ratio_cube
from child_mortality.survey import cd_ceb_cube
from conftest import (
    DATA_DIR,
    HOUSEHOLD_HEADER,
    WOMEN_HEADER,
    needs_data,
    write_csv,
    write_indexed_csv,
)

AGE = "Age in 5-year groups"
NAN, INF = float("nan"), float("inf")
BORN, SONS, DAUGHTERS = WOMEN_HEADER[3:]
TAIL = (
    "; clean the values at the source, or set on_invalid (CLI: --on-invalid) to 'drop' to leave"
    " those rows out or 'warn' to keep them as they are"
)


def survey_files(tmp_path: Path, *counts: tuple[str, str, str]) -> tuple[Path, Path]:
    """One woman per (born, sons died, daughters died), all in the one household."""
    women = [("1", "1", "30-34", *row) for row in counts]
    return (
        write_indexed_csv(tmp_path / "w.csv", WOMEN_HEADER, women),
        write_indexed_csv(tmp_path / "h.csv", HOUSEHOLD_HEADER, [("1", "1", "Urban", "40")]),
    )


def sums(cube: pl.DataFrame) -> tuple[Any, ...]:
    return cube.select("rows", "numerator", "denominator").row(0)


def messages(caplog: pytest.LogCaptureFixture, level: int = logging.WARNING) -> list[str]:
    """The messages at ``level``, leaving out the progress of the walk, which is also INFO."""
    records = [r for r in caplog.records if not hasattr(r, "progress")]
    return [r.getMessage() for r in records if r.levelno == level]


def test_the_error_names_every_column_its_count_and_first_row() -> None:
    frame = pl.DataFrame({"g": ["x"] * 4, "n": [1.0, NAN, INF, 1.0], "d": [1.0, 1.0, 1.0, -INF]})
    with pytest.raises(ValueError) as error:
        ratio_cube(frame, ["g"], "n", "d")
    assert str(error.value) == (
        "column 'n' is NaN or infinite in 2 rows (first at row 2); "
        "column 'd' is NaN or infinite in 1 row (first at row 4)"
        f"{TAIL} (a NaN makes the ratio of its cells NaN)"
    )


def test_a_column_that_is_both_measures_is_named_once() -> None:
    frame = pl.DataFrame({"g": ["x"] * 3, "n": [1.0, NAN, None]})
    with pytest.raises(ValueError, match=r"^column 'n' is null in 1 row \(first at row 3\); set"):
        ratio_cube(frame, ["g"], "n", "n")
    with pytest.raises(
        ValueError, match=r"^column 'n' is NaN .* in 1 row \(first at row 2\); clean"
    ):
        ratio_cube(frame, ["g"], "n", "n", null_measures="drop")


def test_drop_leaves_the_whole_row_out(caplog: pytest.LogCaptureFixture) -> None:
    frame = pl.DataFrame({"g": ["x"] * 3, "n": [1.0, NAN, 2.0], "d": [2.0, 5.0, INF]})
    assert sums(ratio_cube(frame, ["g"], "n", "d", on_invalid="drop")) == (1, 1.0, 2.0)
    assert messages(caplog) == [
        "on_invalid='drop': column 'n' is NaN or infinite in 1 row (first at row 2); "
        "column 'd' is NaN or infinite in 1 row (first at row 3); leaving out 2 rows"
    ]


def test_warn_keeps_the_values(caplog: pytest.LogCaptureFixture) -> None:
    frame = pl.DataFrame({"g": ["x", "x", "y"], "n": [1.0, NAN, 1.0], "d": [2.0, 2.0, 4.0]})
    cube = ratio_cube(frame, ["g"], "n", "d", on_invalid="warn")
    assert str(cube["ratio"].to_list()) == "[nan, 0.25]"
    assert cube["rows"].to_list() == [2, 1]
    assert messages(caplog) == [
        "on_invalid='warn': column 'n' is NaN or infinite in 1 row (first at row 2); "
        "keeping 1 row as read"
    ]


def test_an_unknown_policy_is_rejected() -> None:
    frame = pl.DataFrame({"g": ["x"], "n": [1], "d": [2]})
    with pytest.raises(ValueError, match="on_invalid must be one of"):
        ratio_cube(frame, ["g"], "n", "d", on_invalid="skip")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "dtype", [pl.Int8, pl.UInt64, pl.Int128, pl.Float32, pl.Decimal(10, 2)], ids=str
)
def test_every_numeric_dtype_passes_the_finite_check(dtype: pl.DataType) -> None:
    values: list[Any] = [Decimal(1), None] if isinstance(dtype, pl.Decimal) else [1, None]
    frame = pl.DataFrame({"g": ["x", "x"], "n": values}, schema_overrides={"n": dtype})
    cube = ratio_cube(frame, ["g"], "n", "n", null_measures="drop")
    assert sums(cube) == (1, 1.0, 1.0)


def test_a_boolean_measure_is_still_not_numeric() -> None:
    frame = pl.DataFrame({"g": ["x"], "n": [True], "d": [2]})
    with pytest.raises(ValueError, match="must be numeric, not Boolean"):
        ratio_cube(frame, ["g"], "n", "d")


@pytest.mark.parametrize("token", ["NaN", "inf", "-inf", "1e999"])
def test_cli_rejects_text_that_casts_to_a_non_finite_number(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], token: str
) -> None:
    path = write_csv(tmp_path / "f.csv", ("g", "n", "d"), [("x", "1", "2"), ("x", "1", token)])
    argv = ["ratio-cube", str(path), "-d", "g", "--numerator", "n", "--denominator", "d"]
    assert main(argv) == 2
    (line,) = capsys.readouterr().err.splitlines()
    assert line.startswith("child-mortality: error: column 'd' is NaN or infinite in 1 row")
    assert "(first at row 2); clean the values" in line
    assert "--on-invalid" in line


# (num, den) with a null, an invalid value, both at once, and neither
MIXED = [(1.0, 4.0), (None, 4.0), (NAN, 4.0), (None, INF)]


@pytest.mark.parametrize(
    ("null_measures", "on_invalid", "expected", "dropped", "warned"),
    [
        ("drop", "drop", (1, 1.0, 4.0), (2, 2, 3), "leaving out 2 rows"),
        ("drop", "warn", (2, NAN, 8.0), (2, 0, 2), "keeping 1 row as read"),
        ("zero", "drop", (2, 1.0, 8.0), (0, 2, 2), "leaving out 2 rows"),
        ("zero", "warn", (4, NAN, INF), (0, 0, 0), "keeping 2 rows as read"),
    ],
)
def test_nulls_and_invalid_values_together(
    caplog: pytest.LogCaptureFixture,
    null_measures: NullMeasures,
    on_invalid: OnInvalid,
    expected: tuple[int, float, float],
    dropped: tuple[int, int, int],
    warned: str,
) -> None:
    """A row that is null and invalid is counted as both and dropped once."""
    num, den = zip(*MIXED, strict=True)
    frame = pl.DataFrame({"g": ["x"] * 4, "n": num, "d": den})
    with caplog.at_level(logging.INFO, "child_mortality"):
        cube = ratio_cube(
            frame, ["g"], "n", "d", null_measures=null_measures, on_invalid=on_invalid
        )
    assert str(sums(cube)) == str(expected)
    info = messages(caplog, logging.INFO)
    assert info[-4:] == [
        "invalid rows: 2",
        f"dropped by null_measures: {dropped[0]}",
        f"dropped by on_invalid: {dropped[1]}",
        f"dropped rows: {dropped[2]}",
    ]
    assert messages(caplog) == [
        f"null_measures={null_measures!r}: 2 rows have a null measure",
        f"on_invalid={on_invalid!r}: column 'n' is NaN or infinite in 1 row (first at row 3); "
        f"column 'd' is NaN or infinite in 1 row (first at row 4); {warned}",
    ]


def test_warn_says_nothing_when_every_invalid_row_is_dropped_as_null(
    caplog: pytest.LogCaptureFixture,
) -> None:
    frame = pl.DataFrame({"g": ["x", "x"], "n": [1.0, None], "d": [2.0, NAN]})
    cube = ratio_cube(frame, ["g"], "n", "d", null_measures="drop", on_invalid="warn")
    assert sums(cube) == (1, 1.0, 2.0)
    assert messages(caplog) == ["null_measures='drop': 1 rows have a null measure"]


@pytest.mark.parametrize(
    ("counts", "problem"),
    [
        (("-1", "0", "0"), f"column {BORN!r} is negative"),
        (("2", "-1", "0"), f"column {SONS!r} is negative"),
        (("2", "0", "-1"), f"column {DAUGHTERS!r} is negative"),
        (("1", "1", "1"), f"{SONS!r} + {DAUGHTERS!r} is more than {BORN!r}"),
        # one count unknown, the known one already too high
        (("1", "2", "NA"), f"{SONS!r} + {DAUGHTERS!r} is more than {BORN!r}"),
    ],
)
def test_each_count_rule(tmp_path: Path, counts: tuple[str, str, str], problem: str) -> None:
    women, households = survey_files(tmp_path, ("3", "1", "1"), counts)
    null_policies: tuple[NullMeasures, ...] = ("drop", "zero")
    for null_measures in null_policies:
        with pytest.raises(ValueError) as error:
            cd_ceb_cube(women, households, dimensions=[AGE], null_measures=null_measures)
        assert str(error.value) == f"{problem} in 1 row (first at row 2){TAIL}"


@pytest.mark.parametrize("name", [BORN, SONS, DAUGHTERS])
@pytest.mark.parametrize("token", ["NaN", "nan", "inf", "1e999"])
def test_a_non_finite_count_follows_on_invalid(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str, token: str
) -> None:
    """It cannot be an Int64, but it is an invalid value and not a failed load."""
    counts = [token if name == column else "1" for column in (BORN, SONS, DAUGHTERS)]
    paths = survey_files(tmp_path, ("3", "1", "1"), (counts[0], counts[1], counts[2]))
    argv = ["cd-ceb", "--women", str(paths[0]), "--households", str(paths[1]), "-d", AGE]
    problem = f"column {name!r} is NaN or infinite in 1 row (first at row 2)"
    assert main(argv) == 2
    (line,) = capsys.readouterr().err.splitlines()
    assert line.startswith(f"child-mortality: error: {problem}")
    assert line.endswith(f"{TAIL} (a NaN makes the ratio of its cells NaN)")
    assert main([*argv, "--on-invalid", "drop"]) == 0
    out, err = capsys.readouterr()
    # without that row the counts are whole numbers again, so no sum prints with ".0"
    assert out.splitlines()[1:] == ["1,Age in 5-year groups,30-34,1,2,3,0.6666666666666666"]
    assert err.endswith("leaving out 1 row\n")
    assert main([*argv, "--on-invalid", "warn"]) == 0
    out, err = capsys.readouterr()
    assert out.splitlines()[1].startswith("1,Age in 5-year groups,30-34,2,")
    assert err.endswith("keeping 1 row as read\n")


def test_a_nan_count_breaks_only_its_own_rule(tmp_path: Path) -> None:
    """NaN sorts above every number in polars, but it is no count to compare with the others."""
    paths = survey_files(tmp_path, ("1", "NaN", "0"), ("NaN", "1", "1"), ("1", "NaN", "2"))
    with pytest.raises(ValueError) as error:
        cd_ceb_cube(*paths, dimensions=[AGE])
    problems = str(error.value).split("; clean")[0].split("; ")
    assert problems == [
        f"column {BORN!r} is NaN or infinite in 1 row (first at row 2)",
        f"column {SONS!r} is NaN or infinite in 2 rows (first at row 1)",
        f"{SONS!r} + {DAUGHTERS!r} is more than {BORN!r} in 1 row (first at row 3)",
    ]


@pytest.mark.parametrize("token", ["1.5", "abc", "99999999999999999999"])
def test_other_text_in_a_count_is_an_error_beside_a_nan_too(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], token: str
) -> None:
    for other in ("1", "NaN"):
        paths = survey_files(tmp_path, (other, "0", "0"), (token, "0", "0"))
        argv = ["cd-ceb", "--women", str(paths[0]), "--households", str(paths[1]), "-d", AGE]
        assert main([*argv, "--on-invalid", "drop"]) == 2
        (line,) = capsys.readouterr().err.splitlines()
        assert BORN in line
        assert token in line


def test_text_in_the_counts_prints_one_line_every_time(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """Many casts failing at once made polars' threads panic, on stderr, in some of the runs."""
    paths = survey_files(tmp_path, ("abc", "1", "1"), ("1", "1", "0"))
    argv = ["cd-ceb", "--women", str(paths[0]), "--households", str(paths[1]), "-d", AGE]
    for _ in range(40):
        assert main(argv) == 2
        assert len(capfd.readouterr().err.splitlines()) == 1


@pytest.mark.parametrize(
    "counts",
    [("0", "0", "0"), ("2", "1", "1"), ("NA", "2", "1"), ("1", "1", "NA"), ("NA", "NA", "NA")],
)
def test_counts_that_break_no_rule(tmp_path: Path, counts: tuple[str, str, str]) -> None:
    """An unknown count never makes a row invalid, also when ``zero`` then reads it as 0."""
    women, households = survey_files(tmp_path, counts)
    cube = cd_ceb_cube(women, households, dimensions=[AGE], null_measures="zero")
    assert cube["rows"].to_list() == [1]


@pytest.mark.parametrize(
    ("null_measures", "on_invalid"), list(product(("drop", "zero"), ("drop", "warn")))
)
def test_cd_ceb_policies_together(
    tmp_path: Path, null_measures: NullMeasures, on_invalid: OnInvalid
) -> None:
    women, households = survey_files(tmp_path, ("3", "1", "0"), ("1", "2", "NA"))
    cube = cd_ceb_cube(
        women,
        households,
        dimensions=[AGE],
        null_measures=null_measures,
        on_invalid=on_invalid,
    )
    kept = null_measures == "zero" and on_invalid == "warn"
    assert sums(cube) == ((2, 3.0, 4.0) if kept else (1, 1.0, 3.0))


def unmatched_files(tmp_path: Path) -> tuple[Path, Path]:
    women = [("1", "1", "30-34", "2", "0", "1")]
    women += [(key, "7", "30-34", "1", "0", "0") for key in ("7", "NA")]
    return (
        write_indexed_csv(tmp_path / "w.csv", WOMEN_HEADER, women),
        write_indexed_csv(tmp_path / "h.csv", HOUSEHOLD_HEADER, [("1", "1", "Urban", "40")]),
    )


def test_unmatched_women_are_counted(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    women, households = unmatched_files(tmp_path)
    assert cd_ceb_cube(women, households, dimensions=[AGE])["rows"].to_list() == [3]
    said = "2 women have no matching household (first at row 2)"
    assert messages(caplog) == [f"{said}; their household values are missing"]
    with pytest.raises(ValueError) as error:
        cd_ceb_cube(women, households, dimensions=[AGE], require_match=True)
    assert str(error.value).startswith(f"{said}; check 'Cluster number' and 'Household number'")
    assert "--require-match" in str(error.value)


def test_a_column_named_like_the_row_index_is_ignored(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    header = (*WOMEN_HEADER, "row", "|row", "len")
    rows = [("7", "1", "30-34", "1", "0", "0", "a", "b", "c")]
    women = write_csv(tmp_path / "w.csv", header, rows)
    households = write_csv(tmp_path / "h.csv", HOUSEHOLD_HEADER, [("1", "1", "Urban", "40")])
    assert cd_ceb_cube(women, households, dimensions=[AGE]).height == 1
    assert messages(caplog)[0].startswith("1 woman has no matching household (first at row 1)")


def test_require_match_passes_when_every_woman_matches(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    women, households = survey_files(tmp_path, ("1", "0", "0"))
    assert cd_ceb_cube(women, households, dimensions=[AGE], require_match=True).height == 1
    assert messages(caplog) == []


def test_report_counts_repeated_women_and_nulls(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    header = ("caseid", *WOMEN_HEADER)
    rows = [("a", "1", "1", "NA", "2", "0", "1")] * 3
    rows += [("NA", "1", "1", "30-34", "1", "1", "1")] * 2  # a missing id is not a repeat
    women = write_csv(tmp_path / "w.csv", header, rows)
    households = write_csv(tmp_path / "h.csv", HOUSEHOLD_HEADER, [("1", "1", "Urban", "40")])
    argv = ["cd-ceb", "--women", str(women), "--households", str(households), "-d", AGE]
    assert main([*argv, "--on-invalid", "drop", "--report"]) == 0
    lines = capsys.readouterr().err.splitlines()
    assert lines[0].startswith("child-mortality: warning: on_invalid='drop': ")
    assert lines[0].endswith("; leaving out 2 rows")
    assert lines[1:] == [
        f"child-mortality: report: {line}"
        for line in (
            "women rows: 5",
            "household rows: 1",
            "joined rows: 5",  # before the two are dropped
            "unmatched women: 0",
            "duplicate women ids: 2",
            f"nulls in dimension {AGE!r}: 3",
            "invalid rows: 2",
            "dropped by null_measures: 0",
            "dropped by on_invalid: 2",
            "dropped rows: 2",
        )
    ]
    # without the flag, and after a run with it, only the warning is printed
    assert main([*argv, "--on-invalid", "drop"]) == 0
    assert len(capsys.readouterr().err.splitlines()) == 1


@needs_data
def test_report_on_the_shipped_data(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, "child_mortality"):
        cd_ceb_cube(DATA_DIR / "women.csv", DATA_DIR / "household.csv", max_dims=1)
    info = messages(caplog, logging.INFO)
    assert info[:5] == [
        "women rows: 8,348",
        "household rows: 6,290",
        "joined rows: 8,348",
        "unmatched women: 0",
        "duplicate women ids: 0",
    ]
    assert "nulls in dimension 'Time to get to water source (minutes)': 161" in info
    assert info[-4:] == [
        "invalid rows: 0",
        "dropped by null_measures: 0",
        "dropped by on_invalid: 0",
        "dropped rows: 0",
    ]


def test_report_says_when_women_have_no_id(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    women, households = survey_files(tmp_path, ("1", "0", "0"))
    with caplog.at_level(logging.INFO, "child_mortality"):
        cd_ceb_cube(women, households, dimensions=[AGE])
    said = "duplicate women ids: not checked (no 'caseid' column)"
    assert said in messages(caplog, logging.INFO)


def test_ratio_cube_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    path = write_csv(tmp_path / "f.csv", ("g", "n", "d"), [("NA", "1", "2"), ("x", "NA", "2")])
    argv = ["ratio-cube", str(path), "-d", "g", "--numerator", "n", "--denominator", "d"]
    assert main([*argv, "--null-measures", "drop", "--report"]) == 0
    assert capsys.readouterr().err.splitlines()[1:] == [
        "child-mortality: report: rows read: 2",
        "child-mortality: report: nulls in dimension 'g': 1",
        "child-mortality: report: invalid rows: 0",
        "child-mortality: report: dropped by null_measures: 1",
        "child-mortality: report: dropped by on_invalid: 0",
        "child-mortality: report: dropped rows: 1",
    ]
    # only the flag prints the report, whatever the level the calling program logs at
    with caplog.at_level(logging.INFO, "child_mortality"):
        assert main([*argv, "--null-measures", "drop"]) == 0
    assert len(capsys.readouterr().err.splitlines()) == 1
