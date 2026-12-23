"""Tests for ``child_mortality.survey`` on tiny temporary CSV files."""

from pathlib import Path

import polars as pl
import pytest

from child_mortality.cube import NullMeasures
from child_mortality.survey import (
    DENOMINATOR,
    DIMENSIONS,
    JOIN_KEYS,
    NA_VALUES,
    NUMERATOR,
    _join_women_households,
    cd_ceb_cube,
    load_households,
    load_women,
    read_strings,
)
from conftest import HOUSEHOLD_HEADER, WOMEN_HEADER, write_csv, write_indexed_csv


def test_constants() -> None:
    assert JOIN_KEYS == ("Cluster number", "Household number")
    assert NUMERATOR == "Children died"
    assert DENOMINATOR == "Total children ever born"
    assert NA_VALUES == ("NA", "")
    assert len(DIMENSIONS) == len(set(DIMENSIONS)) == 9


def test_load_women_drops_index_and_types_columns(women_csv: Path) -> None:
    lazy = load_women(women_csv)
    assert isinstance(lazy, pl.LazyFrame)
    frame = lazy.collect()
    assert frame.columns == list(WOMEN_HEADER)  # the unnamed index column is gone
    assert frame.height == 4
    for column in ("Total children ever born", "Sons who have died", "Daughters who have died"):
        assert frame.schema[column] == pl.Int64
    for column in ("Cluster number", "Household number", "Age in 5-year groups"):
        assert frame.schema[column] == pl.String


def test_load_women_reads_na_and_empty_as_null(women_csv: Path) -> None:
    frame = load_women(women_csv).collect()
    assert frame["Total children ever born"].to_list() == [2, 3, None, 4]
    assert frame["Sons who have died"].to_list() == [1, 0, None, None]


def test_load_households_keeps_every_column_as_string(households_csv: Path) -> None:
    frame = load_households(households_csv).collect()
    assert frame.columns == list(HOUSEHOLD_HEADER)
    assert set(frame.schema.values()) == {pl.String}
    assert frame["Type of place of residence"].to_list() == ["Urban", None, "Rural"]
    assert frame["Age in 5-year groups"].to_list() == ["40", None, "50"]


def test_loaders_accept_str_paths(women_csv: Path, households_csv: Path) -> None:
    assert load_women(str(women_csv)).collect().height == 4
    assert load_households(str(households_csv)).collect().height == 3


def test_join_keeps_unmatched_women_with_null_household_columns(
    women_csv: Path, households_csv: Path
) -> None:
    joined = _join_women_households(load_women(women_csv), load_households(households_csv))
    frame = joined.collect().sort("Cluster number", "Household number", "Age in 5-year groups")
    assert frame.height == 4
    assert frame["Type of place of residence"].to_list() == ["Urban", "Urban", None, None]
    unmatched = frame.filter(pl.col("Cluster number") == "9")
    assert unmatched.height == 1
    assert unmatched["Type of place of residence"].null_count() == 1


def test_join_suffixes_overlapping_columns(women_csv: Path, households_csv: Path) -> None:
    joined = _join_women_households(load_women(women_csv), load_households(households_csv))
    columns = joined.collect_schema().names()
    assert "Age in 5-year groups" in columns
    assert "Age in 5-year groups_household" in columns
    assert columns.count("Cluster number") == 1
    assert columns.count("Household number") == 1
    frame = joined.collect().sort("Cluster number", "Household number", "Age in 5-year groups")
    assert frame["Age in 5-year groups_household"].to_list() == ["40", "40", None, None]


def test_children_died_is_sons_plus_daughters(women_csv: Path, households_csv: Path) -> None:
    joined = _join_women_households(load_women(women_csv), load_households(households_csv))
    frame = joined.collect()
    assert frame.schema[NUMERATOR] == pl.Int64
    # (1, 0) -> 1; (0, 2) -> 2; (NA, NA) -> null; (NA, 1) -> null (an unknown count is unknown)
    by_key = {
        (row["Cluster number"], row["Household number"], row["Age in 5-year groups"]): row[
            NUMERATOR
        ]
        for row in frame.to_dicts()
    }
    assert by_key == {
        ("1", "1", "20-24"): 1,
        ("1", "1", "25-29"): 2,
        ("1", "2", "20-24"): None,
        ("9", "9", "30-34"): None,
    }


def test_cd_ceb_cube_errors_on_null_counts_by_default(
    women_csv: Path, households_csv: Path
) -> None:
    with pytest.raises(ValueError, match="Total children ever born"):
        cd_ceb_cube(women_csv, households_csv, dimensions=["Type of place of residence"])


def test_null_count_error_names_the_raw_column_and_its_row_in_the_women_file(
    tmp_path: Path,
) -> None:
    women = write_indexed_csv(
        tmp_path / "w.csv",
        WOMEN_HEADER,
        [
            ("3", "1", "20-24", "2", "0", "0"),
            ("2", "1", "20-24", "2", "NA", "0"),
            ("1", "1", "20-24", "", "0", "0"),
        ],
    )
    # households in the opposite order: the join must not decide which row is reported
    households = write_indexed_csv(
        tmp_path / "h.csv", HOUSEHOLD_HEADER, [(str(i), "1", "Urban", "40") for i in (1, 2, 3)]
    )
    with pytest.raises(ValueError) as info:
        cd_ceb_cube(women, households, dimensions=["Type of place of residence"])
    assert str(info.value).startswith(
        "column 'Total children ever born' is null in 1 row (first at row 3); "
        "column 'Sons who have died' is null in 1 row (first at row 2); set null_measures"
    )


@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        # complete-case: only the two Urban women with every count known
        ("drop", [(1, "Type of place of residence", "Urban", 2, 3.0, 5.0, 0.6)]),
        # each unknown count is 0: the NA woman adds 0 / 0, the (NA, 1) woman adds 1 / 4
        (
            "zero",
            [
                (1, "Type of place of residence", "Urban", 2, 3.0, 5.0, 0.6),
                (1, "Type of place of residence", None, 2, 1.0, 4.0, 0.25),
            ],
        ),
    ],
)
def test_drop_and_zero_count_every_woman_with_an_unknown_count(
    women_csv: Path,
    households_csv: Path,
    caplog: pytest.LogCaptureFixture,
    policy: NullMeasures,
    expected: list[tuple[object, ...]],
) -> None:
    cube = cd_ceb_cube(
        women_csv, households_csv, dimensions=["Type of place of residence"], null_measures=policy
    )
    assert cube.rows() == expected
    # (NA, NA, NA) and (4, NA, 1): a null death count alone also counts
    assert [r.getMessage() for r in caplog.records] == [
        f"null_measures={policy!r}: 2 rows have a null measure",
        "1 woman has no matching household (first at row 4); their household values are missing",
    ]


def test_duplicate_household_keys_raise(tmp_path: Path, women_csv: Path) -> None:
    households = write_indexed_csv(
        tmp_path / "dup.csv",
        HOUSEHOLD_HEADER,
        [("1", "1", "Urban", "40"), ("1", "1", "Rural", "41")],
    )
    with pytest.raises(ValueError, match="not unique"):
        _join_women_households(load_women(women_csv), load_households(households))


def test_cd_ceb_cube_with_custom_dimensions(women_csv: Path, households_csv: Path) -> None:
    cube = cd_ceb_cube(
        women_csv,
        households_csv,
        dimensions=["Type of place of residence"],
        null_measures="zero",
    )
    assert cube.columns == [
        "cut_size",
        "cut",
        "Type of place of residence",
        "rows",
        "numerator",
        "denominator",
        "ratio",
    ]
    # Urban: women 1 and 2 (died 1 + 2 = 3, born 2 + 3 = 5); missing: NA household (0 / 0) and
    # the unmatched woman (died 1, born 4).
    assert cube.rows() == [
        (1, "Type of place of residence", "Urban", 2, 3.0, 5.0, 0.6),
        (1, "Type of place of residence", None, 2, 1.0, 4.0, 0.25),
    ]


def test_cd_ceb_cube_passes_max_dims_and_min_rows(women_csv: Path, households_csv: Path) -> None:
    dims = ["Type of place of residence", "Age in 5-year groups"]
    full = cd_ceb_cube(women_csv, households_csv, dimensions=dims, null_measures="zero")
    assert full["cut_size"].max() == 2
    one = cd_ceb_cube(women_csv, households_csv, dimensions=dims, max_dims=1, null_measures="zero")
    assert one["cut_size"].max() == 1
    frequent = cd_ceb_cube(
        women_csv, households_csv, dimensions=dims, min_rows=2, null_measures="zero"
    )
    assert frequent.equals(full.filter(pl.col("rows") >= 2))


def test_cd_ceb_cube_defaults_to_survey_dimensions(tmp_path: Path) -> None:
    keys = list(JOIN_KEYS)
    women = write_indexed_csv(
        tmp_path / "w.csv",
        [*keys, DENOMINATOR, "Sons who have died", "Daughters who have died"],
        [("1", "1", "3", "1", "0")],
    )
    households = write_csv(
        tmp_path / "h.csv", [*keys, *DIMENSIONS[1:]], [("1", "1", *["x"] * (len(DIMENSIONS) - 1))]
    )
    with pytest.raises(ValueError, match="columns not found"):
        cd_ceb_cube(women, households)  # the women's file lacks the age dimension


def test_cd_ceb_cube_default_dimensions_when_all_present(tmp_path: Path) -> None:
    keys = list(JOIN_KEYS)
    women = write_csv(
        tmp_path / "w.csv",
        ["", *keys, DENOMINATOR, "Sons who have died", "Daughters who have died", DIMENSIONS[0]],
        [("1", "1", "1", "3", "1", "0", "20-24")],
    )
    households = write_csv(
        tmp_path / "h.csv", [*keys, *DIMENSIONS[1:]], [("1", "1", *["x"] * (len(DIMENSIONS) - 1))]
    )
    cube = cd_ceb_cube(women, households, max_dims=1)
    assert cube["cut"].to_list() == list(DIMENSIONS)
    assert set(cube["ratio"].to_list()) == {1 / 3}


@pytest.mark.parametrize(
    ("text", "repeated"),
    [
        pytest.param("a,b,a\n1,2,3\n", "'a'", id="plain"),
        pytest.param("a,a\n", "'a'", id="header-only"),
        pytest.param('\ufeff"a,b",n,"a,b"\n1,2,3\n', "'a,b'", id="bom-and-quoted"),
        pytest.param('a,"a"\n1,2\n', "'a'", id="quoted-and-bare"),
        pytest.param("\n\r\na,a\n1,2\n", "'a'", id="blank-lines-first"),
        pytest.param(",n,\n1,2,3\n", "''", id="unnamed"),
        pytest.param('"",n,\n1,2,3\n', "''", id="quoted-empty-and-empty"),
        pytest.param("a,a,b,b\n1,2,3,4\n", "'a', 'b'", id="two-names"),
        pytest.param("a,a_duplicated_0,a\n1,2,3\n", "'a'", id="clashes-with-the-renaming"),
    ],
)
def test_a_repeated_header_is_named(tmp_path: Path, text: str, repeated: str) -> None:
    path = tmp_path / "dup.csv"
    path.write_bytes(text.encode())
    with pytest.raises(ValueError, match=f"repeats the column name {repeated}$") as error:
        read_strings(path)
    assert len(str(error.value).splitlines()) == 1


def test_a_repeated_header_is_read_from_the_named_file(tmp_path: Path) -> None:
    """The name is not a pattern for the second read either (it would match data1.csv)."""
    (tmp_path / "data1.csv").write_text("b,b\n1,2\n", encoding="utf-8")
    path = tmp_path / "data[1].csv"
    path.write_text("a,a\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"repeats the column name 'a'$"):
        read_strings(path)


@pytest.mark.parametrize(
    "header",
    [("a", "a_duplicated_0"), ("x_duplicated_0", "n"), ("x_duplicated_0",), ("", "a", "A")],
    ids=["beside-its-base", "alone", "one-column", "case-differs"],
)
def test_a_column_that_looks_renamed_is_not_a_repeat(
    tmp_path: Path, header: tuple[str, ...]
) -> None:
    path = write_csv(tmp_path / "f.csv", header, [["1"] * len(header)])
    assert read_strings(path).collect_schema().names() == list(header)


def test_a_repeated_header_in_the_household_file_is_named(tmp_path: Path) -> None:
    path = write_indexed_csv(
        tmp_path / "h.csv", [*JOIN_KEYS, "Has radio", "Has radio"], [("1", "1", "Yes", "No")]
    )
    with pytest.raises(ValueError, match="repeats the column name 'Has radio'"):
        load_households(path)
