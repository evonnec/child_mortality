"""The cube block by block: ``iter_ratio_cube``, ``iter_cd_ceb_cube`` and the writers (#9)."""

import errno
import io
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from child_mortality import cd_ceb_cube, iter_cd_ceb_cube, iter_ratio_cube, ratio_cube
from child_mortality.cli import _write_cube, main
from conftest import DATA_DIR, needs_data
from mock_helpers import observe, skewed_table, wide_table, write_text

DIMS = ["a", "b", "c", "d"]
SURVEY = (DATA_DIR / "women.csv", DATA_DIR / "household.csv")


def table() -> pl.DataFrame:
    return wide_table(64, DIMS, 0)


@pytest.mark.parametrize("min_rows", [1, 10, 65])
def test_the_blocks_are_the_cube_cut_by_cut(min_rows: int) -> None:
    frame = skewed_table(64, 3)
    dims = ["s0", "s1", "s2"]
    blocks = list(iter_ratio_cube(frame, dims, "num", "den", min_rows=min_rows))
    whole = ratio_cube(frame, dims, "num", "den", min_rows=min_rows)
    assert [block["cut"].unique().to_list() for block in blocks] == [
        [cut] for cut in whole["cut"].unique(maintain_order=True)
    ]
    if blocks:
        assert pl.concat(blocks).equals(whole)
    else:
        assert whole.is_empty()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"min_rows": 0}, "min_rows"),
        ({"max_cuts": 3}, "gives 15 cuts"),
        ({"null_measures": "skip"}, "null_measures"),
    ],
)
def test_wrong_arguments_raise_at_the_call(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        iter_ratio_cube(table(), DIMS, "num", "den", **kwargs)  # no block is asked for


def test_the_policies_are_applied_at_the_call() -> None:
    frame = pl.DataFrame(
        {"a": ["x"], "num": [None], "den": [1]}, schema_overrides={"num": pl.Int64}
    )
    with pytest.raises(ValueError, match="is null"):
        iter_ratio_cube(frame, ["a"], "num", "den")


def test_each_cut_is_computed_when_its_block_is_asked_for() -> None:
    with observe() as work:
        blocks = iter_ratio_cube(table(), DIMS, "num", "den")
        assert work.rollup_calls == 0
        for taken, _ in enumerate(blocks, start=1):
            assert work.rollup_calls == taken
    assert work.join_calls == 0


def test_a_block_of_the_pruned_walk_is_released_once_taken() -> None:
    blocks: Any = iter_ratio_cube(table(), DIMS, "num", "den", min_rows=2)
    held = [len(blocks.gi_frame.f_locals["parts"]) for _ in blocks]
    assert held == list(range(14, -1, -1))


def test_max_cells_raises_after_the_blocks_below_it() -> None:
    blocks = iter_ratio_cube(table(), DIMS, "num", "den", max_cells=5)
    assert [next(blocks)["cut"][0], next(blocks)["cut"][0]] == ["a", "b"]
    with pytest.raises(ValueError, match="max_cells=5"):
        next(blocks)


@needs_data
@pytest.mark.parametrize("min_rows", [1, 30])
def test_the_survey_blocks_are_the_survey_cube(min_rows: int) -> None:
    blocks = list(iter_cd_ceb_cube(*SURVEY, max_dims=2, min_rows=min_rows))
    assert len(blocks) == 9 + 36
    assert pl.concat(blocks).equals(cd_ceb_cube(*SURVEY, max_dims=2, min_rows=min_rows))


def test_survey_arguments_raise_at_the_call(tmp_path: Path) -> None:
    with pytest.raises(OSError, match="absent"):
        iter_cd_ceb_cube(tmp_path / "absent.csv", tmp_path / "absent.csv")


# --- writers ------------------------------------------------------------------------------


class Recorder(io.RawIOBase):
    """Unbuffered binary stdout that records each write and takes at most ``limit`` bytes."""

    def __init__(self, limit: int = sys.maxsize) -> None:
        super().__init__()
        self.limit = limit
        self.chunks: list[bytes] = []

    def writable(self) -> bool:
        return True

    def write(self, data: Any, /) -> int:
        self.chunks.append(bytes(data[: self.limit]))
        return len(self.chunks[-1])


def stdout_over(monkeypatch: pytest.MonkeyPatch, stream: Any, **text: Any) -> io.TextIOWrapper[Any]:
    wrapper: io.TextIOWrapper[Any] = io.TextIOWrapper(stream, **text)
    monkeypatch.setattr(sys, "stdout", wrapper)
    return wrapper


def rows(start: int, count: int) -> pl.DataFrame:
    return pl.DataFrame({"x": range(start, start + count)})


@pytest.mark.parametrize("size", [1, 1024, 5000])
def test_small_blocks_are_gathered_and_the_header_written_once(
    monkeypatch: pytest.MonkeyPatch, size: int
) -> None:
    count = 8192 if size != 5000 else 10_000  # 1024 fills the last write exactly
    stream = Recorder()
    stdout_over(monkeypatch, stream)
    _write_cube((rows(start, size) for start in range(0, count, size)), None)
    assert b"".join(stream.chunks).decode() == rows(0, count).write_csv()
    assert len(stream.chunks) == 2


def test_an_unbuffered_stdout_that_takes_part_of_a_write_gets_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = Recorder(limit=3)
    stdout_over(monkeypatch, stream)
    _write_cube(rows(0, 100), None)
    assert b"".join(stream.chunks).decode() == rows(0, 100).write_csv()


def test_stdout_is_utf8_with_lf_whatever_its_text_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    stream = Recorder()
    wrapper = stdout_over(monkeypatch, stream, encoding="ascii", newline="\r\n")
    wrapper.write("before\n")
    _write_cube(pl.DataFrame({"é": ["ü"]}), None)
    assert b"".join(stream.chunks) == "before\r\né\nü\n".encode()


@pytest.mark.parametrize("stage", ["text already written", "a write", "the last flush"])
def test_a_reader_gone_at_any_stage_is_a_quiet_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], stage: str
) -> None:
    gone = [True]

    class Pipe(Recorder):
        def write(self, data: Any, /) -> int:
            if gone:
                raise OSError(errno.EINVAL, "Invalid argument")  # as Windows reports it
            return super().write(data)

    argv = small_argv(tmp_path)
    monkeypatch.setattr(sys, "platform", "win32")
    # Buffered, the small cube reaches the pipe only when it is flushed.
    stdout = stdout_over(monkeypatch, Pipe() if stage == "a write" else io.BufferedWriter(Pipe()))
    if stage == "text already written":
        stdout.write("before\n")
    assert main(argv) == 1
    assert capsys.readouterr().err == ""
    gone.clear()  # so that closing the stream does not fail


def test_a_text_only_stdout_is_still_written(monkeypatch: pytest.MonkeyPatch) -> None:
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    _write_cube(iter([rows(0, 5000), rows(5000, 1)]), None)
    assert out.getvalue() == rows(0, 5001).write_csv()


def test_a_closed_stdout_is_an_error_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = small_argv(tmp_path)
    monkeypatch.setattr(sys, "stdout", None)  # as Python leaves it when the descriptor is closed
    assert main(argv) == 2
    assert capsys.readouterr().err.endswith("stdout is closed\n")


def small_argv(tmp_path: Path) -> list[str]:
    path = write_text(tmp_path / "in.csv", table().write_csv())
    flags = [arg for d in DIMS for arg in ("-d", d)]
    return ["ratio-cube", str(path), *flags, "--numerator", "num", "--denominator", "den"]


def test_stdout_is_written_while_the_cube_is_computed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("child_mortality.cli._WRITE_ROWS", 1)
    argv = small_argv(tmp_path)
    seen: list[int] = []
    with observe() as work:

        class Watcher(Recorder):
            def write(self, data: Any, /) -> int:
                seen.append(work.rollup_calls)
                return super().write(data)

        stdout_over(monkeypatch, Watcher())
        assert main(argv) == 0
    assert seen == list(range(1, 16))


def test_a_run_over_max_cells_keeps_what_stdout_already_has(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("child_mortality.cli._WRITE_ROWS", 1)
    assert main([*small_argv(tmp_path), "--max-cells", "5"]) == 2
    out, err = capsys.readouterr()
    assert out == ratio_cube(table(), DIMS, "num", "den", max_dims=1)[:4].write_csv()
    assert err.startswith("child-mortality: error: stopped at 6 cells")


@pytest.mark.parametrize("name", ["out.csv", "out.parquet"])
def test_a_run_over_max_cells_part_way_through_a_file_leaves_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setattr("child_mortality.cli._WRITE_ROWS", 1)  # blocks are written before the limit
    argv = small_argv(tmp_path)
    assert main([*argv, "--max-cells", "5", "-o", str(tmp_path / name)]) == 2
    assert [path.name for path in tmp_path.iterdir()] == ["in.csv"]


@pytest.mark.parametrize("name", ["out.csv", "out.parquet"])
@pytest.mark.parametrize("min_rows", [1, 10, 65])
def test_a_file_holds_the_whole_cube(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, min_rows: int
) -> None:
    monkeypatch.setattr("child_mortality.cli._WRITE_ROWS", 3)
    out = tmp_path / name
    assert main([*small_argv(tmp_path), "--min-rows", str(min_rows), "-o", str(out)]) == 0
    frame = table().with_columns(pl.col("num", "den").cast(pl.Int64))
    expected = ratio_cube(frame, DIMS, "num", "den", min_rows=min_rows)
    if name.endswith(".csv"):
        assert out.read_bytes() == expected.write_csv().encode()
    else:
        assert pl.read_parquet(out).equals(expected)
        assert pl.read_parquet_schema(out) == expected.schema


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt])
@pytest.mark.parametrize("name", ["out.csv", "out.parquet"])
def test_a_failure_part_way_through_the_blocks_keeps_the_previous_file(
    tmp_path: Path, name: str, error: type[BaseException]
) -> None:
    def blocks() -> Iterator[pl.DataFrame]:
        yield rows(0, 5000)
        raise error("limit passed")

    out = tmp_path / name
    out.write_bytes(b"previous")
    # repeated: a Parquet file created after the clean-up showed up in about one run of ten
    for _ in range(50):
        with pytest.raises(error, match=r"^limit passed$"):
            _write_cube(blocks(), out)
    assert list(tmp_path.iterdir()) == [out]
    assert out.read_bytes() == b"previous"


@pytest.mark.parametrize("name", ["out.csv", "out.parquet"])
def test_a_second_interrupt_in_the_clean_up_still_removes_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """One Ctrl-C raises KeyboardInterrupt from polars and again while that one is handled."""
    remove = Path.unlink
    interrupts = [KeyboardInterrupt()]

    def unlink(self: Path, missing_ok: bool = False) -> None:
        if interrupts:
            raise interrupts.pop()
        remove(self, missing_ok=missing_ok)

    def blocks() -> Iterator[pl.DataFrame]:
        yield rows(0, 5000)
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises(KeyboardInterrupt):
        _write_cube(blocks(), tmp_path / name)
    assert interrupts == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("raised", [[PermissionError], [KeyboardInterrupt, PermissionError]])
def test_a_clean_up_that_fails_does_not_hide_an_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raised: list[type[BaseException]]
) -> None:
    errors = iter(raised)

    def unlink(self: Path, missing_ok: bool = False) -> None:
        raise next(errors)

    def blocks() -> Iterator[pl.DataFrame]:
        yield rows(0, 5000)
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises(KeyboardInterrupt):
        _write_cube(blocks(), tmp_path / "out.csv")
    assert list(errors) == []


def test_the_output_may_be_the_input(tmp_path: Path) -> None:
    argv = small_argv(tmp_path)  # reads in.csv, which must be read in full before it is replaced
    assert main([*argv, "-o", str(tmp_path / "in.csv")]) == 0
    frame = table().with_columns(pl.col("num", "den").cast(pl.Int64))
    expected = ratio_cube(frame, DIMS, "num", "den").write_csv()
    assert (tmp_path / "in.csv").read_bytes() == expected.encode()


@pytest.mark.parametrize("min_rows", [1, 2])
def test_the_summary_is_logged_only_when_every_block_was_taken(
    caplog: pytest.LogCaptureFixture, min_rows: int
) -> None:
    with caplog.at_level("INFO", "child_mortality"):
        blocks: Any = iter_ratio_cube(table(), DIMS, "num", "den", min_rows=min_rows)
        next(blocks)
        blocks.close()
        assert "in total" not in caplog.text
        list(iter_ratio_cube(table(), DIMS, "num", "den", min_rows=min_rows))
    assert caplog.text.count("in total") == 1
