"""Every ``child-mortality`` command and Python snippet in README.md runs on the bundled data."""

import re
import shlex
import textwrap
from pathlib import Path

import polars as pl
import pytest

from child_mortality.cli import main
from conftest import needs_data

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
PROG = ["uv", "run", "child-mortality"]


def code_blocks(language: str) -> list[str]:
    """Fenced blocks in ``language``, including ones indented under a list item."""
    pattern = rf"^( *)```{language}\n(.*?)^\1```"
    found = re.findall(pattern, README, flags=re.MULTILINE | re.DOTALL)
    return [textwrap.dedent(body) for _, body in found]


def cli_commands() -> list[list[str]]:
    """The README's ``uv run child-mortality ...`` commands, continuation lines joined."""
    commands = []
    for block in code_blocks("sh"):
        for line in block.replace("\\\n", " ").splitlines():
            words = shlex.split(line)
            if words[: len(PROG)] == PROG:
                commands.append(words[len(PROG) :])
    return commands


def test_readme_has_cli_examples() -> None:
    assert {command[0] for command in cli_commands()} == {"cd-ceb", "ratio-cube"}


@needs_data
@pytest.mark.parametrize("argv", cli_commands(), ids=lambda argv: " ".join(argv)[:60])
def test_readme_cli_command_runs(
    argv: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(ROOT)  # the examples use paths relative to the repository root
    argv = list(argv)
    output = argv.index("-o") + 1 if "-o" in argv else None
    if output is not None:
        argv[output] = str(tmp_path / argv[output])  # never write into the checkout
    assert main(argv) == 0
    if output is not None:
        written = Path(argv[output])
        cube = pl.read_parquet(written) if written.suffix == ".parquet" else pl.read_csv(written)
        assert cube.height > 0


@needs_data
@pytest.mark.parametrize("source", code_blocks("python"), ids=lambda s: s.splitlines()[0][:60])
def test_readme_python_snippet_runs(source: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    namespace: dict[str, object] = {}
    exec(compile(source, "README.md", "exec"), namespace)
    assert isinstance(namespace["cube"], pl.DataFrame)
    assert namespace["cube"].height > 0


# PyPI shows the README as the long description, where a relative link leads nowhere.
REPOSITORY = "https://github.com/evonnec/child_mortality/blob/main/"


def prose(text: str = README) -> str:
    """The README without its fenced blocks, where "#" starts a comment and not a heading."""
    return re.sub(r"^( *)```.*?^\1```", "", text, flags=re.MULTILINE | re.DOTALL)


def links(text: str = README) -> list[str]:
    """The target of every link and image: inline, by reference, or in an HTML tag."""
    inline = re.findall(r"\]\(\s*([^)\s]+)", prose(text))
    by_reference = re.findall(r"^ *\[[^\]]+\]:\s*(\S+)", prose(text), flags=re.MULTILINE)
    html = re.findall(r"""<[^>]+\b(?:href|src)\s*=\s*["']([^"']+)""", prose(text))
    return inline + by_reference + html


def anchors() -> set[str]:
    """GitHub's anchor for each heading: lower case, no punctuation, spaces as hyphens."""
    headings = re.findall(r"^#+ +(.+?) *$", prose(), flags=re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}


@pytest.mark.parametrize(
    "text",
    [
        "[a](docs/a.md)",
        '![a](docs/a.md "title")',
        "[a](\n  docs/a.md)",
        "[a][b]\n\n[b]: docs/a.md",
        "[a][b]\n\n[b]:\n  docs/a.md",
        '<a href="docs/a.md">a</a>',
        "<img width='9'\n  src='docs/a.md'>",
    ],
)
def test_every_way_to_write_a_link_is_found(text: str) -> None:
    assert links(text) == ["docs/a.md"]


def test_readme_has_no_relative_file_link() -> None:
    assert [link for link in links() if not link.startswith(("https://", "#"))] == []


def test_readme_links_into_the_repository_name_existing_files() -> None:
    files = [link.removeprefix(REPOSITORY) for link in links() if link.startswith(REPOSITORY)]
    assert files
    assert [name for name in files if not (ROOT / name).is_file()] == []


def test_readme_anchors_match_a_heading() -> None:
    used = {link.removeprefix("#") for link in links() if link.startswith("#")}
    assert used
    assert used - anchors() == set()
