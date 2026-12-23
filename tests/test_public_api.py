"""The public contract: ``child_mortality.__all__``, as the modules and the documents state it."""

import ast
import re
from pathlib import Path

import child_mortality
from child_mortality import cli, cube, survey
from conftest import DATA_DIR
from test_readme import code_blocks

ROOT = Path(__file__).resolve().parent.parent
RELEASING = (ROOT / "docs" / "RELEASING.md").read_text(encoding="utf-8")


def test_the_modules_export_the_public_names() -> None:
    exported = ["__version__", *cube.__all__, *survey.__all__]
    assert sorted(exported) == sorted(child_mortality.__all__)
    for module in (cube, survey):
        for name in module.__all__:
            assert getattr(child_mortality, name) is getattr(module, name)
    assert cli.__all__ == ["main"]


def test_releasing_lists_exactly_the_public_names() -> None:
    listed = re.search(r"imported from `child_mortality`:\n(.*?)\.\n", RELEASING, flags=re.DOTALL)
    assert listed is not None
    assert sorted(re.findall(r"`(\w+)`", listed[1])) == sorted(child_mortality.__all__)


def test_the_loggers_have_the_names_releasing_promises() -> None:
    promised = re.search(r"the logger names (.*?),", RELEASING)
    assert promised is not None
    names = re.findall(r"`([\w.]+)`", promised[1])
    assert names == [cube.logger.name, survey.logger.name]


def test_readme_snippets_import_only_public_names() -> None:
    imports = [
        node
        for source in code_blocks("python")
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("child_mortality")
    ]
    assert imports
    for node in imports:
        assert node.module == "child_mortality"
        assert {alias.name for alias in node.names} <= set(child_mortality.__all__)


def test_public_docstrings_do_not_lean_on_an_internal_name() -> None:
    internal = {*vars(cube), *vars(survey)} - set(child_mortality.__all__)
    for name in child_mortality.__all__:
        function = getattr(child_mortality, name)
        if callable(function):
            assert internal.isdisjoint(re.findall(r"``(\w+)", function.__doc__ or "")), name


def test_only_an_sdist_lacks_the_survey_files() -> None:
    """Without data/ the tests that need it are skipped; in a checkout that must not pass."""
    assert DATA_DIR.is_dir() or (ROOT / "PKG-INFO").is_file()
