"""The answer parser is pinned to the code the committed result files were last replayed with.

Every committed summary and row of the text lanes is a reading of cached replies by
benchmaxxing/extract.py. The check that the two still agree is the keyless replay of each arm, and for
MedQA and MedMCQA that replay needs a manifest that is not in the repository, so without it those tests
skip and a parser change looks green. That happened: the refusal check moved behind the declaration
check, 113 committed replies were read differently, and the suite of that change alone passed wherever
the manifests were missing while twelve replay tests failed wherever they were present.

A comparison of the parser with the committed rows cannot be made without the manifests: a cache keys
each reply on a hash of its prompt, and neither the cache nor the rows hold the options the parser needs.
What can be checked anywhere is that the parser's code has not changed since the result files were last
replayed. This test does that. It fails on any change to the code of benchmaxxing/extract.py (comments,
docstrings and layout do not count) and passes again only when the pin is updated, which is the last
step of the procedure in the failure message, not a way round it.
"""
import ast
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARSER = ROOT / "benchmaxxing" / "extract.py"
PIN = Path(__file__).parent / "fixtures" / "parser_pin.json"

PROCEDURE = """
benchmaxxing/extract.py no longer has the code the committed result files were last replayed with.

A changed parser can read committed replies differently, and then the committed summaries and rows are
stale. The check is the keyless replay, and most of it skips without the manifests, so do this before
the change is merged:

  1. Rebuild the MedQA and MedMCQA manifests (CONTRIBUTING.md, section 11).
  2. Run the suite with both present and check that no skip reason names a manifest:
       python -m pytest -q -rs
  3. If a replay test fails, the parser now reads that arm's cache differently: re-score the arm from
     its cache with no key and list what moved. docs/PARSER_FIX_AUDIT.md is the worked example. The
     parser change and the re-scored files are merged together.
  4. Record the parser the result files now agree with:
       BENCHMAXXING_UPDATE_PARSER_PIN=1 python -m pytest tests/test_parser_pin.py
"""


def _canonical(node):
    """The syntax tree as nested tuples: no positions, no comments, no layout, and no field that is
    empty, so the result is the same on every supported Python version."""
    if isinstance(node, ast.AST):
        fields = ((name, getattr(node, name, None)) for name in node._fields)
        return (type(node).__name__, tuple((name, _canonical(value)) for name, value in fields if value not in (None, [])))
    if isinstance(node, list):
        return tuple(_canonical(item) for item in node)
    return repr(node)


def _without_docstrings(tree):
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and body
                and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            node.body = body[1:] or [ast.Pass()]
    return tree


def fingerprint(source: str) -> str:
    """sha256 of the code in ``source``, blind to comments, docstrings and layout."""
    return hashlib.sha256(repr(_canonical(_without_docstrings(ast.parse(source)))).encode()).hexdigest()


def test_the_parser_is_the_one_the_committed_results_were_replayed_with():
    now = fingerprint(PARSER.read_text())
    if os.environ.get("BENCHMAXXING_UPDATE_PARSER_PIN") == "1":
        PIN.write_text(json.dumps({
            "file": "benchmaxxing/extract.py",
            "sha256": now,
            "what": ("sha256 of the code of the answer parser (comments, docstrings and layout excluded) that the "
                     "committed result files were last replayed with; tests/test_parser_pin.py says when to update it"),
        }, indent=2) + "\n")
    assert json.loads(PIN.read_text())["sha256"] == now, PROCEDURE


def test_the_pin_sees_code_and_nothing_else():
    code = 'import re\n\ndef read(text):\n    """Docstring."""\n    return re.search(r"answer is ([A-E])", text)\n'
    same = ('import re\n\n\n# a comment\ndef read(text):\n    """Another docstring."""\n\n'
            '    return re.search(\n        r"answer is ([A-E])",  # trailing comment\n        text,\n    )\n')
    assert fingerprint(code) == fingerprint(same)
    assert fingerprint(code) != fingerprint(code.replace("[A-E]", "[A-D]")), "a changed pattern is a changed parser"
    assert fingerprint(code) != fingerprint(code.replace("re.search", "re.match"))
    assert fingerprint(code) != fingerprint(code + "\ndef also(text):\n    return text\n"), "new code counts too"
