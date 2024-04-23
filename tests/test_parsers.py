from pathlib import Path

import pytest

from src.parsers import parse_any, parse_markdown


def test_parse_markdown(tmp_path):
    p = tmp_path / "policy.md"
    p.write_text("# Title\n\nbody text.")
    out = parse_any(p)
    assert "body text" in out.text
    assert out.title == "policy"


def test_parse_unknown_extension(tmp_path):
    p = tmp_path / "policy.xyz"
    p.write_text("nope")
    with pytest.raises(ValueError):
        parse_any(p)


def test_parse_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_any(tmp_path / "nope.md")
