"""Tests for src/clean.py: clean_text, is_garbage, deduplicate_sections."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from src.clean import clean_text, is_garbage, deduplicate_sections


def test_clean_text_strips_whitespace():
    result = clean_text("  hello   world  ")
    assert result == "hello world"


def test_clean_text_collapses_newlines():
    result = clean_text("line one\n\n\nline two")
    assert "\n\n\n" not in result


def test_clean_text_replaces_ellipsis():
    result = clean_text("Wait… really?")
    assert "…" not in result
    assert "..." in result


def test_is_garbage_short_text():
    assert is_garbage("Too short") is True


def test_is_garbage_valid_sentence():
    text = "The quick brown fox jumps over the lazy dog several times in a row."
    assert is_garbage(text) is False


def test_is_garbage_low_alpha_ratio():
    text = "12345 67890 !@#$% !@#$% !@#$% !@#$% !@#$% !@#$% !@#$% !@#$%"
    assert is_garbage(text) is True


def test_is_garbage_exactly_10_words():
    text = "one two three four five six seven eight nine ten"
    assert is_garbage(text) is False


def test_deduplicate_sections_removes_exact_duplicates():
    sections = [
        {"text": "Hello world, this is a test section.", "source": "a"},
        {"text": "Hello world, this is a test section.", "source": "b"},
        {"text": "Completely different content here in this document.", "source": "c"},
    ]
    result = deduplicate_sections(sections)
    assert len(result) == 2


def test_deduplicate_sections_preserves_order():
    sections = [
        {"text": "First unique section in the document.", "source": "a"},
        {"text": "Second unique section in the document.", "source": "b"},
    ]
    result = deduplicate_sections(sections)
    assert result[0]["source"] == "a"
    assert result[1]["source"] == "b"


def test_deduplicate_sections_empty_input():
    assert deduplicate_sections([]) == []
