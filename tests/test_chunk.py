"""Tests for src/chunk.py: recursive chunking produces valid JSONL output."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from src.chunk import build_chunk_store

LONG_PARAGRAPH = " ".join(["word"] * 500)

SAMPLE_SECTIONS = [
    {"text": LONG_PARAGRAPH, "source": "doc_a.txt"},
    {"text": "Short section with just enough words to survive cleaning.", "source": "doc_b.txt"},
]


def test_recursive_chunker_produces_jsonl(tmp_path):
    output = tmp_path / "chunks.jsonl"
    build_chunk_store(SAMPLE_SECTIONS, output, strategy="recursive", chunk_size=100, overlap=20)
    assert output.exists()
    lines = [l for l in output.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) > 0
    for line in lines:
        obj = json.loads(line)
        assert "chunk_id" in obj
        assert "text" in obj
        assert "source" in obj


def test_chunk_ids_are_unique(tmp_path):
    output = tmp_path / "chunks.jsonl"
    build_chunk_store(SAMPLE_SECTIONS, output, strategy="recursive", chunk_size=100, overlap=20)
    lines = [json.loads(l) for l in output.read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = [obj["chunk_id"] for obj in lines]
    assert len(ids) == len(set(ids)), "Duplicate chunk_ids found"


def test_long_section_splits_into_multiple_chunks(tmp_path):
    output = tmp_path / "chunks.jsonl"
    sections = [{"text": LONG_PARAGRAPH, "source": "long.txt"}]
    build_chunk_store(sections, output, strategy="recursive", chunk_size=100, overlap=20)
    lines = [l for l in output.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) > 1, "500-word paragraph should produce multiple chunks at chunk_size=100"


def test_chunk_text_non_empty(tmp_path):
    output = tmp_path / "chunks.jsonl"
    build_chunk_store(SAMPLE_SECTIONS, output, strategy="recursive", chunk_size=100, overlap=20)
    lines = [json.loads(l) for l in output.read_text(encoding="utf-8").splitlines() if l.strip()]
    for obj in lines:
        assert obj["text"].strip() != "", "Empty chunk text found"
