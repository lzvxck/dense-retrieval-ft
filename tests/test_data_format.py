"""Tests for FlagEmbedding JSONL format validity and BEIR directory structure."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest


# FlagEmbedding JSONL format: {"query": str, "pos": [str], "neg": [str, ...]}

def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


VALID_ROWS = [
    {"query": "What is BGE-M3?", "pos": ["BGE-M3 is an embedding model."], "neg": ["Unrelated text A.", "Unrelated text B."]},
    {"query": "How does RRF work?", "pos": ["RRF fuses ranked lists."], "neg": ["Not about RRF at all.", "Something else entirely."]},
]

INVALID_ROWS_MISSING_POS = [{"query": "q?", "neg": ["n1"]}]
INVALID_ROWS_EMPTY_NEG = [{"query": "q?", "pos": ["p1"], "neg": []}]
INVALID_ROWS_MISSING_QUERY = [{"pos": ["p1"], "neg": ["n1"]}]


def _validate_row(row: dict) -> bool:
    return (
        isinstance(row.get("query"), str) and len(row["query"]) > 0
        and isinstance(row.get("pos"), list) and len(row["pos"]) >= 1
        and isinstance(row.get("neg"), list) and len(row["neg"]) >= 1
        and all(isinstance(t, str) and len(t) > 0 for t in row["pos"])
        and all(isinstance(t, str) and len(t) > 0 for t in row["neg"])
    )


def test_valid_rows_pass_validation():
    for row in VALID_ROWS:
        assert _validate_row(row)


def test_missing_pos_fails():
    for row in INVALID_ROWS_MISSING_POS:
        assert not _validate_row(row)


def test_empty_neg_fails():
    for row in INVALID_ROWS_EMPTY_NEG:
        assert not _validate_row(row)


def test_missing_query_fails():
    for row in INVALID_ROWS_MISSING_QUERY:
        assert not _validate_row(row)


def test_valid_jsonl_round_trips(tmp_path):
    path = tmp_path / "train.jsonl"
    _write_jsonl(path, VALID_ROWS)
    loaded = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert loaded == VALID_ROWS


def test_beir_directory_structure(tmp_path):
    """BEIR format requires corpus.jsonl, queries.jsonl, and qrels/test.tsv."""
    corpus_path = tmp_path / "corpus.jsonl"
    queries_path = tmp_path / "queries.jsonl"
    qrels_dir = tmp_path / "qrels"
    qrels_dir.mkdir()
    qrels_path = qrels_dir / "test.tsv"

    _write_jsonl(corpus_path, [{"_id": "c1", "text": "Some corpus text.", "title": ""}])
    _write_jsonl(queries_path, [{"_id": "q1", "text": "Some query."}])
    with open(qrels_path, "w") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        f.write("q1\tc1\t1\n")

    assert corpus_path.exists()
    assert queries_path.exists()
    assert qrels_path.exists()

    # Validate header
    header = qrels_path.read_text().splitlines()[0]
    assert header == "query-id\tcorpus-id\tscore"

    # Validate corpus entry
    corpus_row = json.loads(corpus_path.read_text().splitlines()[0])
    assert "_id" in corpus_row and "text" in corpus_row
