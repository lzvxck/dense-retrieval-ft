"""Tests for scripts/mix_and_split.py: ratio, counts, reproducibility."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).parent.parent / "scripts"
PYTHON = sys.executable


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _make_row(i: int) -> dict:
    return {
        "query": f"Query number {i}",
        "pos": [f"Positive passage {i}"],
        "neg": [f"Negative passage {i}a", f"Negative passage {i}b"],
    }


def test_mix_and_split_produces_train_and_val(tmp_path):
    domain = tmp_path / "domain.jsonl"
    general = tmp_path / "general.jsonl"
    out_train = tmp_path / "train.jsonl"
    out_val = tmp_path / "val.jsonl"

    _write_jsonl(domain, [_make_row(i) for i in range(100)])
    _write_jsonl(general, [_make_row(i + 1000) for i in range(50)])

    result = subprocess.run([
        PYTHON, str(SCRIPTS_DIR / "mix_and_split.py"),
        "--domain", str(domain),
        "--general", str(general),
        "--output-train", str(out_train),
        "--output-val", str(out_val),
        "--val-ratio", "0.05",
        "--general-ratio", "0.15",
        "--seed", "42",
    ], capture_output=True, text=True)

    assert result.returncode == 0, f"mix_and_split failed:\n{result.stderr}"
    assert out_train.exists()
    assert out_val.exists()


def test_mix_and_split_val_ratio(tmp_path):
    domain = tmp_path / "domain.jsonl"
    general = tmp_path / "general.jsonl"
    out_train = tmp_path / "train.jsonl"
    out_val = tmp_path / "val.jsonl"

    n_domain = 200
    _write_jsonl(domain, [_make_row(i) for i in range(n_domain)])
    _write_jsonl(general, [_make_row(i + 2000) for i in range(100)])

    subprocess.run([
        PYTHON, str(SCRIPTS_DIR / "mix_and_split.py"),
        "--domain", str(domain),
        "--general", str(general),
        "--output-train", str(out_train),
        "--output-val", str(out_val),
        "--val-ratio", "0.05",
        "--general-ratio", "0.15",
        "--seed", "42",
    ], capture_output=True, check=True)

    train_rows = _load_jsonl(out_train)
    val_rows = _load_jsonl(out_val)
    total = len(train_rows) + len(val_rows)
    val_fraction = len(val_rows) / total
    assert 0.03 <= val_fraction <= 0.08, f"val fraction {val_fraction:.3f} outside [0.03, 0.08]"


def test_mix_and_split_reproducible(tmp_path):
    domain = tmp_path / "domain.jsonl"
    general = tmp_path / "general.jsonl"
    _write_jsonl(domain, [_make_row(i) for i in range(100)])
    _write_jsonl(general, [_make_row(i + 1000) for i in range(50)])

    def run(train_out, val_out):
        subprocess.run([
            PYTHON, str(SCRIPTS_DIR / "mix_and_split.py"),
            "--domain", str(domain),
            "--general", str(general),
            "--output-train", str(train_out),
            "--output-val", str(val_out),
            "--val-ratio", "0.05",
            "--general-ratio", "0.15",
            "--seed", "42",
        ], capture_output=True, check=True)

    run(tmp_path / "train1.jsonl", tmp_path / "val1.jsonl")
    run(tmp_path / "train2.jsonl", tmp_path / "val2.jsonl")

    train1 = [r["query"] for r in _load_jsonl(tmp_path / "train1.jsonl")]
    train2 = [r["query"] for r in _load_jsonl(tmp_path / "train2.jsonl")]
    assert train1 == train2, "seed=42 should produce identical output across runs"


def test_mix_and_split_all_rows_valid(tmp_path):
    domain = tmp_path / "domain.jsonl"
    general = tmp_path / "general.jsonl"
    out_train = tmp_path / "train.jsonl"
    out_val = tmp_path / "val.jsonl"

    _write_jsonl(domain, [_make_row(i) for i in range(50)])
    _write_jsonl(general, [_make_row(i + 500) for i in range(20)])

    subprocess.run([
        PYTHON, str(SCRIPTS_DIR / "mix_and_split.py"),
        "--domain", str(domain),
        "--general", str(general),
        "--output-train", str(out_train),
        "--output-val", str(out_val),
        "--seed", "42",
    ], capture_output=True, check=True)

    for path in [out_train, out_val]:
        for row in _load_jsonl(path):
            assert "query" in row and isinstance(row["query"], str)
            assert "pos" in row and len(row["pos"]) >= 1
            assert "neg" in row and len(row["neg"]) >= 1
