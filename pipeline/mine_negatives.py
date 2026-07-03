"""CLI: query pairs + chunks → training JSONL with hard negatives."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.mine_negatives import build_training_dataset


def main():
    parser = argparse.ArgumentParser(
        description="Mine hard negatives and produce FlagEmbedding training JSONL."
    )
    parser.add_argument("--pairs", type=Path, default=Path("./data/queries/pairs.jsonl"),
                        help="Input query-passage pairs JSONL")
    parser.add_argument("--chunks", type=Path, default=Path("./data/chunks/chunks.jsonl"),
                        help="Corpus chunks JSONL (used as negative candidate pool)")
    parser.add_argument("--output", type=Path, default=Path("./data/train/domain.jsonl"),
                        help="Output training JSONL (default: ./data/train/domain.jsonl)")
    parser.add_argument("--model", default="BAAI/bge-m3",
                        help="Embedding model for dense mining (default: BAAI/bge-m3; use local path after fine-tuning)")
    parser.add_argument("--n-bm25", type=int, default=4,
                        help="BM25 negatives per query (default: 4)")
    parser.add_argument("--n-dense", type=int, default=3,
                        help="Dense negatives per query (default: 3)")
    parser.add_argument("--no-ce-filter", action="store_true",
                        help="Skip cross-encoder false-negative filtering (faster, lower quality)")
    args = parser.parse_args()

    for path in [args.pairs, args.chunks]:
        if not path.exists():
            parser.error(f"File not found: {path}")

    build_training_dataset(
        chunks=args.chunks,
        query_pairs=args.pairs,
        output_path=args.output,
        base_model=args.model,
        n_bm25_negatives=args.n_bm25,
        n_dense_negatives=args.n_dense,
        use_ce_filter=not args.no_ce_filter,
    )


if __name__ == "__main__":
    main()
