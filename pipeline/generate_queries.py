"""CLI: chunks JSONL → synthetic query-passage pairs JSONL."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.generate_queries import generate_query_dataset


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic queries from corpus chunks.")
    parser.add_argument("--chunks", type=Path, default=Path("./data/chunks/chunks.jsonl"),
                        help="Input chunks JSONL (default: ./data/chunks/chunks.jsonl)")
    parser.add_argument("--output", type=Path, default=Path("./data/queries/pairs.jsonl"),
                        help="Output query-passage pairs JSONL (default: ./data/queries/pairs.jsonl)")
    parser.add_argument("--n-queries", type=int, default=3,
                        help="Queries per chunk (default: 3, max recommended: 5)")
    parser.add_argument("--model", default="claude-sonnet-4-6",
                        help="Anthropic model for query generation (default: claude-sonnet-4-6)")
    args = parser.parse_args()

    if not args.chunks.exists():
        parser.error(f"Chunks file not found: {args.chunks}")

    generate_query_dataset(
        chunks=args.chunks,
        output_path=args.output,
        n_queries_per_chunk=args.n_queries,
        model=args.model,
    )


if __name__ == "__main__":
    main()
