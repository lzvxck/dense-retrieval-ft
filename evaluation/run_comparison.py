"""CLI: run baseline vs fine-tuned vs hybrid vs reranked comparison on a BEIR dataset."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluate import run_comparison_experiment, print_comparison_table


def main():
    parser = argparse.ArgumentParser(
        description="Compare BGE-M3 retrieval variants on a BEIR-format eval dataset."
    )
    parser.add_argument("--eval-data", required=True,
                        help="Path to BEIR-format eval dataset directory")
    parser.add_argument("--finetuned", default="./output/bge-m3-finetuned",
                        help="Path to fine-tuned model (default: ./output/bge-m3-finetuned)")
    parser.add_argument("--baseline", default="BAAI/bge-m3",
                        help="Baseline model name or path (default: BAAI/bge-m3)")
    parser.add_argument("--reranker", default="BAAI/bge-reranker-v2-m3",
                        help="Reranker model name or path")
    parser.add_argument("--results", default="./results/comparison.json",
                        help="Output JSON for results (default: ./results/comparison.json)")
    args = parser.parse_args()

    eval_path = Path(args.eval_data)
    if not eval_path.exists():
        parser.error(f"Eval dataset not found: {eval_path}")

    results = run_comparison_experiment(
        dataset_path=str(eval_path),
        baseline_model=args.baseline,
        finetuned_model=args.finetuned,
        reranker_model=args.reranker,
    )

    print_comparison_table(results)

    out = Path(args.results)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
