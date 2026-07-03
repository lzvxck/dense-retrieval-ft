"""Convert domain holdout query pairs to BEIR evaluation format."""
import json
import random
from pathlib import Path


def build_domain_eval_dataset(
    chunks: list[dict] | Path,
    query_pairs: list[dict] | Path,
    output_dir: Path,
    eval_split: float = 0.1,
    seed: int = 42,
) -> dict:
    """
    Hold out eval_split fraction of query_pairs for evaluation.
    Writes BEIR-format corpus.jsonl, queries.jsonl, and qrels/test.tsv.
    Returns dict with 'eval_pairs' and 'train_pairs'.
    """
    if isinstance(chunks, Path):
        with open(chunks, encoding="utf-8") as f:
            chunks = [json.loads(line) for line in f if line.strip()]
    if isinstance(query_pairs, Path):
        with open(query_pairs, encoding="utf-8") as f:
            query_pairs = [json.loads(line) for line in f if line.strip()]

    rng = random.Random(seed)
    shuffled = list(query_pairs)
    rng.shuffle(shuffled)

    n_eval = max(1, min(int(len(shuffled) * eval_split), len(shuffled) // 2))
    eval_pairs = shuffled[:n_eval]
    train_pairs = shuffled[n_eval:]

    corpus = {c["chunk_id"]: {"title": "", "text": c["text"]} for c in chunks}

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "qrels").mkdir(parents=True, exist_ok=True)

    with open(output_dir / "corpus.jsonl", "w", encoding="utf-8") as f:
        for doc_id, doc in corpus.items():
            f.write(json.dumps({"_id": doc_id, **doc}, ensure_ascii=False) + "\n")

    with open(output_dir / "queries.jsonl", "w", encoding="utf-8") as f:
        for i, pair in enumerate(eval_pairs):
            f.write(json.dumps({"_id": str(i), "text": pair["query"]}, ensure_ascii=False) + "\n")

    with open(output_dir / "qrels" / "test.tsv", "w", encoding="utf-8") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        for i, pair in enumerate(eval_pairs):
            f.write(f"{i}\t{pair['positive_id']}\t1\n")

    print(
        f"Built BEIR eval dataset: {len(corpus)} corpus docs, "
        f"{len(eval_pairs)} eval queries → {output_dir}"
    )
    print(f"Remaining training pairs: {len(train_pairs)}")
    return {"eval_pairs": eval_pairs, "train_pairs": train_pairs}
