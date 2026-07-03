"""BEIR-based retrieval evaluation: dense, hybrid (BM25+dense+RRF), and reranked pipelines."""
from pathlib import Path


def evaluate_retriever(
    model_name_or_path: str,
    dataset_path: str,
    split: str = "test",
    batch_size: int = 256,
    k_values: list[int] = None,
) -> dict:
    """Evaluate a dense retriever on a BEIR-format dataset."""
    if k_values is None:
        k_values = [1, 3, 5, 10, 100]

    from beir.datasets.data_loader import GenericDataLoader
    from beir.retrieval.evaluation import EvaluateRetrieval
    from beir.retrieval import models
    from beir.retrieval.search.dense import DenseRetrievalExactSearch as DRES

    corpus, queries, qrels = GenericDataLoader(data_folder=dataset_path).load(split=split)
    beir_model = DRES(models.SentenceBERT(model_name_or_path), batch_size=batch_size)
    retriever = EvaluateRetrieval(beir_model, score_function="cos_sim", k_values=k_values)

    results = retriever.retrieve(corpus, queries)
    ndcg, _map, recall, precision = retriever.evaluate(qrels, results, k_values)
    mrr = retriever.evaluate_custom(qrels, results, k_values, metric="mrr")

    return {"nDCG": ndcg, "MAP": _map, "Recall": recall, "Precision": precision, "MRR": mrr}


def evaluate_hybrid(
    model_path: str,
    dataset_path: str,
    rrf_k: int = 60,
    dense_top_k: int = 100,
    bm25_top_k: int = 100,
    k_values: list[int] = None,
) -> dict:
    """Evaluate hybrid retrieval: BM25 + dense + RRF fusion."""
    if k_values is None:
        k_values = [1, 5, 10, 100]
    import numpy as np
    import faiss
    from rank_bm25 import BM25Okapi
    from FlagEmbedding import FlagModel
    from beir.datasets.data_loader import GenericDataLoader
    from beir.retrieval.evaluation import EvaluateRetrieval

    corpus, queries, qrels = GenericDataLoader(dataset_path).load("test")
    corpus_ids = list(corpus.keys())
    corpus_texts = [corpus[cid]["text"] for cid in corpus_ids]

    # BM25
    tokenized = [t.lower().split() for t in corpus_texts]
    bm25 = BM25Okapi(tokenized)

    # Dense
    model = FlagModel(
        model_path, use_fp16=True,
        query_instruction_for_retrieval="Represent this sentence for searching relevant passages: ",
    )
    doc_embeddings = model.encode(corpus_texts, batch_size=256).astype(np.float32)
    dim = doc_embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(doc_embeddings)

    all_results: dict[str, dict] = {}
    for q_id, query in queries.items():
        # BM25
        bm25_scores = bm25.get_scores(query.lower().split())
        bm25_top_idx = bm25_scores.argsort()[::-1][:bm25_top_k]
        bm25_ranked = {corpus_ids[i]: rank + 1 for rank, i in enumerate(bm25_top_idx)}

        # Dense
        q_emb = model.encode_queries([query]).astype(np.float32)
        _, dense_idx = index.search(q_emb, dense_top_k)
        dense_ranked = {corpus_ids[i]: rank + 1 for rank, i in enumerate(dense_idx[0]) if i >= 0}

        # RRF
        rrf_scores: dict[str, float] = {}
        for doc_id, rank in bm25_ranked.items():
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
        for doc_id, rank in dense_ranked.items():
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)

        all_results[q_id] = dict(sorted(rrf_scores.items(), key=lambda x: -x[1]))

    retriever = EvaluateRetrieval(k_values=k_values)
    ndcg, _map, recall, precision = retriever.evaluate(qrels, all_results, k_values)
    return {"nDCG": ndcg, "Recall": recall, "MAP": _map, "Precision": precision}


def evaluate_with_reranker(
    model_path: str,
    reranker_model_path: str,
    dataset_path: str,
    initial_top_k: int = 50,
    rerank_top_n: int = 10,
    k_values: list[int] = None,
) -> dict:
    """Evaluate dense retrieval + cross-encoder reranking."""
    if k_values is None:
        k_values = [1, 5, 10]
    import numpy as np
    import faiss
    from FlagEmbedding import FlagModel, FlagReranker
    from beir.datasets.data_loader import GenericDataLoader
    from beir.retrieval.evaluation import EvaluateRetrieval

    corpus, queries, qrels = GenericDataLoader(dataset_path).load("test")
    corpus_ids = list(corpus.keys())
    corpus_texts = [corpus[cid]["text"] for cid in corpus_ids]

    model = FlagModel(
        model_path, use_fp16=True,
        query_instruction_for_retrieval="Represent this sentence for searching relevant passages: ",
    )
    reranker = FlagReranker(reranker_model_path, use_fp16=True)

    doc_embeddings = model.encode(corpus_texts, batch_size=256).astype(np.float32)
    dim = doc_embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(doc_embeddings)

    all_results: dict[str, dict] = {}
    for q_id, query in queries.items():
        q_emb = model.encode_queries([query]).astype(np.float32)
        scores_dense, dense_idx = index.search(q_emb, initial_top_k)
        candidates = [(corpus_ids[i], corpus_texts[i]) for i in dense_idx[0] if i >= 0]

        pairs = [[query, text] for _, text in candidates]
        rerank_scores = reranker.compute_score(pairs, normalize=True)
        ranked = sorted(zip([cid for cid, _ in candidates], rerank_scores), key=lambda x: -x[1])
        all_results[q_id] = {cid: float(score) for cid, score in ranked[:rerank_top_n]}

    retriever = EvaluateRetrieval(k_values=k_values)
    ndcg, _map, recall, precision = retriever.evaluate(qrels, all_results, k_values)
    return {"nDCG": ndcg, "Recall": recall}


def run_comparison_experiment(
    dataset_path: str,
    baseline_model: str = "BAAI/bge-m3",
    finetuned_model: str = "./output/bge-m3-finetuned",
    reranker_model: str = "BAAI/bge-reranker-v2-m3",
) -> dict:
    """Run full comparison: baseline → finetuned → hybrid → finetuned+reranked."""
    results: dict[str, dict] = {}

    print("Evaluating baseline BGE-M3...")
    results["baseline"] = evaluate_retriever(baseline_model, dataset_path)

    print("Evaluating fine-tuned BGE-M3...")
    results["finetuned"] = evaluate_retriever(finetuned_model, dataset_path)

    print("Evaluating hybrid (fine-tuned + BM25 + RRF)...")
    results["hybrid"] = evaluate_hybrid(finetuned_model, dataset_path)

    print("Evaluating fine-tuned + reranker...")
    results["reranked"] = evaluate_with_reranker(finetuned_model, reranker_model, dataset_path)

    return results


def print_comparison_table(results: dict) -> None:
    header = f"{'Model':<28} | {'nDCG@10':>8} | {'Recall@10':>9} | {'MRR@10':>8}"
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for name, metrics in results.items():
        ndcg = metrics.get("nDCG", {}).get("NDCG@10", 0.0)
        recall = metrics.get("Recall", {}).get("Recall@10", 0.0)
        mrr = metrics.get("MRR", {}).get("MRR@10", 0.0)
        print(f"{name:<28} | {ndcg:>8.4f} | {recall:>9.4f} | {mrr:>8.4f}")
    print("=" * len(header))
