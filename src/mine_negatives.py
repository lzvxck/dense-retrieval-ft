"""Hard negative mining: BM25, Dense (FAISS), CrossEncoder filter, and dataset builder."""
# torch/FlagEmbedding must load their DLLs before faiss on Windows — keep this import first.
from FlagEmbedding import BGEM3FlagModel  # noqa: F401
import json
import numpy as np
from pathlib import Path


class BM25NegativeMiner:
    def __init__(self, corpus_chunks: list[dict]):
        import bm25s
        self._bm25s = bm25s
        self.chunks = corpus_chunks
        self.chunk_ids = [c["chunk_id"] for c in corpus_chunks]
        corpus_texts = [c["text"] for c in corpus_chunks]
        tokenized = bm25s.tokenize(corpus_texts, stopwords="en")
        self.retriever = bm25s.BM25()
        self.retriever.index(tokenized)

    def mine(self, query: str, positive_id: str, top_k: int = 30, n_negatives: int = 7) -> list[str]:
        tokenized_query = self._bm25s.tokenize([query], stopwords="en")
        results, _ = self.retriever.retrieve(tokenized_query, k=min(top_k, len(self.chunks)))
        negatives = []
        for idx in results[0]:
            if self.chunk_ids[idx] != positive_id:
                negatives.append(self.chunks[idx]["text"])
                if len(negatives) >= n_negatives:
                    break
        return negatives


class DenseNegativeMiner:
    def __init__(self, corpus_chunks: list[dict], model_name: str = "BAAI/bge-m3", batch_size: int = 128):
        from FlagEmbedding import BGEM3FlagModel
        import faiss
        self.chunks = corpus_chunks
        self.chunk_ids = [c["chunk_id"] for c in corpus_chunks]
        self.model = BGEM3FlagModel(model_name, use_fp16=True)
        texts = [c["text"] for c in corpus_chunks]
        print(f"Encoding {len(corpus_chunks)} chunks for dense mining...")
        embeddings = self.model.encode(
            texts, batch_size=batch_size, return_dense=True,
        )["dense_vecs"].astype(np.float32)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        print("FAISS index built.")

    def mine(self, query: str, positive_id: str, top_k: int = 50, n_negatives: int = 7) -> list[str]:
        q_emb = self.model.encode_queries([query])["dense_vecs"].astype(np.float32)
        _, indices = self.index.search(q_emb, top_k)
        negatives = []
        for idx in indices[0]:
            if idx < 0:
                continue
            if self.chunk_ids[idx] != positive_id:
                negatives.append(self.chunks[idx]["text"])
                if len(negatives) >= n_negatives:
                    break
        return negatives


class CrossEncoderFilter:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        from FlagEmbedding import FlagReranker
        self.reranker = FlagReranker(model_name, use_fp16=True)

    def filter_candidates(
        self,
        query: str,
        candidates: list[str],
        positive_text: str,
        false_negative_threshold: float = 0.8,
        too_easy_threshold: float = 0.1,
    ) -> list[str]:
        if not candidates:
            return []
        pairs = [[query, c] for c in candidates]
        scores = self.reranker.compute_score(pairs, normalize=True)
        pos_score = self.reranker.compute_score([[query, positive_text]], normalize=True)
        if isinstance(pos_score, list):
            pos_score = pos_score[0]

        filtered = []
        for candidate, score in zip(candidates, scores):
            if score >= false_negative_threshold * pos_score:
                continue
            if score < too_easy_threshold:
                continue
            filtered.append((candidate, float(score)))

        filtered.sort(key=lambda x: x[1], reverse=True)
        return [c for c, _ in filtered]


def calibrate_negative_difficulty(
    query: str, negative: str, positive: str, encoder
) -> dict:
    embeddings = encoder.encode([query, negative, positive], normalize_embeddings=True)
    q_emb, n_emb, p_emb = embeddings
    sim_q_neg = float(np.dot(q_emb, n_emb))
    sim_q_pos = float(np.dot(q_emb, p_emb))
    sim_neg_pos = float(np.dot(n_emb, p_emb))
    return {
        "sim_query_negative": sim_q_neg,
        "sim_query_positive": sim_q_pos,
        "sim_negative_positive": sim_neg_pos,
        "difficulty": sim_q_neg / (sim_q_pos + 1e-8),
        "is_false_negative": sim_q_neg > 0.85 or sim_neg_pos > 0.90,
        "is_too_easy": sim_q_neg < 0.30,
    }


def build_training_dataset(
    chunks: list[dict] | Path,
    query_pairs: list[dict] | Path,
    output_path: Path,
    base_model: str = "BAAI/bge-m3",
    n_bm25_negatives: int = 4,
    n_dense_negatives: int = 3,
    use_ce_filter: bool = True,
) -> None:
    """Mine hard negatives and write FlagEmbedding JSONL."""
    if isinstance(chunks, Path):
        with open(chunks, encoding="utf-8") as f:
            chunks = [json.loads(line) for line in f if line.strip()]
    if isinstance(query_pairs, Path):
        with open(query_pairs, encoding="utf-8") as f:
            query_pairs = [json.loads(line) for line in f if line.strip()]

    bm25_miner = BM25NegativeMiner(chunks)
    dense_miner = DenseNegativeMiner(chunks, model_name=base_model)
    ce_filter = CrossEncoderFilter() if use_ce_filter else None

    records = []
    for i, pair in enumerate(query_pairs):
        query = pair["query"]
        positive = pair["positive"]
        positive_id = pair["positive_id"]

        bm25_negs = bm25_miner.mine(query, positive_id, n_negatives=n_bm25_negatives * 2)
        dense_negs = dense_miner.mine(query, positive_id, n_negatives=n_dense_negatives * 2)
        # Deduplicate while preserving order
        seen: set[str] = set()
        all_candidates = []
        for neg in bm25_negs + dense_negs:
            if neg not in seen:
                seen.add(neg)
                all_candidates.append(neg)

        if ce_filter:
            all_candidates = ce_filter.filter_candidates(
                query=query, candidates=all_candidates, positive_text=positive
            )

        final_negatives = all_candidates[: n_bm25_negatives + n_dense_negatives]
        if not final_negatives:
            continue

        records.append({"query": query, "pos": [positive], "neg": final_negatives})

        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(query_pairs)} pairs mined")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Built {len(records)} training records → {output_path}")
