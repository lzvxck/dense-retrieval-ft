"""
Hybrid RAG retriever: BGE-M3 Dense (Qdrant) + BGE-M3 Sparse/Lexical (Qdrant) + RRF fusion
+ BGE Reranker v2-m3.

Both retrieval legs use BGE-M3's own representations stored in Qdrant named vectors:
  - "dense": 1024-dim CLS embedding (cosine similarity)
  - "sparse": learned lexical weights (sparse dot product)

Usage:
    retriever = RAGRetriever(
        embedding_model="./output/bge-m3-finetuned",
        reranker_model="BAAI/bge-reranker-v2-m3",
        qdrant_url="http://localhost:6333",
        collection_name="my_corpus",
    )
    results = retriever.retrieve("What is BGE-M3?", top_k_rerank=5)
"""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RetrievalResult:
    chunk_id: str
    text: str
    source: str
    score: float
    retrieval_method: str = "hybrid+rerank"


class RAGRetriever:
    def __init__(
        self,
        embedding_model: str = "BAAI/bge-m3",
        reranker_model: str = "BAAI/bge-reranker-v2-m3",
        qdrant_url: str = "http://localhost:6333",
        collection_name: str = "corpus",
        rrf_k: int = 60,
    ):
        from FlagEmbedding import BGEM3FlagModel, FlagReranker
        from qdrant_client import QdrantClient

        self.model = BGEM3FlagModel(embedding_model, use_fp16=True)
        self.reranker = FlagReranker(reranker_model, use_fp16=True)
        self.client = QdrantClient(url=qdrant_url)
        self.collection_name = collection_name
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        top_k_initial: int = 50,
        top_k_rerank: int = 10,
        use_hybrid: bool = True,
        use_reranker: bool = True,
    ) -> list[RetrievalResult]:
        encoded = self.model.encode(
            [query],
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        dense_vec = encoded["dense_vecs"][0].tolist()
        sparse_weights = encoded["lexical_weights"][0]

        if use_hybrid:
            candidates = self._hybrid_search(dense_vec, sparse_weights, top_k_initial)
        else:
            candidates = self._dense_search(dense_vec, top_k_initial)

        if use_reranker and candidates:
            candidates = self._rerank(query, candidates, top_k_rerank)

        return candidates[:top_k_rerank]

    def _dense_search(self, dense_vec: list[float], top_k: int) -> list[RetrievalResult]:
        from qdrant_client.models import NamedVector

        hits = self.client.search(
            collection_name=self.collection_name,
            query_vector=NamedVector(name="dense", vector=dense_vec),
            limit=top_k,
            with_payload=True,
        )
        return [
            RetrievalResult(
                chunk_id=h.payload.get("chunk_id", str(h.id)),
                text=h.payload.get("text", ""),
                source=h.payload.get("source", ""),
                score=h.score,
                retrieval_method="dense",
            )
            for h in hits
        ]

    def _hybrid_search(
        self,
        dense_vec: list[float],
        sparse_weights: dict,
        top_k: int,
    ) -> list[RetrievalResult]:
        from qdrant_client.models import NamedVector, NamedSparseVector, SparseVector

        # Dense leg
        dense_hits = self.client.search(
            collection_name=self.collection_name,
            query_vector=NamedVector(name="dense", vector=dense_vec),
            limit=top_k,
            with_payload=True,
        )
        dense_ranked = {
            h.payload.get("chunk_id", str(h.id)): (rank + 1, h.payload)
            for rank, h in enumerate(dense_hits)
        }

        # Sparse leg (BGE-M3 lexical weights)
        sparse_hits = self.client.search(
            collection_name=self.collection_name,
            query_vector=NamedSparseVector(
                name="sparse",
                vector=SparseVector(
                    indices=[int(k) for k in sparse_weights.keys()],
                    values=[float(v) for v in sparse_weights.values()],
                ),
            ),
            limit=top_k,
            with_payload=True,
        )
        sparse_ranked = {
            h.payload.get("chunk_id", str(h.id)): (rank + 1, h.payload)
            for rank, h in enumerate(sparse_hits)
        }

        # RRF fusion
        all_ids = set(dense_ranked.keys()) | set(sparse_ranked.keys())
        rrf_scores: dict[str, float] = {}
        payloads: dict[str, dict] = {}
        for chunk_id in all_ids:
            score = 0.0
            if chunk_id in dense_ranked:
                rank, payload = dense_ranked[chunk_id]
                score += 1.0 / (self.rrf_k + rank)
                payloads[chunk_id] = payload
            if chunk_id in sparse_ranked:
                rank, payload = sparse_ranked[chunk_id]
                score += 1.0 / (self.rrf_k + rank)
                payloads.setdefault(chunk_id, payload)
            rrf_scores[chunk_id] = score

        sorted_ids = sorted(rrf_scores.keys(), key=lambda x: -rrf_scores[x])
        return [
            RetrievalResult(
                chunk_id=cid,
                text=payloads[cid].get("text", ""),
                source=payloads[cid].get("source", ""),
                score=rrf_scores[cid],
                retrieval_method="hybrid_rrf",
            )
            for cid in sorted_ids[:top_k]
        ]

    def _rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_n: int,
    ) -> list[RetrievalResult]:
        pairs = [[query, c.text] for c in candidates]
        scores = self.reranker.compute_score(pairs, normalize=True)
        reranked = sorted(zip(candidates, scores), key=lambda x: -x[1])
        results = []
        for c, score in reranked[:top_n]:
            c.score = float(score)
            c.retrieval_method = c.retrieval_method + "+rerank"
            results.append(c)
        return results
