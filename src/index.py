"""Index corpus chunks into Qdrant (dense + sparse vectors) and BM25."""
from pathlib import Path
import hashlib
import json


DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
DENSE_DIM = 1024  # BGE-M3 dense dimension


def setup_qdrant_collection(
    client,
    collection_name: str,
    dense_dim: int = DENSE_DIM,
    recreate: bool = False,
) -> None:
    from qdrant_client.models import (
        VectorParams, SparseVectorParams, Distance,
        SparseIndexParams, HnswConfigDiff,
    )

    existing = {c.name for c in client.get_collections().collections}
    if collection_name in existing:
        if not recreate:
            return
        client.delete_collection(collection_name)

    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            DENSE_VECTOR_NAME: VectorParams(
                size=dense_dim,
                distance=Distance.COSINE,
                hnsw_config=HnswConfigDiff(m=16, ef_construct=200),
            )
        },
        sparse_vectors_config={
            SPARSE_VECTOR_NAME: SparseVectorParams(
                index=SparseIndexParams(on_disk=False)
            )
        },
    )


def index_corpus(
    model_path: str,
    chunks_path: Path,
    client,
    collection_name: str,
    bm25_output_path: Path = None,
    batch_size: int = 64,
) -> int:
    """
    Encode all chunks with BGE-M3 (dense + sparse) and upsert to Qdrant.
    Optionally serializes BM25 index to bm25_output_path.
    Returns number of chunks indexed.
    """
    from FlagEmbedding import BGEM3FlagModel
    from qdrant_client.models import PointStruct, SparseVector
    import numpy as np

    model = BGEM3FlagModel(model_path, use_fp16=True)

    chunks = []
    with open(chunks_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))

    if not chunks:
        raise ValueError(f"No chunks found in {chunks_path}")

    texts = [c["text"] for c in chunks]
    total = 0

    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start:start + batch_size]
        batch_chunks = chunks[start:start + batch_size]

        output = model.encode(
            batch_texts,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )

        points = []
        for i, chunk in enumerate(batch_chunks):
            dense_vec = output["dense_vecs"][i].tolist()
            sparse_weights = output["lexical_weights"][i]
            sparse_indices = [int(k) for k in sparse_weights.keys()]
            sparse_values = [float(v) for v in sparse_weights.values()]

            points.append(PointStruct(
                id=int(hashlib.md5(chunk["chunk_id"].encode()).hexdigest(), 16) % (2**63),
                vector={
                    DENSE_VECTOR_NAME: dense_vec,
                    SPARSE_VECTOR_NAME: SparseVector(
                        indices=sparse_indices,
                        values=sparse_values,
                    ),
                },
                payload={
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                    "source": chunk.get("source", ""),
                },
            ))

        client.upsert(collection_name=collection_name, points=points)
        total += len(points)
        print(f"  Indexed {total}/{len(texts)} chunks")

    if bm25_output_path:
        _build_bm25_index(chunks, bm25_output_path)

    return total


def _build_bm25_index(chunks: list[dict], output_path: Path) -> None:
    import bm25s
    corpus = [c["text"] for c in chunks]
    retriever = bm25s.BM25()
    tokenized = bm25s.tokenize(corpus, show_progress=False)
    retriever.index(tokenized)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    retriever.save(str(output_path))
    meta = [{"chunk_id": c["chunk_id"], "source": c.get("source", "")} for c in chunks]
    with open(str(output_path) + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    print(f"BM25 index saved to {output_path}")
