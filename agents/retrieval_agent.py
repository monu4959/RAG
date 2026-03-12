# agents/retrieval_agent.py

from pathlib import Path
from loguru import logger

import sys
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import (
    MAX_RETRIEVAL_CHUNKS,
    DATA_PROCESSED_DIR,
    EMBEDDING_MODEL,
    CHROMA_PERSIST_DIR,
    COLLECTION_NAME
)


class RetrievalAgent:
    """
    Wraps the hybrid search system (ChromaDB + BM25 + RRF)
    and exposes a clean retrieve() method for the orchestrator.

    This agent answers the question:
    "Which chunks from our SEC filings are most relevant
    to this user question?"
    """

    def __init__(self):
        self._load_embedding_model()
        self._load_vector_store()
        self._load_bm25()

    # ----------------------------------------------------------------
    # Load embedding model
    # ----------------------------------------------------------------
    def _load_embedding_model(self):
        from sentence_transformers import SentenceTransformer

        logger.info("RetrievalAgent: loading embedding model...")
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        logger.success("RetrievalAgent: embedding model ready")

    # ----------------------------------------------------------------
    # Load ChromaDB
    # ----------------------------------------------------------------
    def _load_vector_store(self):
        import chromadb

        logger.info("RetrievalAgent: loading ChromaDB...")
        self.chroma_client = chromadb.PersistentClient(
            path=str(CHROMA_PERSIST_DIR)
        )
        self.collection = self.chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
        count = self.collection.count()
        logger.success(f"RetrievalAgent: ChromaDB ready — {count} chunks")

    # ----------------------------------------------------------------
    # Load BM25 index
    # ----------------------------------------------------------------
    def _load_bm25(self):
        import pickle

        bm25_path = Path(DATA_PROCESSED_DIR) / "bm25_index.pkl"
        docs_path = Path(DATA_PROCESSED_DIR) / "bm25_docs.pkl"

        if not bm25_path.exists():
            logger.error("BM25 index not found — run embedder.py first")
            self.bm25 = None
            self.bm25_documents = None
            return

        logger.info("RetrievalAgent: loading BM25 index...")
        with open(bm25_path, "rb") as f:
            self.bm25 = pickle.load(f)
        with open(docs_path, "rb") as f:
            self.bm25_documents = pickle.load(f)

        logger.success(
            f"RetrievalAgent: BM25 ready — "
            f"{len(self.bm25_documents)} documents"
        )

    # ----------------------------------------------------------------
    # Dense search
    # ----------------------------------------------------------------
    def _dense_search(self, query: str, n: int = 20) -> list[dict]:
        query_embedding = self.model.encode(query).tolist()

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n,
            include=["documents", "metadatas", "distances"]
        )

        formatted = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            formatted.append({
                "text": doc,
                "metadata": meta,
                "score": 1 - dist,
                "retrieval_type": "dense"
            })

        return formatted

    # ----------------------------------------------------------------
    # Sparse search
    # ----------------------------------------------------------------
    def _sparse_search(self, query: str, n: int = 20) -> list[dict]:
        if self.bm25 is None:
            return []

        import numpy as np

        query_tokens = query.lower().split()
        scores = self.bm25.get_scores(query_tokens)
        top_indices = np.argsort(scores)[::-1][:n]

        formatted = []
        for idx in top_indices:
            if scores[idx] > 0:
                doc = self.bm25_documents[idx]
                formatted.append({
                    "text": doc["text"],
                    "metadata": doc["metadata"],
                    "score": float(scores[idx]),
                    "retrieval_type": "sparse"
                })

        return formatted

    # ----------------------------------------------------------------
    # Hybrid search with RRF
    # ----------------------------------------------------------------
    def _hybrid_search(self, query: str, n: int, k: int = 60) -> list[dict]:
        dense_results = self._dense_search(query, n=20)
        sparse_results = self._sparse_search(query, n=20)

        rrf_scores = {}
        chunk_data = {}

        for rank, result in enumerate(dense_results):
            chunk_id = (
                result["metadata"]["source"] +
                f"_chunk{result['metadata']['chunk_index']}"
            )
            rrf_scores[chunk_id] = (
                rrf_scores.get(chunk_id, 0) + 1 / (k + rank + 1)
            )
            chunk_data[chunk_id] = result

        for rank, result in enumerate(sparse_results):
            chunk_id = (
                result["metadata"]["source"] +
                f"_chunk{result['metadata']['chunk_index']}"
            )
            rrf_scores[chunk_id] = (
                rrf_scores.get(chunk_id, 0) + 1 / (k + rank + 1)
            )
            if chunk_id not in chunk_data:
                chunk_data[chunk_id] = result

        sorted_chunks = sorted(
            rrf_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        final = []
        for chunk_id, rrf_score in sorted_chunks[:n]:
            result = chunk_data[chunk_id].copy()
            result["rrf_score"] = rrf_score
            result["retrieval_type"] = "hybrid"
            final.append(result)

        return final

    # ----------------------------------------------------------------
    # Optional: filter by ticker
    # ----------------------------------------------------------------
    def _filter_by_ticker(
        self, results: list[dict], ticker: str
    ) -> list[dict]:
        """
        If the question is clearly about one company,
        filter results to only that company's filings.
        """
        filtered = [
            r for r in results
            if r["metadata"]["ticker"].upper() == ticker.upper()
        ]
        # Fall back to all results if filter is too aggressive
        return filtered if len(filtered) >= 2 else results

    # ----------------------------------------------------------------
    # Main retrieve method — called by the orchestrator
    # ----------------------------------------------------------------
    def retrieve(
        self,
        query: str,
        n_results: int = MAX_RETRIEVAL_CHUNKS,
        ticker_filter: str = None
    ) -> dict:
        """
        Main entry point for the orchestrator.

        Returns:
        {
            "query": "What was Apple's revenue in 2024?",
            "chunks": [
                {
                    "text": "Net sales for fiscal 2024...",
                    "metadata": {"ticker": "AAPL", "source": "...", ...},
                    "rrf_score": 0.031,
                    "retrieval_type": "hybrid"
                },
                ...
            ],
            "context_string": "combined text for the reasoning agent prompt"
        }
        """
        logger.info(f"RetrievalAgent: retrieving for query: '{query}'")

        # Run hybrid search
        chunks = self._hybrid_search(query, n=n_results)

        # Apply ticker filter if specified
        if ticker_filter:
            chunks = self._filter_by_ticker(chunks, ticker_filter)

        # Build a formatted context string for the reasoning agent
        # This is what gets injected into the prompt
        context_parts = []
        for i, chunk in enumerate(chunks):
            meta = chunk["metadata"]
            context_parts.append(
                f"[Source {i+1}: {meta['source']}]\n{chunk['text']}"
            )

        context_string = "\n\n---\n\n".join(context_parts)

        logger.success(
            f"RetrievalAgent: returned {len(chunks)} chunks"
        )

        return {
            "query": query,
            "chunks": chunks,
            "context_string": context_string
        }


# ----------------------------------------------------------------
# Test the agent directly
# ----------------------------------------------------------------
if __name__ == "__main__":
    agent = RetrievalAgent()

    test_queries = [
        ("What was Apple's revenue in 2024?", None),
        ("What are Microsoft's main risk factors?", "MSFT"),
        ("Compare Apple and Microsoft profit margins", None),
    ]

    for query, ticker_filter in test_queries:
        print("\n" + "="*50)
        result = agent.retrieve(query, ticker_filter=ticker_filter)
        print(f"Query: {result['query']}")
        print(f"Chunks returned: {len(result['chunks'])}")
        print(f"\nContext preview:")
        print(result["context_string"][:500])
        print("...")