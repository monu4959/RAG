# ingestion/embedder.py

import json
import pickle
from pathlib import Path
from loguru import logger
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).parent.parent))

from config.settings import (
    EMBEDDING_MODEL,
    CHROMA_PERSIST_DIR,
    COLLECTION_NAME,
    DATA_PROCESSED_DIR
)


class DocumentEmbedder:

    def __init__(self):
        self.processed_dir = Path(DATA_PROCESSED_DIR)
        self.bm25_index_path = Path(DATA_PROCESSED_DIR) / "bm25_index.pkl"
        self.bm25_docs_path = Path(DATA_PROCESSED_DIR) / "bm25_docs.pkl"
        self._load_embedding_model()
        self._load_vector_store()
        self.bm25 = None
        self.bm25_documents = None

    # ----------------------------------------------------------------
    # STEP 1: Load embedding model
    # ----------------------------------------------------------------
    def _load_embedding_model(self):
        from sentence_transformers import SentenceTransformer

        logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        logger.success(f"Embedding model loaded")
        logger.info(f"Dimensions: {self.model.get_sentence_embedding_dimension()}")

    # ----------------------------------------------------------------
    # STEP 2: Load ChromaDB
    # ----------------------------------------------------------------
    def _load_vector_store(self):
        import chromadb

        persist_dir = Path(CHROMA_PERSIST_DIR)
        persist_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Initializing ChromaDB at: {persist_dir}")
        self.chroma_client = chromadb.PersistentClient(path=str(persist_dir))
        self.collection = self.chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

        existing = self.collection.count()
        logger.success(f"ChromaDB ready — existing chunks: {existing}")

    # ----------------------------------------------------------------
    # STEP 3: Build BM25 sparse index
    # ----------------------------------------------------------------
    def build_bm25_index(self, documents: list[dict]):
        """
        Builds a BM25 keyword search index over all chunks.
        Tokenizes each chunk into words and builds the index.
        Saves to disk so we don't rebuild every time.
        """
        from rank_bm25 import BM25Okapi

        logger.info("Building BM25 sparse index...")

        # Tokenize each document — lowercase and split on whitespace
        # For financial text, simple whitespace tokenization works well
        tokenized_corpus = []
        for doc in tqdm(documents, desc="Tokenizing for BM25"):
            tokens = doc["text"].lower().split()
            tokenized_corpus.append(tokens)

        # Build BM25 index
        self.bm25 = BM25Okapi(tokenized_corpus)
        self.bm25_documents = documents

        # Save to disk
        with open(self.bm25_index_path, "wb") as f:
            pickle.dump(self.bm25, f)

        with open(self.bm25_docs_path, "wb") as f:
            pickle.dump(documents, f)

        logger.success(f"BM25 index built and saved — {len(documents)} documents")

    # ----------------------------------------------------------------
    # STEP 4: Load BM25 index from disk
    # ----------------------------------------------------------------
    def load_bm25_index(self):
        """
        Loads pre-built BM25 index from disk.
        Call this instead of build_bm25_index if already built.
        """
        if not self.bm25_index_path.exists():
            logger.error("BM25 index not found — run build_bm25_index first")
            return False

        logger.info("Loading BM25 index from disk...")

        with open(self.bm25_index_path, "rb") as f:
            self.bm25 = pickle.load(f)

        with open(self.bm25_docs_path, "rb") as f:
            self.bm25_documents = pickle.load(f)

        logger.success(f"BM25 index loaded — {len(self.bm25_documents)} documents")
        return True

    # ----------------------------------------------------------------
    # STEP 5: Embed and store in ChromaDB (dense)
    # ----------------------------------------------------------------
    def embed_and_store(self, documents: list[dict], batch_size: int = 100):
        """
        Converts text chunks to vectors and stores in ChromaDB.
        """
        total = len(documents)
        logger.info(f"Embedding {total} chunks in batches of {batch_size}")

        existing_count = self.collection.count()
        if existing_count > 0:
            logger.warning(f"Collection already has {existing_count} chunks — skipping dense embedding")
            return

        added = 0

        for batch_start in tqdm(range(0, total, batch_size), desc="Embedding batches"):
            batch = documents[batch_start: batch_start + batch_size]

            texts = []
            ids = []
            metadatas = []

            for doc in batch:
                chunk_id = (
                    f"{doc['metadata']['ticker']}_"
                    f"{doc['metadata']['form']}_"
                    f"{doc['metadata']['filing_date']}_"
                    f"chunk{doc['metadata']['chunk_index']}"
                )

                texts.append(doc["text"])
                ids.append(chunk_id)
                metadatas.append({
                    "ticker": str(doc["metadata"]["ticker"]),
                    "form": str(doc["metadata"]["form"]),
                    "filing_date": str(doc["metadata"]["filing_date"]),
                    "chunk_index": int(doc["metadata"]["chunk_index"]),
                    "total_chunks": int(doc["metadata"]["total_chunks"]),
                    "source": str(doc["metadata"]["source"]),
                })

            embeddings = self.model.encode(
                texts,
                show_progress_bar=False,
                convert_to_numpy=True
            ).tolist()

            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas
            )

            added += len(texts)

        logger.success(f"Dense embedding done — added: {added}")
        logger.info(f"Total in ChromaDB: {self.collection.count()}")

    # ----------------------------------------------------------------
    # STEP 6: Dense retrieval (ChromaDB)
    # ----------------------------------------------------------------
    def dense_search(self, query: str, n_results: int = 10) -> list[dict]:
        """
        Searches ChromaDB using semantic similarity.
        Returns top n_results chunks with scores.
        """
        query_embedding = self.model.encode(query).tolist()

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )

        # Format results
        formatted = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            formatted.append({
                "text": doc,
                "metadata": meta,
                "score": 1 - dist,   # convert distance to similarity
                "retrieval_type": "dense"
            })

        return formatted

    # ----------------------------------------------------------------
    # STEP 7: Sparse retrieval (BM25)
    # ----------------------------------------------------------------
    def sparse_search(self, query: str, n_results: int = 10) -> list[dict]:
        """
        Searches using BM25 keyword matching.
        Returns top n_results chunks with scores.
        """
        if self.bm25 is None:
            logger.error("BM25 index not loaded — call load_bm25_index() first")
            return []

        # Tokenize query same way as corpus
        query_tokens = query.lower().split()

        # Get BM25 scores for all documents
        scores = self.bm25.get_scores(query_tokens)

        # Get top n_results indices
        import numpy as np
        top_indices = np.argsort(scores)[::-1][:n_results]

        formatted = []
        for idx in top_indices:
            if scores[idx] > 0:  # only include if there's an actual match
                doc = self.bm25_documents[idx]
                formatted.append({
                    "text": doc["text"],
                    "metadata": doc["metadata"],
                    "score": float(scores[idx]),
                    "retrieval_type": "sparse"
                })

        return formatted

    # ----------------------------------------------------------------
    # STEP 8: Hybrid search with RRF
    # ----------------------------------------------------------------
    def hybrid_search(self, query: str, n_results: int = 5, k: int = 60) -> list[dict]:
        """
        Combines dense and sparse search using Reciprocal Rank Fusion.

        RRF score = 1/(k + rank_in_dense) + 1/(k + rank_in_sparse)

        Chunks that rank well in BOTH systems float to the top.
        k=60 is the standard constant that prevents top ranks
        from dominating too much.
        """
        logger.info(f"Hybrid search: '{query}'")

        # Get results from both systems
        # Fetch more than n_results so RRF has enough to rerank
        dense_results = self.dense_search(query, n_results=20)
        sparse_results = self.sparse_search(query, n_results=20)

        # Build RRF score map
        # Key: unique chunk identifier
        # Value: combined RRF score
        rrf_scores = {}
        chunk_data = {}  # store chunk data by ID

        # Score dense results
        for rank, result in enumerate(dense_results):
            chunk_id = result["metadata"]["source"] + f"_chunk{result['metadata']['chunk_index']}"
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + 1 / (k + rank + 1)
            chunk_data[chunk_id] = result

        # Score sparse results
        for rank, result in enumerate(sparse_results):
            chunk_id = result["metadata"]["source"] + f"_chunk{result['metadata']['chunk_index']}"
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + 1 / (k + rank + 1)
            if chunk_id not in chunk_data:
                chunk_data[chunk_id] = result

        # Sort by RRF score (highest first)
        sorted_chunks = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        # Build final results
        final_results = []
        for chunk_id, rrf_score in sorted_chunks[:n_results]:
            result = chunk_data[chunk_id].copy()
            result["rrf_score"] = rrf_score
            result["retrieval_type"] = "hybrid"
            final_results.append(result)

        return final_results

    # ----------------------------------------------------------------
    # STEP 9: Test hybrid search
    # ----------------------------------------------------------------
    def test_hybrid_search(self, query: str, n_results: int = 3):
        """
        Tests hybrid search and shows comparison with
        dense-only and sparse-only results.
        """
        print("\n" + "="*50)
        print(f"Query: {query}")
        print("="*50)

        # Dense only
        print("\n--- DENSE ONLY (semantic) ---")
        dense = self.dense_search(query, n_results=3)
        for i, r in enumerate(dense):
            print(f"{i+1}. [{r['score']:.3f}] {r['metadata']['source']} | {r['text'][:150]}...")

        # Sparse only
        print("\n--- SPARSE ONLY (keyword) ---")
        sparse = self.sparse_search(query, n_results=3)
        for i, r in enumerate(sparse):
            print(f"{i+1}. [{r['score']:.3f}] {r['metadata']['source']} | {r['text'][:150]}...")

        # Hybrid
        print("\n--- HYBRID (RRF combined) ---")
        hybrid = self.hybrid_search(query, n_results=3)
        for i, r in enumerate(hybrid):
            print(f"{i+1}. [RRF:{r['rrf_score']:.4f}] {r['metadata']['source']} | {r['text'][:150]}...")


if __name__ == "__main__":
    # Load chunks
    chunks_path = Path(DATA_PROCESSED_DIR) / "chunks.json"
    logger.info(f"Loading chunks from {chunks_path}")

    with open(chunks_path, encoding="utf-8") as f:
        documents = json.load(f)

    logger.info(f"Loaded {len(documents)} chunks")

    embedder = DocumentEmbedder()

    # Dense embeddings (skip if already done)
    embedder.embed_and_store(documents)

    # Build BM25 sparse index
    embedder.build_bm25_index(documents)

    # Test hybrid search
    print("\n" + "="*50)
    print("HYBRID RETRIEVAL TESTS")
    print("="*50)

    test_queries = [
        "What was Apple's total revenue in 2024?",
        "Microsoft Azure cloud revenue growth",
        "Apple risk factors supply chain China",
    ]

    for query in test_queries:
        embedder.test_hybrid_search(query, n_results=3)
        print()