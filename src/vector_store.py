import re

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "by", "with", "is", "are",
    "was", "were", "be", "it", "its", "this", "that", "as", "at", "from", "what", "how",
    "which", "who", "why", "do", "does", "did", "can", "about", "into", "their", "there",
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class VectorStore:
    def __init__(
        self,
        persist_dir: str = "chroma_db",
        collection_name: str = "sustainable_fashion",
        model_name: str = "all-MiniLM-L6-v2"
    ):
        self.model = SentenceTransformer(model_name)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        self._build_bm25()

    def _build_bm25(self) -> None:
        # BM25 lives in memory and is rebuilt from Chroma's stored texts (cheap for a few hundred chunks)
        data = self.collection.get(include=["documents", "metadatas"])
        self.ids = data["ids"]
        self.texts = data["documents"]
        self.metas = data["metadatas"]
        self.bm25 = BM25Okapi([tokenize(t) for t in self.texts]) if self.texts else None

    def indexed_sources(self) -> list[str]:
        return sorted({m["source"] for m in self.metas})

    def index_chunks(self, chunks: list[dict]) -> int:
        """Embeds and stores chunks of PDFs that are not indexed yet. Returns how many were added."""
        known_sources = set(self.indexed_sources())
        new_chunks = [c for c in chunks if c["source"] not in known_sources]
        if not new_chunks:
            print(f"Collection already contains {self.collection.count()} chunks. Nothing to add.")
            return 0

        texts = [c["text"] for c in new_chunks]
        print(f"Generating embeddings for {len(texts)} chunks...")
        embeddings = self.model.encode(texts).tolist()

        self.collection.add(
            ids=[c["chunk_id"] for c in new_chunks],
            documents=texts,
            embeddings=embeddings,
            metadatas=[{"source": c["source"], "page": c["page"]} for c in new_chunks],
        )
        self._build_bm25()
        print(f"Indexed {len(new_chunks)} new chunks into ChromaDB.")
        return len(new_chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        sources: list[str] | None = None,
        hybrid: bool = True,
        n_candidates: int = 20,
        rrf_k: int = 60
    ) -> list[dict]:
        """
        Dense retrieval with ChromaDB (cosine), optionally fused with BM25 using
        Reciprocal Rank Fusion. `sources` restricts the search to some PDFs.
        """
        if not self.ids:
            return []

        query_emb = self.model.encode([query])[0]
        n_candidates = min(max(n_candidates, top_k), len(self.ids))

        # 1. Dense candidates from Chroma
        results = self.collection.query(
            query_embeddings=[query_emb.tolist()],
            n_results=n_candidates,
            where={"source": {"$in": sources}} if sources else None,
            include=["distances"],
        )
        dense_ids = results["ids"][0]
        # Chroma returns cosine distance (0 = identical), converted to similarity
        cosine = {cid: 1 - d for cid, d in zip(dense_ids, results["distances"][0])}
        dense_rank = {cid: r for r, cid in enumerate(dense_ids, start=1)}

        # 2. Keyword candidates from BM25 (same source filter)
        bm25_rank = {}
        if hybrid and self.bm25 is not None:
            scores = self.bm25.get_scores(tokenize(query))
            order = [
                i for i in np.argsort(scores)[::-1]
                if scores[i] > 0 and (not sources or self.metas[i]["source"] in sources)
            ][:n_candidates]
            bm25_rank = {self.ids[i]: r for r, i in enumerate(order, start=1)}

        # 3. Reciprocal Rank Fusion: a chunk ranked well by either method moves up
        fused = {}
        for ranks in (dense_rank, bm25_rank):
            for cid, r in ranks.items():
                fused[cid] = fused.get(cid, 0) + 1 / (rrf_k + r)
        top_ids = sorted(fused, key=fused.get, reverse=True)[:top_k]

        # BM25-only hits have no cosine score yet; compute it so the guardrail stays comparable
        missing = [cid for cid in top_ids if cid not in cosine]
        if missing:
            stored = self.collection.get(ids=missing, include=["embeddings"])
            q = query_emb / np.linalg.norm(query_emb)
            for cid, emb in zip(stored["ids"], stored["embeddings"]):
                emb = np.asarray(emb)
                cosine[cid] = float(q @ emb / np.linalg.norm(emb))

        index = {cid: i for i, cid in enumerate(self.ids)}
        retrieved_chunks = []
        for cid in top_ids:
            i = index[cid]
            retrieved_chunks.append({
                "chunk_id": cid,
                "text": self.texts[i],
                "source": self.metas[i]["source"],
                "page": self.metas[i]["page"],
                "similarity": round(float(cosine[cid]), 4),
                "dense_rank": dense_rank.get(cid),
                "bm25_rank": bm25_rank.get(cid),
                "score": round(fused[cid], 5),
            })
        return retrieved_chunks


if __name__ == "__main__":
    from loader import load_pdfs_from_folder
    from chunker import chunk_documents

    store = VectorStore()
    store.index_chunks(chunk_documents(load_pdfs_from_folder("data")))

    test_query = "How much textile waste is produced in the EU?"
    print(f"\nQuery: {test_query}\n")
    for idx, res in enumerate(store.retrieve(test_query, top_k=3), start=1):
        print(f"--- {idx} | cos {res['similarity']} | dense #{res['dense_rank']} | bm25 #{res['bm25_rank']} "
              f"| {res['source']} (Page {res['page']}) ---")
        print(res["text"][:250] + "...\n")
