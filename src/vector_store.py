import chromadb
from sentence_transformers import SentenceTransformer


class VectorStore:
    def __init__(
        self,
        persist_dir: str = "chroma_db",
        collection_name: str = "sustainable_fashion",
        model_name: str = "all-MiniLM-L6-v2"
    ):
        # Load the local SentenceTransformer embedding model
        self.model = SentenceTransformer(model_name)

        # Initialize persistent ChromaDB client (saves to disk)
        self.client = chromadb.PersistentClient(path=persist_dir)

        # Create or load the collection using cosine similarity
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def index_chunks(self, chunks: list[dict]) -> None:
        """
        Computes embeddings for all chunks and stores them in ChromaDB.
        Skips indexing if the collection already has documents.
        """
        if self.collection.count() > 0:
            print(f"Collection already contains {self.collection.count()} chunks. Skipping indexing.")
            return

        texts = [chunk["text"] for chunk in chunks]
        ids = [chunk["chunk_id"] for chunk in chunks]
        metadatas = [
            {"source": chunk["source"], "page": chunk["page"]}
            for chunk in chunks
        ]

        print("Generating embeddings... (this takes a few seconds)")
        embeddings = self.model.encode(texts).tolist()

        self.collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )
        print(f"Successfully indexed {len(chunks)} chunks into ChromaDB!")

    def retrieve(self, query: str, top_k: int = 4) -> list[dict]:
        """
        Embeds the user query and retrieves the Top-K most relevant chunks.
        Returns a list of dicts with text, source, page, and similarity score.
        """
        query_embedding = self.model.encode([query]).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        retrieved_chunks = []
        for i in range(len(results["ids"][0])):
            # Chroma returns cosine distance (0 = identical, 2 = opposite)
            # Convert distance to a 0-1 similarity score for easy reading
            distance = results["distances"][0][i]
            similarity = round(1 - distance, 4)

            retrieved_chunks.append({
                "chunk_id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "source": results["metadatas"][0][i]["source"],
                "page": results["metadatas"][0][i]["page"],
                "similarity": similarity
            })

        return retrieved_chunks


# Quick test block
if __name__ == "__main__":
    from loader import load_pdfs_from_folder
    from chunker import chunk_documents

    pages = load_pdfs_from_folder("data")
    chunks = chunk_documents(pages)

    store = VectorStore()
    store.index_chunks(chunks)

    # Test with a real question about your corpus
    test_query = "How much textile waste is produced in the EU?"
    print(f"\nQuery: {test_query}\n")

    results = store.retrieve(test_query, top_k=3)
    for idx, res in enumerate(results, start=1):
        print(f"--- Result {idx} | Similarity: {res['similarity']} | Source: {res['source']} (Page {res['page']}) ---")
        print(res["text"][:250] + "...\n")