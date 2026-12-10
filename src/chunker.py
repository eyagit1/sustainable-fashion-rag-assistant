from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(
    documents: list[dict],
    chunk_size: int = 800,
    chunk_overlap: int = 150
) -> list[dict]:
    """
    Splits a list of page documents into smaller overlapping chunks
    while preserving metadata (source filename, page number, and chunk_id).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = []
    chunk_counter = 0

    for doc in documents:
        # Split the page text into smaller strings
        split_texts = splitter.split_text(doc["text"])

        for text in split_texts:
            chunks.append({
                "chunk_id": f"chunk_{chunk_counter}",
                "text": text,
                "source": doc["source"],
                "page": doc["page"]
            })
            chunk_counter += 1

    return chunks


# Quick test block
if __name__ == "__main__":
    from loader import load_pdfs_from_folder

    pages = load_pdfs_from_folder("data")
    chunks = chunk_documents(pages, chunk_size=800, chunk_overlap=150)

    print(f"Total pages loaded: {len(pages)}")
    print(f"Total chunks created: {len(chunks)}")

    if chunks:
        print("\n--- Sample Chunk 0 ---")
        print(f"ID: {chunks[0]['chunk_id']} | Source: {chunks[0]['source']} | Page: {chunks[0]['page']}")
        print(f"Length: {len(chunks[0]['text'])} characters")
        print(f"Text: {chunks[0]['text']}")