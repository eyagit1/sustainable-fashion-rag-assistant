import os
import re
import fitz  # PyMuPDF


def clean_text(text: str) -> str:
    """
    Cleans raw text extracted from a PDF:
    - Replaces multiple newlines with a single newline
    - Replaces multiple spaces/tabs with a single space
    - Strips leading and trailing whitespace
    """
    # Replace hyphenated line breaks (e.g., "sustain-\nable" -> "sustainable")
    text = re.sub(r"-\n", "", text)
    # Replace multiple newlines with a single space to keep sentences flowing
    text = re.sub(r"\n+", " ", text)
    # Collapse multiple spaces into one
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_pdfs_from_folder(folder_path: str) -> list[dict]:
    """
    Loads all PDF files from a folder and extracts text page by page.
    Returns a list of dicts: [{"text": ..., "source": ..., "page": ...}, ...]
    """
    documents = []

    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    for filename in sorted(os.listdir(folder_path)):
        if filename.lower().endswith(".pdf"):
            file_path = os.path.join(folder_path, filename)
            doc = fitz.open(file_path)

            for page_num in range(len(doc)):
                page = doc[page_num]
                raw_text = page.get_text("text")
                cleaned = clean_text(raw_text)

                # Skip empty pages (e.g., cover pages with only an image)
                if cleaned:
                    documents.append({
                        "text": cleaned,
                        "source": filename,
                        "page": page_num + 1  # Human-readable page number (starts at 1)
                    })

            doc.close()

    return documents


# Quick test block (runs only when you execute this file directly)
if __name__ == "__main__":
    docs = load_pdfs_from_folder("data")
    print(f"Total non-empty pages loaded: {len(docs)}")
    if docs:
        print("\n--- Sample from first loaded page ---")
        print(f"Source: {docs[0]['source']} | Page: {docs[0]['page']}")
        print(f"Text preview: {docs[0]['text'][:300]}...")