"""Runs a fixed set of test questions and writes eval_results.md (used for the evaluation table)."""
import time

from src.chunker import chunk_documents
from src.loader import load_pdfs_from_folder
from src.generator import REFUSAL, extract_citations, generate_answer
from src.vector_store import VectorStore

QUESTIONS = [
    ("How much textile waste does each EU citizen throw away per year?", "in corpus"),
    ("How does clothing production contribute to greenhouse gas emissions?", "in corpus (synonym)"),
    ("What is Extended Producer Responsibility (EPR) for textiles?", "in corpus"),
    ("What share of used clothes is recycled into new clothes?", "in corpus"),
    ("What are the key actions of the EU Strategy for Sustainable and Circular Textiles?", "in corpus"),
    ("How much water is needed to produce one cotton t-shirt?", "in corpus"),
    ("Who won the FIFA World Cup in 2022?", "out of domain"),
]


def main():
    store = VectorStore()
    store.index_chunks(chunk_documents(load_pdfs_from_folder("data")))  # no-op if already indexed
    rows = ["| # | Question | Type | Top chunk (cos) | Refused | Cited sources | Time (s) |",
            "|---|---|---|---|---|---|---|"]

    for i, (question, kind) in enumerate(QUESTIONS, start=1):
        start = time.time()
        chunks = store.retrieve(question, top_k=4)
        answer = generate_answer(question, chunks)
        elapsed = time.time() - start

        top = f"{chunks[0]['source']} p.{chunks[0]['page']} ({chunks[0]['similarity']:.2f})" if chunks else "-"
        refused = "yes" if REFUSAL.lower() in answer.lower() else "no"
        cited = ", ".join(f"{s} p.{p}" for s, p in extract_citations(answer)) or "-"
        rows.append(f"| {i} | {question} | {kind} | {top} | {refused} | {cited} | {elapsed:.1f} |")
        print(f"\nQ{i}: {question}\n{answer}")

    with open("eval_results.md", "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    print("\nSaved eval_results.md")


if __name__ == "__main__":
    main()
