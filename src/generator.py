
import os
from dotenv import load_dotenv, find_dotenv
from groq import Groq

# Load .env from the current working directory and strip any Windows UTF-8 BOM
load_dotenv(find_dotenv(usecwd=True), encoding="utf-8-sig", override=True)



SYSTEM_PROMPT = """You are a helpful, factual document assistant specializing in Sustainable & Slow Fashion.
Your job is to answer the user's question strictly using ONLY the provided context excerpts.

Rules:
1. Base your answer ONLY on the provided context. Do not use outside knowledge.
2. Always cite your sources inline using the format: (Source: <filename>, Page <page>).
3. If the provided context does not contain enough information to answer the question, respond ONLY with:
   "The provided documents do not contain enough information to answer this question."
4. Keep your answer clear, concise, and well-structured.
"""


def build_context(retrieved_chunks: list[dict]) -> str:
    """
    Formats retrieved chunks into a labeled context block for the LLM.
    """
    context_parts = []
    for idx, chunk in enumerate(retrieved_chunks, start=1):
        block = (
            f"[Excerpt {idx} | Source: {chunk['source']} | Page: {chunk['page']}]\n"
            f"{chunk['text']}"
        )
        context_parts.append(block)
    return "\n\n---\n\n".join(context_parts)


def generate_answer(
    query: str,
    retrieved_chunks: list[dict],
    model: str = "openai/gpt-oss-20b",
    min_similarity: float = 0.30
) -> str:
    """
    Generates a grounded answer using Groq API based on the retrieved chunks.
    """
    # Guardrail: if no chunks were retrieved or relevance is too low, refuse to guess
    if not retrieved_chunks or retrieved_chunks[0]["similarity"] < min_similarity:
        return "The provided documents do not contain enough information to answer this question."

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found. Please check your .env file.")

    client = Groq(api_key=api_key)
    context_text = build_context(retrieved_chunks)

    user_prompt = f"""Context excerpts from the documents:
{context_text}

Question: {query}

Answer:"""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.0,  # 0.0 keeps answers factual and reduces hallucination
        max_tokens=512
    )

    return response.choices[0].message.content.strip()


# Quick end-to-end test block
if __name__ == "__main__":
    from vector_store import VectorStore

    store = VectorStore()

    # Test 1: In-domain question (answer IS in your PDFs)
    q1 = "How much textile waste is produced per person in the EU?"
    chunks1 = store.retrieve(q1, top_k=4)
    print(f"Q1: {q1}")
    print("A1:", generate_answer(q1, chunks1))

    print("\n" + "=" * 60 + "\n")

    # Test 2: Out-of-domain question (answer is NOT in your PDFs)
    q2 = "Who won the FIFA World Cup in 2022?"
    chunks2 = store.retrieve(q2, top_k=4)
    print(f"Q2: {q2}")
    print("A2:", generate_answer(q2, chunks2))