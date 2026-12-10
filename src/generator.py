import os
import re
from dotenv import load_dotenv, find_dotenv
from groq import Groq

# Load .env from the working directory; utf-8-sig strips a Windows BOM if present
load_dotenv(find_dotenv(usecwd=True), encoding="utf-8-sig", override=True)

MODEL = "openai/gpt-oss-20b"
REFUSAL = "The provided documents do not contain enough information to answer this question."

SYSTEM_PROMPT = f"""You are a factual document assistant specializing in Sustainable & Slow Fashion.
Answer the user's question strictly using ONLY the provided context excerpts.

Rules:
1. Base your answer ONLY on the provided context. Do not use outside knowledge.
2. Cite every claim inline using exactly this format: (Source: <filename>, Page <page>).
   Only cite filenames and pages that appear in the excerpt headers.
3. If the context does not contain enough information to answer, respond ONLY with:
   "{REFUSAL}"
4. Keep the answer clear, concise and well-structured (short paragraphs or bullet points).
"""

REWRITE_PROMPT = """Rewrite the user's last message as a standalone search question, using the conversation
only to resolve references such as "it", "they", "that law" or "what about...".
If the message is already standalone, return it unchanged. Return only the question, nothing else."""


def get_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found. Copy .env.example to .env and add your key.")
    return Groq(api_key=api_key)


def build_context(retrieved_chunks: list[dict]) -> str:
    context_parts = []
    for idx, chunk in enumerate(retrieved_chunks, start=1):
        context_parts.append(
            f"[Excerpt {idx} | Source: {chunk['source']} | Page: {chunk['page']}]\n{chunk['text']}"
        )
    return "\n\n---\n\n".join(context_parts)


def build_messages(query: str, retrieved_chunks: list[dict]) -> list[dict]:
    user_prompt = f"""Context excerpts from the documents:
{build_context(retrieved_chunks)}

Question: {query}

Answer:"""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def has_enough_context(retrieved_chunks: list[dict], min_similarity: float = 0.30) -> bool:
    # Guardrail: refuse when even the best chunk is only loosely related to the question
    return bool(retrieved_chunks) and max(c["similarity"] for c in retrieved_chunks) >= min_similarity


def generate_answer(
    query: str,
    retrieved_chunks: list[dict],
    model: str = MODEL,
    min_similarity: float = 0.30
) -> str:
    """Grounded answer in one call (used by the CLI test and evaluate.py)."""
    if not has_enough_context(retrieved_chunks, min_similarity):
        return REFUSAL

    response = get_client().chat.completions.create(
        model=model,
        messages=build_messages(query, retrieved_chunks),
        temperature=0.0,  # factual answers, less hallucination
        max_tokens=1024,
    )
    return response.choices[0].message.content.strip()


def stream_answer(
    query: str,
    retrieved_chunks: list[dict],
    model: str = MODEL,
    min_similarity: float = 0.30
):
    """Same as generate_answer but yields the answer token by token (for st.write_stream)."""
    if not has_enough_context(retrieved_chunks, min_similarity):
        yield REFUSAL
        return

    stream = get_client().chat.completions.create(
        model=model,
        messages=build_messages(query, retrieved_chunks),
        temperature=0.0,
        max_tokens=1024,
        stream=True,
    )
    for part in stream:
        token = part.choices[0].delta.content
        if token:
            yield token


def rewrite_query(query: str, history: list[dict], model: str = MODEL) -> str:
    """Turns a follow-up question into a standalone one using the last turns of the chat."""
    if not history:
        return query

    turns = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in history[-4:])
    try:
        response = get_client().chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": REWRITE_PROMPT},
                {"role": "user", "content": f"Conversation:\n{turns}\n\nLast message: {query}"},
            ],
            temperature=0.0,
            max_tokens=400,
            reasoning_effort="low",
        )
        rewritten = response.choices[0].message.content.strip().strip('"')
        return rewritten or query
    except Exception:
        # Retrieval still works with the raw question if the rewrite call fails
        return query


def extract_citations(answer: str) -> list[tuple[str, int]]:
    """Finds (filename, page) pairs cited in the answer, in order of appearance."""
    found = re.findall(r"Source:\s*([^,;()]+?\.pdf),\s*Pages?\s*(\d+)", answer, flags=re.IGNORECASE)
    citations = []
    for source, page in found:
        pair = (source.strip(), int(page))
        if pair not in citations:
            citations.append(pair)
    return citations


if __name__ == "__main__":
    from vector_store import VectorStore

    store = VectorStore()

    q1 = "How much textile waste is produced per person in the EU?"
    print(f"Q1: {q1}")
    print("A1:", generate_answer(q1, store.retrieve(q1, top_k=4)))

    print("\n" + "=" * 60 + "\n")

    q2 = "Who won the FIFA World Cup in 2022?"
    print(f"Q2: {q2}")
    print("A2:", generate_answer(q2, store.retrieve(q2, top_k=4)))
