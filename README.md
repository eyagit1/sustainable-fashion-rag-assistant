# 🌿 Sustainable & Slow Fashion RAG Assistant
the link of the deployment:https://sustainable-fashion-rag-assistant.streamlit.app/
Question-answering assistant over a small corpus of EU documents on fast fashion, textile waste and the circular economy.
Every answer is generated only from retrieved passages and cites its sources (file + page). When the corpus does not cover a question, the assistant says so instead of guessing.

Mini-project RAG · Prompt Engineering & Agentic AI · 5th year Computer Engineering (DS) · 2026/2027

## Pipeline

| Step | Implementation | File |
|---|---|---|
| 1. Loading | PDFs from `data/` (plus PDFs uploaded in the app) | `src/loader.py` |
| 2. Parsing & preprocessing | PyMuPDF page-by-page extraction, hyphenation and whitespace cleanup | `src/loader.py` |
| 3. Chunking & metadata | LangChain `RecursiveCharacterTextSplitter` (800 chars, 150 overlap), metadata = source file + page | `src/chunker.py` |
| 4. Embeddings | Sentence Transformers `all-MiniLM-L6-v2` (local) | `src/vector_store.py` |
| 5. Indexing & storage | ChromaDB persistent collection (cosine) in `chroma_db/` | `src/vector_store.py` |
| 6. Retrieval | Top-k hybrid search: ChromaDB cosine + BM25, fused with Reciprocal Rank Fusion; optional filter by PDF | `src/vector_store.py` |
| 7. Context augmentation | Numbered excerpts labelled with file and page + strict system prompt | `src/generator.py` |
| 8. Answer generation | Groq `openai/gpt-oss-20b`, temperature 0, streamed, inline citations `(Source: file, Page n)` | `src/generator.py` |

Extra features:
- **Hybrid search**: dense vectors handle paraphrases ("greenhouse gas" vs "carbon emissions"), BM25 catches exact terms (EPR, ESPR, figures). It can be switched off in the sidebar to compare.
- **Query rewriting**: follow-up questions ("and what about recycling?") are rewritten into standalone questions from the last turns of the chat before retrieval.
- **Refusal guardrail**: if the best retrieved chunk has a cosine similarity below 0.30, no LLM call is made and the app answers "The provided documents do not contain enough information to answer this question." The prompt enforces the same rule.
- **Streamlit UI**: chat history kept for the session, source tags under each answer (only pages actually cited), diagnostic panel with the retrieved chunks (cosine score, dense rank, BM25 rank, rewritten query, timings), PDF filter, PDF uploader to index new files during a session.

## Corpus

4 public documents, 29 pages, English.

| File | Document | Pages | Source |
|---|---|---|---|
| `01_eu_fast_fashion_laws.pdf` | European Parliament, *Fast fashion: EU laws for sustainable textile consumption* (updated 2025) | 6 | https://www.europarl.europa.eu/topics/en/article/20201208STO93327 |
| `02_textile_environmental_impact.pdf` | EPRS briefing, *Environmental impact of the textile and clothing industry* (PE 633.143, Jan. 2019) | 10 | https://www.europarl.europa.eu/thinktank/en/document/EPRS_BRI(2019)633143 |
| `03_eu_sustainable_textiles_strategy.pdf` | European Commission (DG ENV / DG GROW), *EU Strategy for Sustainable and Circular Textiles*, presentation | 11 | https://environment.ec.europa.eu/strategy/textiles-strategy_en |
| `04_circular_economy_textile_waste.pdf` | European Commission press release IP/23/3635, *Circular economy for textiles* (5 July 2023) | 2 | https://ec.europa.eu/commission/presscorner/api/files/document/print/en/ip_23_3635/IP_23_3635_EN.pdf |

All files are included in `data/`. EU institution documents may be reused with attribution.

## Installation

Requires Python 3.10+ and a free Groq API key (https://console.groq.com/keys).

```bash
git clone https://github.com/<your-username>/sustainable-fashion-rag-assistant.git
cd sustainable-fashion-rag-assistant

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env            # Windows: copy .env.example .env
# then open .env and set GROQ_API_KEY=...
```

## Running

```bash
streamlit run app.py
```

The app opens at http://localhost:8501. On the first run the embedding model is downloaded (~90 MB) and the corpus is indexed into `chroma_db/`. Later runs reuse the index; a new PDF placed in `data/` is indexed at startup.

To rebuild the index from scratch, delete `chroma_db/` and restart.

Each module can also be run on its own from the project root:

```bash
python src/loader.py         # pages loaded
python src/chunker.py        # number of chunks + sample
python src/vector_store.py   # indexing + retrieval test
python src/generator.py      # in-domain question vs. out-of-domain question (refusal)
python evaluate.py           # test questions -> eval_results.md (evaluation table)
```

## Project structure

```
├── app.py                 # Streamlit interface
├── evaluate.py            # evaluation questions -> eval_results.md
├── src/
│   ├── loader.py          # PDF loading and cleaning
│   ├── chunker.py         # chunking with metadata
│   ├── vector_store.py    # embeddings, ChromaDB, BM25 hybrid retrieval
│   └── generator.py       # prompt, Groq generation, streaming, query rewriting
├── data/                  # corpus PDFs
├── requirements.txt
└── .env.example           # GROQ_API_KEY template (the real .env is git-ignored)
```

## Technology choices

- **PyMuPDF**: fast, keeps page numbers, clean text on these PDFs.
- **LangChain Text Splitters**: recursive splitting keeps sentences together better than fixed windows.
- **all-MiniLM-L6-v2**: small, runs on CPU, good quality for English semantic search.
- **ChromaDB**: persistent local vector store with metadata filtering (used for the PDF filter).
- **rank-bm25**: lightweight keyword scoring, no extra service.
- **Groq (gpt-oss-20b)**: free tier, very low latency, streaming support.
- **Streamlit**: chat components and session state out of the box.
