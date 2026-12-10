import html
import os
import time

import streamlit as st

from src.loader import load_pdf, load_pdfs_from_folder
from src.chunker import chunk_documents
from src.vector_store import VectorStore
from src.generator import REFUSAL, extract_citations, rewrite_query, stream_answer

DATA_DIR = "data"
EXAMPLE_QUESTIONS = [
    "How much textile waste does each EU citizen generate per year?",
    "What is Extended Producer Responsibility for textiles?",
    "How does clothing production contribute to greenhouse gas emissions?",
]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,600;0,700;1,500&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
    --rose-deep: #9d174d;
    --rose-main: #db2777;
    --rose-mid: #ec4899;
    --rose-soft: #fce7f3;
    --blush: #fff0f6;
    --petal: #fff7fa;
    --sage-pill: #eaf5ee;
    --sage-ink: #2f6f4e;
    --border-pink: #f5c2d7;
    --ink: #4a1d34;
    --ink-soft: #88546e;
}

/* Force light pinky canvas & override dark mode text globally */
html, body, .stApp, [data-testid="stAppViewContainer"] {
    background: linear-gradient(165deg, #fff8fb 0%, #fff0f6 52%, #fde8f1 100%) !important;
    color: var(--ink) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}

/* Top header bar (fixes black bar in dark mode) */
header[data-testid="stHeader"] {
    background: rgba(255, 245, 249, 0.85) !important;
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border-pink);
}
header[data-testid="stHeader"] * {
    color: var(--rose-deep) !important;
}

.block-container {
    max-width: 980px;
    padding-top: 2.2rem;
    padding-bottom: 6rem;
}

h1, h2, h3 {
    font-family: 'Playfair Display', serif !important;
    color: var(--rose-deep) !important;
    letter-spacing: -0.01em;
}

/* Editorial Hero Banner */
.hero {
    background: linear-gradient(120deg, #ffffff 0%, #fff1f7 100%);
    border: 1.5px solid var(--border-pink);
    border-radius: 22px;
    padding: 20px 26px;
    margin-bottom: 20px;
    box-shadow: 0 8px 24px rgba(219, 39, 119, 0.07);
}
.hero .pill {
    display: inline-block;
    background: var(--sage-pill);
    color: var(--sage-ink);
    border: 1px solid #bfe0cc;
    font-size: .74rem;
    font-weight: 700;
    letter-spacing: .06em;
    text-transform: uppercase;
    padding: 3px 12px;
    border-radius: 999px;
    margin-bottom: 8px;
}
.hero .ttl {
    font-family: 'Playfair Display', serif;
    font-size: 1.85rem;
    font-weight: 700;
    color: var(--rose-deep);
    line-height: 1.2;
}
.hero .sub {
    color: var(--ink-soft);
    font-size: .94rem;
    margin-top: 5px;
}

/* Sidebar styling & dark-mode overrides */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #ffeaf2 0%, #fff6fa 100%) !important;
    border-right: 1.5px solid var(--border-pink) !important;
}
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] div {
    color: var(--ink) !important;
}
.side-label {
    font-size: .73rem;
    font-weight: 700;
    letter-spacing: .08em;
    text-transform: uppercase;
    color: var(--rose-main) !important;
    margin: 18px 0 6px;
}

/* Stat cards */
.stat { display: flex; gap: 10px; }
.stat div {
    flex: 1;
    background: #ffffff;
    border: 1.5px solid var(--border-pink);
    border-radius: 14px;
    padding: 10px 12px;
    box-shadow: 0 3px 10px rgba(219, 39, 119, 0.05);
}
.stat b {
    display: block;
    font-family: 'Playfair Display', serif;
    font-size: 1.35rem;
    color: var(--rose-main) !important;
}
.stat span {
    font-size: .76rem;
    font-weight: 600;
    color: var(--ink-soft) !important;
}

/* Multiselect dropdown (fixes black input in dark mode) */
[data-baseweb="select"] > div {
    background-color: #ffffff !important;
    border: 1.5px solid var(--border-pink) !important;
    border-radius: 12px !important;
    color: var(--ink) !important;
}
[data-baseweb="select"] input,
[data-baseweb="select"] span {
    color: var(--ink) !important;
}
[data-baseweb="tag"] {
    background-color: var(--rose-soft) !important;
    border: 1px solid #f9a8d4 !important;
    border-radius: 999px !important;
}
[data-baseweb="tag"] span {
    color: var(--rose-deep) !important;
    font-weight: 600 !important;
}

/* File uploader dropzone (fixes dark box in dark mode) */
[data-testid="stFileUploaderDropzone"] {
    background-color: #ffffff !important;
    border: 1.5px dashed #f472b6 !important;
    border-radius: 14px !important;
    color: var(--ink) !important;
}
[data-testid="stFileUploaderDropzone"] * {
    color: var(--ink) !important;
}
[data-testid="stFileUploaderDropzone"] button {
    background: var(--rose-soft) !important;
    color: var(--rose-deep) !important;
    border: 1px solid #f472b6 !important;
    border-radius: 999px !important;
    font-weight: 700 !important;
}

/* Chat messages (fixes invisible white text on light cards) */
[data-testid="stChatMessage"] {
    border-radius: 18px !important;
    padding: 14px 18px !important;
    border: 1.5px solid var(--border-pink) !important;
    background: #ffffff !important;
    box-shadow: 0 5px 16px rgba(219, 39, 119, 0.05);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: linear-gradient(135deg, #ffe4ef 0%, #fff0f6 100%) !important;
    border-color: #f9a8d4 !important;
}
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] strong,
[data-testid="stChatMessage"] em,
[data-testid="stChatMessage"] td,
[data-testid="stChatMessage"] th {
    color: var(--ink) !important;
    font-size: .96rem;
    line-height: 1.6;
}
[data-testid="stChatMessage"] code {
    background: var(--rose-soft) !important;
    color: var(--rose-deep) !important;
    border-radius: 6px;
    padding: 2px 6px;
}
[data-testid="stChatMessageAvatarUser"] {
    background: linear-gradient(135deg, #f472b6, #db2777) !important;
    color: #ffffff !important;
}
[data-testid="stChatMessageAvatarAssistant"] {
    background: linear-gradient(135deg, #6ba382, #4d8565) !important;
    color: #ffffff !important;
}

/* Citation pills */
.sources { margin-top: 10px; padding-top: 8px; border-top: 1px dashed var(--border-pink); }
.sources span {
    display: inline-block;
    background: var(--rose-soft);
    color: var(--rose-deep) !important;
    border: 1px solid #f9a8d4;
    font-size: .79rem;
    font-weight: 600;
    border-radius: 999px;
    padding: 3px 11px;
    margin: 4px 5px 0 0;
}

/* Retrieved chunks diagnostic box & cards */
[data-testid="stExpander"] {
    background: #fffafd !important;
    border: 1px solid var(--border-pink) !important;
    border-radius: 14px !important;
    margin-top: 8px;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary * {
    color: var(--rose-deep) !important;
    font-weight: 600 !important;
}
.chunk {
    border: 1px solid var(--border-pink);
    border-left: 4px solid var(--rose-mid);
    border-radius: 10px;
    padding: 10px 14px;
    margin: 8px 0;
    background: #ffffff;
}
.chunk .meta { font-size: .79rem; color: var(--ink-soft) !important; margin-bottom: 5px; }
.chunk .meta b { color: var(--rose-deep) !important; }
.chunk .badge {
    background: var(--sage-pill);
    color: var(--sage-ink) !important;
    border: 1px solid #bfe0cc;
    border-radius: 999px;
    padding: 1px 8px;
    font-weight: 700;
    margin-left: 5px;
    font-size: .74rem;
}
.chunk .txt {
    font-size: .86rem;
    color: var(--ink) !important;
    line-height: 1.5;
    max-height: 160px;
    overflow-y: auto;
}
.rewrite { font-size: .83rem; color: var(--rose-main) !important; margin-bottom: 6px; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #ffffff 0%, #ffe6f0 100%) !important;
    color: var(--rose-deep) !important;
    border: 1.5px solid #f472b6 !important;
    border-radius: 999px !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 2px 8px rgba(219, 39, 119, 0.07) !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #f472b6 0%, #db2777 100%) !important;
    color: #ffffff !important;
    border-color: #db2777 !important;
}
.stButton > button:hover * {
    color: #ffffff !important;
}

/* Bottom chat input bar (fixes black footer bar in dark mode) */
[data-testid="stBottom"],
[data-testid="stBottom"] > div {
    background: linear-gradient(180deg, rgba(255, 240, 246, 0) 0%, #ffeaf2 35%) !important;
}
[data-testid="stChatInput"] > div {
    background-color: #ffffff !important;
    border: 1.5px solid #f472b6 !important;
    border-radius: 999px !important;
    box-shadow: 0 4px 16px rgba(219, 39, 119, 0.1) !important;
}
[data-testid="stChatInput"] textarea {
    color: var(--ink) !important;
    -webkit-text-fill-color: var(--ink) !important;
}
[data-testid="stChatInput"] textarea::placeholder {
    color: var(--ink-soft) !important;
    -webkit-text-fill-color: var(--ink-soft) !important;
}
[data-testid="stChatInputSubmitButton"] {
    background-color: var(--rose-soft) !important;
    color: var(--rose-deep) !important;
    border-radius: 999px !important;
}
</style>
"""

st.set_page_config(page_title="Atelier Éco | Sustainable Fashion RAG", page_icon="🎀", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def init_vector_store() -> VectorStore:
    store = VectorStore(persist_dir="chroma_db")
    # Index every PDF in data/ that is not in the collection yet (first run, or files added manually)
    pdfs = [f for f in sorted(os.listdir(DATA_DIR)) if f.lower().endswith(".pdf")]
    new_pdfs = [f for f in pdfs if f not in store.indexed_sources()]
    if new_pdfs:
        pages = [p for f in new_pdfs for p in load_pdf(os.path.join(DATA_DIR, f))]
        store.index_chunks(chunk_documents(pages, chunk_size=800, chunk_overlap=150))
    return store


def index_uploaded_files(store: VectorStore, files) -> list[str]:
    """Saves uploaded PDFs to data/ and indexes them. Returns the names that were added."""
    added = []
    for f in files:
        if f.name in store.indexed_sources():
            continue
        path = os.path.join(DATA_DIR, f.name)
        with open(path, "wb") as out:
            out.write(f.getbuffer())
        pages = load_pdf(path)
        if not pages:
            st.sidebar.warning(f"{f.name}: no extractable text (scanned PDF?)")
            os.remove(path)
            continue
        store.index_chunks(chunk_documents(pages, chunk_size=800, chunk_overlap=150))
        added.append(f.name)
    return added


def get_unique_sources(answer: str, retrieved_chunks: list[dict]) -> list[str]:
    """Sources actually cited in the answer; falls back to the retrieved chunks if none are parsable."""
    if REFUSAL.lower() in answer.lower():
        return []
    retrieved = {(c["source"], c["page"]) for c in retrieved_chunks}
    cited = [pair for pair in extract_citations(answer) if pair in retrieved]
    pairs = cited or list(dict.fromkeys((c["source"], c["page"]) for c in retrieved_chunks))
    return [f"{source} · p. {page}" for source, page in pairs]


def render_sources(sources: list[str]) -> None:
    if sources:
        tags = "".join(f"<span>🌷 {html.escape(s)}</span>" for s in sources)
        st.markdown(f'<div class="sources">{tags}</div>', unsafe_allow_html=True)


def render_chunks(msg: dict) -> None:
    chunks = msg.get("chunks", [])
    t = msg.get("timing", {})
    label = f"🎀 Retrieved chunks ({len(chunks)}) · {t.get('retrieval', 0):.2f}s retrieval · {t.get('generation', 0):.2f}s generation"
    with st.expander(label):
        if msg.get("search_query") and msg["search_query"] != msg.get("question"):
            st.markdown(f'<div class="rewrite">✨ Rewritten query: <i>{html.escape(msg["search_query"])}</i></div>',
                        unsafe_allow_html=True)
        for idx, c in enumerate(chunks, start=1):
            dense = f"#{c['dense_rank']}" if c.get("dense_rank") else "–"
            bm25 = f"#{c['bm25_rank']}" if c.get("bm25_rank") else "–"
            st.markdown(
                f'<div class="chunk"><div class="meta"><b>{idx}.</b> {html.escape(c["source"])} · p. {c["page"]}'
                f'<span class="badge">cos {c["similarity"]:.3f}</span>'
                f'<span class="badge">dense {dense}</span><span class="badge">BM25 {bm25}</span></div>'
                f'<div class="txt">{html.escape(c["text"])}</div></div>',
                unsafe_allow_html=True,
            )


def render_assistant_extras(msg: dict) -> None:
    render_sources(msg.get("sources", []))
    if msg.get("chunks"):
        render_chunks(msg)


store = init_vector_store()

if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎀 Atelier Éco")

    sources = store.indexed_sources()
    st.markdown(
        f'<div class="stat"><div><b>{len(sources)}</b><span>documents</span></div>'
        f'<div><b>{len(store.ids)}</b><span>chunks</span></div></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-label">🌸 Search in</div>', unsafe_allow_html=True)
    selected_sources = st.multiselect(
        "Documents", sources, placeholder="All fashion documents", label_visibility="collapsed"
    )

    st.markdown('<div class="side-label">📎 Add documents</div>', unsafe_allow_html=True)
    uploads = st.file_uploader(
        "Upload PDFs", type="pdf", accept_multiple_files=True, label_visibility="collapsed"
    )
    if uploads and st.button("✨ Index uploaded PDFs", use_container_width=True):
        with st.spinner("Extracting, chunking and embedding..."):
            added = index_uploaded_files(store, uploads)
        if added:
            st.toast(f"Indexed {len(added)} file(s)", icon="🌸")
            st.rerun()
        else:
            st.info("These files are already indexed.")

    st.markdown('<div class="side-label">⚙️ Retrieval</div>', unsafe_allow_html=True)
    top_k = st.slider("Top-K chunks", 1, 8, 4, help="Number of chunks passed to the LLM.")
    use_hybrid = st.toggle("Hybrid search (BM25 + vectors)", value=True,
                           help="Fuses keyword and semantic rankings with Reciprocal Rank Fusion.")
    use_rewrite = st.toggle("Rewrite follow-up questions", value=True,
                            help="Uses the chat history to turn follow-ups into standalone questions.")

    st.divider()
    if st.button("🫧 Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ── Main ──────────────────────────────────────────────────────
st.markdown(
    '<div class="hero">'
    '<div class="pill">🌿 Sustainable & Slow Fashion AI</div>'
    '<div class="ttl">Atelier Éco — Circular Fashion Assistant 🎀</div>'
    '<div class="sub">Answers come strictly from your indexed EU sustainability & textile law documents, with verified file and page citations.</div>'
    '</div>',
    unsafe_allow_html=True,
)

for msg in st.session_state.messages:
    avatar = "🎀" if msg["role"] == "user" else "🌸"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_assistant_extras(msg)

user_query = st.chat_input("Ask about textile waste, EU laws, circular fashion... ✨")

if not st.session_state.messages and not user_query:
    st.caption("✨ Try asking one of these:")
    cols = st.columns(len(EXAMPLE_QUESTIONS))
    for col, question in zip(cols, EXAMPLE_QUESTIONS):
        if col.button(f"🌷 {question}", use_container_width=True):
            st.session_state.pending_query = question
            st.rerun()

user_query = user_query or st.session_state.pop("pending_query", None)

if user_query:
    history = st.session_state.messages.copy()
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user", avatar="🎀"):
        st.markdown(user_query)

    with st.chat_message("assistant", avatar="🌸"):
        try:
            with st.spinner("🌸 Searching your sustainable fashion archives..."):
                start = time.time()
                search_query = rewrite_query(user_query, history) if use_rewrite else user_query
                retrieved_chunks = store.retrieve(
                    search_query, top_k=top_k, sources=selected_sources or None, hybrid=use_hybrid
                )
                retrieval_time = time.time() - start

            start = time.time()
            answer = st.write_stream(stream_answer(search_query, retrieved_chunks))
            generation_time = time.time() - start
        except Exception as e:
            st.error(f"Something went wrong: {e}")
            st.stop()

        msg = {
            "role": "assistant",
            "content": answer,
            "question": user_query,
            "search_query": search_query,
            "sources": get_unique_sources(answer, retrieved_chunks),
            "chunks": retrieved_chunks,
            "timing": {"retrieval": retrieval_time, "generation": generation_time},
        }
        render_assistant_extras(msg)

    st.session_state.messages.append(msg)