import os
import time
import streamlit as st

from src.loader import load_pdfs_from_folder
from src.chunker import chunk_documents
from src.vector_store import VectorStore
from src.generator import generate_answer

# ─────────────────────────────────────────────────────────────
# PASTEL THEME — Sustainable & Slow Fashion RAG Assistant
# Soft sage, blush, lavender & cream palette
# ─────────────────────────────────────────────────────────────

PASTEL_CSS = """
<style>
/* ---------- Root / background ---------- */
:root {
    --sage:       #a7c4a0;
    --sage-deep:  #6f8f6a;
    --mint:       #d4e8cf;
    --blush:      #f6d9da;
    --blush-deep: #d98a8f;
    --lavender:   #e2d4ee;
    --lav-deep:   #9b7fbf;
    --cream:      #fbf6ef;
    --sand:       #f3ead9;
    --ink:        #4a4a3f;
    --ink-soft:   #6b6b5e;
}

.stApp {
    background:
        radial-gradient(1200px 600px at 85% -5%, var(--lavender) 0%, transparent 55%),
        radial-gradient(1000px 500px at -10% 100%, var(--mint) 0%, transparent 55%),
        linear-gradient(180deg, var(--cream) 0%, var(--sand) 100%);
    color: var(--ink);
}

/* ---------- Typography ---------- */
h1, h2, h3, h4 {
    color: var(--sage-deep) !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em;
}
p, li, span, div {
    color: var(--ink);
}

/* ---------- Hero banner ---------- */
.hero-card {
    background: linear-gradient(135deg, #ffffff 0%, #f3f9ef 100%);
    border: 1px solid #e3eedd;
    border-radius: 22px;
    padding: 22px 28px;
    box-shadow: 0 8px 24px rgba(111, 143, 106, 0.10);
    margin-bottom: 8px;
}
.hero-card .ttl {
    font-size: 1.9rem;
    font-weight: 800;
    color: var(--sage-deep);
}
.hero-card .sub {
    font-size: 0.98rem;
    color: var(--ink-soft);
    margin-top: 4px;
}
.pill {
    display: inline-block;
    background: var(--mint);
    color: var(--sage-deep);
    font-size: 0.72rem;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 999px;
    margin-right: 6px;
}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #ffffff 0%, #f7f1e6 100%);
    border-right: 1px solid #ecdfca;
}
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    color: var(--sage-deep) !important;
}

.side-card {
    background: #ffffff;
    border: 1px solid #ece4d2;
    border-radius: 14px;
    padding: 12px 14px;
    margin: 8px 0;
    box-shadow: 0 3px 10px rgba(0,0,0,0.04);
}
.side-stat {
    font-size: 1.6rem;
    font-weight: 800;
    color: var(--lav-deep);
}

/* ---------- Chat bubbles ---------- */
[data-testid="stChatMessage"] {
    border-radius: 16px !important;
    padding: 14px 16px !important;
    margin-bottom: 14px !important;
    border: 1px solid transparent;
}

/* User — blush */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background: linear-gradient(135deg, #fdeced 0%, #f8e2e4 100%);
    border-color: #f0d3d6;
}
/* Assistant — sage/mint */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
    background: linear-gradient(135deg, #eef7ea 0%, #e3f0dc 100%);
    border-color: #d4e3cb;
}

/* Chat avatar circles */
[data-testid="chatAvatarIcon-user"] {
    background: var(--blush-deep) !important;
    color: #fff !important;
}
[data-testid="chatAvatarIcon-assistant"] {
    background: var(--sage-deep) !important;
    color: #fff !important;
}

/* ---------- Sources card ---------- */
.src-card {
    background: linear-gradient(135deg, #f1e9f8 0%, #e8daf5 100%);
    border: 1px solid #d8c5ea;
    border-radius: 14px;
    padding: 10px 14px;
    margin-top: 8px;
}
.src-card .src-item {
    background: #ffffff;
    border: 1px solid #e0d4ef;
    border-radius: 8px;
    padding: 4px 9px;
    margin: 4px 0;
    font-size: 0.85rem;
    color: var(--lav-deep);
    font-weight: 600;
}

/* ---------- Chunk / diagnostic card ---------- */
.chunk-card {
    background: #ffffff;
    border: 1px solid #e8e0cf;
    border-left: 4px solid var(--sage);
    border-radius: 10px;
    padding: 10px 12px;
    margin: 8px 0;
}
.chunk-card .meta {
    font-size: 0.78rem;
    color: var(--ink-soft);
}
.chunk-card .sim {
    background: var(--mint);
    color: var(--sage-deep);
    font-weight: 700;
    padding: 1px 7px;
    border-radius: 999px;
    font-size: 0.72rem;
}

/* ---------- Expander ---------- */
details {
    background: #ffffffcc !important;
    border: 1px solid #ece4d2 !important;
    border-radius: 12px !important;
}
summary {
    color: var(--sage-deep) !important;
    font-weight: 600;
}

/* ---------- Buttons ---------- */
.stButton > button {
    background: linear-gradient(135deg, var(--blush) 0%, #f1c2c5 100%);
    color: #7a3b3f !important;
    border: none;
    border-radius: 12px;
    font-weight: 700;
    box-shadow: 0 4px 12px rgba(217, 138, 143, 0.25);
    transition: transform .15s ease, box-shadow .15s ease;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 16px rgba(217, 138, 143, 0.35);
}

/* ---------- Slider ---------- */
[data-testid="stSlider"] .st-emotion-cache-v0khq { color: var(--sage-deep); }

/* ---------- Spinner ---------- */
.stSpinner > div {
    border-top-color: var(--sage-deep) !important;
}

/* ---------- Scrollbar ---------- */
::-webkit-scrollbar { width: 10px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb {
    background: #c9d9bf;
    border-radius: 999px;
}
::-webkit-scrollbar-thumb:hover { background: var(--sage); }

/* ---------- Chat input ---------- */
[data-testid="stChatInput"] textarea {
    border-radius: 14px !important;
    border: 1px solid #d9e0cc !important;
    background: #ffffff !important;
}
</style>
"""

# 1. Page Configuration
st.set_page_config(
    page_title="Sustainable & Slow Fashion RAG Assistant",
    page_icon="🌿",
    layout="wide",
)

# Inject pastel theme
st.markdown(PASTEL_CSS, unsafe_allow_html=True)


# 2. Initialize & Cache VectorStore (runs once, even across Streamlit reruns)
@st.cache_resource
def init_vector_store() -> VectorStore:
    store = VectorStore(persist_dir="chroma_db")
    if store.collection.count() == 0:
        pages = load_pdfs_from_folder("data")
        chunks = chunk_documents(pages, chunk_size=800, chunk_overlap=150)
        store.index_chunks(chunks)
    return store


def get_unique_sources(retrieved_chunks: list[dict]) -> list[str]:
    """Extracts unique 'filename (Page X)' citations in order of relevance."""
    seen = set()
    sources = []
    for chunk in retrieved_chunks:
        label = f"{chunk['source']} — Page {chunk['page']}"
        if label not in seen:
            seen.add(label)
            sources.append(label)
    return sources


def render_sources(sources: list[str]) -> None:
    """Pretty lavender source cards."""
    if not sources:
        return
    html = '<div class="src-card"><div style="font-weight:700; color:#7a5b9e;">📌 Sources Used</div>'
    for src in sources:
        html += f'<div class="src-item">{src}</div>'
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)


def render_chunks(chunks: list[dict], latency: float) -> None:
    """Pretty diagnostic chunk cards inside an expander."""
    with st.expander("🔍 Diagnostic Mode: Inspect Retrieved Chunks"):
        st.caption(f"⏱️ Response time: {latency:.2f}s · Top-K: {len(chunks)}")
        for idx, chunk in enumerate(chunks, start=1):
            sim = chunk.get("similarity", 0)
            try:
                sim_str = f"{float(sim):.3f}"
            except (TypeError, ValueError):
                sim_str = str(sim)
            header = (
                f'<div class="chunk-card">'
                f'<div class="meta"><b>Chunk {idx}</b> · `{chunk["source"]}` · Page {chunk["page"]} '
                f'· <span class="sim">sim {sim_str}</span></div>'
                f'</div>'
            )
            st.markdown(header, unsafe_allow_html=True)
            st.info(chunk["text"])


# Load VectorStore
store = init_vector_store()

# 3. Sidebar: Controls & Corpus Info
with st.sidebar:
    st.markdown("## 🌿 RAG Configuration")

    st.markdown('<div class="side-card">', unsafe_allow_html=True)
    top_k = st.slider(
        "Top-K Retrieved Chunks",
        min_value=1,
        max_value=8,
        value=4,
        help="Number of most relevant document chunks passed to the LLM.",
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.divider()
    st.markdown("### 📚 Indexed Corpus")
    pdf_count = 0
    if os.path.exists("data"):
        pdf_files = sorted([f for f in os.listdir("data") if f.lower().endswith(".pdf")])
        pdf_count = len(pdf_files)

        st.markdown('<div class="side-card">', unsafe_allow_html=True)
        for pdf in pdf_files:
            st.markdown(f"📄 `{pdf}`")
        st.markdown("</div>", unsafe_allow_html=True)

    chunk_count = store.collection.count()
    st.markdown(
        f'<div class="side-card">'
        f'<div style="color:#6b6b5e; font-size:.85rem;">Total indexed chunks</div>'
        f'<div class="side-stat">{chunk_count}</div>'
        f'<div style="color:#6b6b5e; font-size:.8rem;">across {pdf_count} PDF document(s)</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.divider()
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# 4. Main Header — hero banner
st.markdown(
    '<div class="hero-card">'
    '<div class="ttl">🌿 Sustainable & Slow Fashion Assistant</div>'
    '<div class="sub">'
    '<span class="pill">EU textile laws</span>'
    '<span class="pill">Fast fashion impact</span>'
    '<span class="pill">Circular economy</span>'
    '<span class="pill">Slow fashion</span>'
    '<br/>Ask grounded questions — every answer cites its source page.'
    '</div>'
    '</div>',
    unsafe_allow_html=True,
)

# 5. Initialize Session Conversation History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display all previous messages in the session
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant":
            if msg.get("sources"):
                render_sources(msg["sources"])
            if msg.get("chunks"):
                render_chunks(msg["chunks"], msg.get("latency", 0.0))

# 6. Chat Input & RAG Execution
if user_query := st.chat_input("Ask a question about sustainable & slow fashion..."):
    # Show user message and save to history
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    # Generate and display assistant response
    with st.chat_message("assistant"):
        with st.spinner("🍃 Searching documents and generating a grounded answer..."):
            start_time = time.time()

            # Stage 6: Retrieval
            retrieved_chunks = store.retrieve(user_query, top_k=top_k)

            # Stages 7 & 8: Context Augmentation & Answer Generation
            answer = generate_answer(user_query, retrieved_chunks)
            latency = time.time() - start_time

            # Check if the assistant refused due to insufficient information
            is_insufficient = "do not contain enough information" in answer.lower()
            sources = [] if is_insufficient else get_unique_sources(retrieved_chunks)

        st.markdown(answer)

        if sources:
            render_sources(sources)

        render_chunks(retrieved_chunks, latency)

    # Save assistant response + metadata to session history
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "chunks": retrieved_chunks,
        "latency": latency,
    })