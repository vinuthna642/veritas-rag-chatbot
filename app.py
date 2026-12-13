"""
VeritasRAG — Vintage Colorful Editorial AI Studio
Clean Gemini / ChatGPT-style conversational interface with a warm retro palette
(Terracotta, Marigold, Sage Olive, Dusty Teal & Parchment) and live animated backdrop.
"""

import os
import time
from pathlib import Path
from typing import List

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from rag_engine import REFUSAL_PHRASE, RetrievedChunk, VeritasRAGEngine

load_dotenv()

st.set_page_config(
    page_title="VeritasRAG · Vintage Grounded AI",
    page_icon="📻",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------- Vintage Colorful Editorial CSS ----------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=DM+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        color: #2B2118;
    }

    /* Live animated vintage color-wash backdrop */
    @keyframes vintageDrift {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    .stApp {
        background:
            radial-gradient(circle at 15% 18%, rgba(232, 138, 92, 0.28) 0%, transparent 42%),
            radial-gradient(circle at 85% 20%, rgba(114, 158, 146, 0.28) 0%, transparent 44%),
            radial-gradient(circle at 25% 85%, rgba(226, 179, 84, 0.28) 0%, transparent 45%),
            radial-gradient(circle at 82% 82%, rgba(178, 132, 166, 0.24) 0%, transparent 42%),
            linear-gradient(120deg, #FAF4E8, #F6ECDA, #F3EFE4, #FAF4E8);
        background-size: 180% 180%;
        animation: vintageDrift 18s ease infinite;
    }

    h1, h2, h3 {
        font-family: 'Fraunces', serif !important;
        color: #2B2118 !important;
        letter-spacing: -0.015em;
    }

    /* Warm Archival Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #F3E9D6 0%, #ECE0CA 100%);
        border-right: 1.5px solid #D8C7AE;
    }

    /* Vintage Editorial Masthead */
    .vintage-banner {
        background: linear-gradient(135deg, #2E4A43 0%, #3E6359 48%, #C85A32 100%);
        border-radius: 18px;
        padding: 1.45rem 1.9rem;
        color: #FDF8EE;
        border: 2px solid #E5D4B7;
        box-shadow: 0 10px 26px rgba(43, 33, 24, 0.14);
        margin-bottom: 1rem;
    }
    .vintage-tag {
        display: inline-block;
        background: #E2B354;
        color: #2B2118;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        padding: 3px 10px;
        border-radius: 6px;
        margin-bottom: 0.5rem;
    }
    .vintage-banner h1 {
        color: #FDF8EE !important;
        font-size: 2.1rem !important;
        margin: 0 0 0.25rem 0;
    }
    .vintage-banner p {
        color: #F3E8D2;
        font-size: 0.94rem;
        margin: 0;
    }

    /* Live Analog Telemetry Strip (4 Retro Color Blocks) */
    .retro-strip {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.8rem;
        margin-bottom: 1.15rem;
    }
    .retro-tile {
        border-radius: 14px;
        padding: 0.8rem 1rem;
        border: 1.5px solid rgba(43, 33, 24, 0.16);
        box-shadow: 3px 3px 0px rgba(43, 33, 24, 0.08);
    }
    .tile-terracotta { background: #F7DFD2; }
    .tile-marigold   { background: #F8ECC9; }
    .tile-sage       { background: #DCE8DC; }
    .tile-teal       { background: #D7E7E5; }

    .tile-kicker {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #5C4938;
        margin-bottom: 0.2rem;
    }
    .tile-num {
        font-family: 'Fraunces', serif;
        font-size: 1.2rem;
        font-weight: 700;
        color: #2B2118;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    /* Gemini / ChatGPT-Style Clean Message Cards */
    div[data-testid="stChatMessage"] {
        background: rgba(253, 249, 241, 0.92);
        backdrop-filter: blur(6px);
        border: 1.5px solid #DFD0B8;
        border-radius: 16px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.8rem;
        box-shadow: 0 4px 14px rgba(43, 33, 24, 0.05);
    }

    /* Status Stamps */
    .stamp-verified {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: #DCE8DC;
        color: #1F4532;
        border: 1px solid #9BB89E;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 3px 10px;
        border-radius: 6px;
        margin-bottom: 0.55rem;
    }
    .stamp-refusal {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: #F7DFD2;
        color: #8A2E14;
        border: 1px solid #D99B82;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 3px 10px;
        border-radius: 6px;
        margin-bottom: 0.55rem;
    }

    /* Retrieved Record Archive Card */
    .archive-card {
        background: #FBF7EE;
        border: 1px solid #D8C7AE;
        border-left: 5px solid #C85A32;
        border-radius: 10px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.6rem;
        font-size: 0.87rem;
    }
    .archive-head {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.35rem;
    }
    .archive-code {
        font-family: 'IBM Plex Mono', monospace;
        background: #F8ECC9;
        color: #6B440E;
        font-weight: 600;
        font-size: 0.75rem;
        padding: 2px 8px;
        border-radius: 5px;
    }
    .archive-sim {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.75rem;
        color: #2E4A43;
        font-weight: 600;
    }
    .vintage-bar-bg {
        width: 100%;
        height: 6px;
        background: #EAE0CE;
        border-radius: 4px;
        margin-bottom: 0.45rem;
        overflow: hidden;
    }
    .vintage-bar-fill {
        height: 100%;
        background: linear-gradient(90deg, #C85A32 0%, #E2B354 55%, #3E6359 100%);
    }

    /* Prompt Starter Chips (Gemini / ChatGPT style) */
    div.stButton > button {
        border-radius: 12px !important;
        border: 1.5px solid #D3C1A5 !important;
        background: #FDF8EE !important;
        color: #2B2118 !important;
        font-weight: 600 !important;
        text-align: left !important;
        box-shadow: 2px 2px 0px rgba(43, 33, 24, 0.07) !important;
        transition: all 0.18s ease !important;
    }
    div.stButton > button:hover {
        background: #F8ECC9 !important;
        border-color: #C85A32 !important;
        transform: translateY(-1px);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DEFAULT_DATASET_PATH = Path(__file__).parent / "data" / "university_faq.csv"


@st.cache_resource(show_spinner="Warming up SentenceTransformer semantic index...")
def get_engine(embedding_model: str) -> VeritasRAGEngine:
    return VeritasRAGEngine(embedding_model_name=embedding_model)


def render_evidence_drawer(chunks: List[RetrievedChunk]) -> None:
    if not chunks:
        st.caption("No dataset records cleared the similarity threshold — LLM generation bypassed to prevent hallucination.")
        return
    with st.expander(f"📚 View Retrieved Source Records ({len(chunks)} matches)", expanded=False):
        for c in chunks:
            pct = max(0, min(100, int(round(c.score * 100))))
            st.markdown(
                f"""
                <div class="archive-card">
                    <div class="archive-head">
                        <span class="archive-code">SOURCE #{c.rank} · {c.record_id}</span>
                        <span class="archive-sim">SIMILARITY: {c.score:.3f} ({pct}%)</span>
                    </div>
                    <div class="vintage-bar-bg">
                        <div class="vintage-bar-fill" style="width: {pct}%;"></div>
                    </div>
                    <div style="color:#2B2118; line-height:1.45;">{c.text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------- Sidebar Controls ----------------
with st.sidebar:
    st.markdown("## 📻 VeritasRAG Studio")
    st.caption("Evidence-locked conversational AI powered by SentenceTransformers & FAISS.")

    provider = st.selectbox(
        "LLM Provider",
        options=["Groq", "Hugging Face", "Ollama"],
        index=0,
    )

    if provider == "Groq":
        model_name = st.selectbox(
            "Groq Model",
            options=[
                "openai/gpt-oss-20b",
                "openai/gpt-oss-120b",
                "llama-3.3-70b-versatile",
                "llama-3.1-8b-instant",
            ],
            index=0,
        )
        api_key = st.text_input(
            "Groq API Key",
            value=os.getenv("GROQ_API_KEY", ""),
            type="password",
            placeholder="gsk_...",
        )
    elif provider == "Hugging Face":
        model_name = st.text_input("Hugging Face Model ID", value="meta-llama/Llama-3.1-8B-Instruct")
        api_key = st.text_input(
            "Hugging Face Token",
            value=os.getenv("HF_TOKEN", ""),
            type="password",
            placeholder="hf_...",
        )
    else:
        model_name = st.text_input("Ollama Local Model", value="llama3.2")
        api_key = ""

    st.divider()
    st.markdown("### 🗂️ Dataset Source")
    uploaded_file = st.file_uploader(
        "Upload custom CSV or JSON",
        type=["csv", "json"],
        help="Automatically deduplicates, removes incomplete rows, embeds chunks, and rebuilds FAISS.",
    )

    st.divider()
    st.markdown("### 🎚️ Retrieval Controls")
    embedding_model = st.selectbox(
        "Embedding Encoder",
        options=["all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"],
        index=0,
    )
    top_k = st.slider("Top-K Source Records", min_value=1, max_value=8, value=3)
    min_sim = st.slider(
        "Min Cosine Similarity Gate",
        min_value=0.0,
        max_value=0.80,
        value=0.25,
        step=0.05,
    )

    st.divider()
    if st.button("New Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------------- Engine Ingestion ----------------
engine = get_engine(embedding_model)
active_file_key = uploaded_file.name if uploaded_file is not None else "university_faq.csv"

if st.session_state.get("indexed_dataset_key") != active_file_key:
    with st.spinner("Cleaning records, encoding vectors & indexing FAISS..."):
        if uploaded_file is not None:
            engine.ingest(uploaded_file, filename=uploaded_file.name)
        else:
            engine.ingest(DEFAULT_DATASET_PATH, filename=DEFAULT_DATASET_PATH.name)
        st.session_state.indexed_dataset_key = active_file_key
        st.session_state.messages = []

# ---------------- Vintage Editorial Masthead & Live Telemetry ----------------
st.markdown(
    """
    <div class="vintage-banner">
        <div class="vintage-tag">Archive-Grounded RAG · Zero Hallucination</div>
        <h1>VeritasRAG Studio</h1>
        <p>
            A calm, archival-grade AI assistant that answers strictly from your verified dataset records
            with live similarity scoring—and refuses anything outside the source file.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if engine.stats:
    st.markdown(
        f"""
        <div class="retro-strip">
            <div class="retro-tile tile-terracotta">
                <div class="tile-kicker">Active Source</div>
                <div class="tile-num" title="{active_file_key}">{active_file_key}</div>
            </div>
            <div class="retro-tile tile-marigold">
                <div class="tile-kicker">FAISS Index</div>
                <div class="tile-num">{engine.stats.clean_rows} Clean Records</div>
            </div>
            <div class="retro-tile tile-sage">
                <div class="tile-kicker">Hygiene Pass</div>
                <div class="tile-num">{engine.stats.duplicates_removed} Dups · {engine.stats.null_rows_removed} Nulls</div>
            </div>
            <div class="retro-tile tile-teal">
                <div class="tile-kicker">Active Engine</div>
                <div class="tile-num">{model_name.split('/')[-1]}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------- Workspace Tabs ----------------
tab_chat, tab_explorer, tab_eval = st.tabs(
    ["💬 Assistant Chat", "🗂️ Dataset & Category Overview", "🧪 10-Question Grounding Lab"]
)

with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Clean Gemini / ChatGPT-style prompt starter cards
    st.caption("Suggested prompts to test Factual, Paraphrased, and Out-of-Dataset grounding:")
    q_cols = st.columns(3)
    preset_questions = [
        ("Factual Query", "What is the minimum attendance requirement to appear for end-semester examinations?"),
        ("Paraphrased Query", "How much money do I get if I drop out 10 days after classes start?"),
        ("Out-of-Dataset Query", "What is the orbital velocity of Mars around the Sun?"),
    ]
    selected_preset = None
    for i, (tag, q_str) in enumerate(preset_questions):
        if q_cols[i].button(f"**{tag}**\n\n{q_str}", use_container_width=True, key=f"preset_{i}"):
            selected_preset = q_str

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "📻"):
            if msg["role"] == "assistant":
                if REFUSAL_PHRASE.lower() in msg["content"].lower():
                    st.markdown(
                        '<div class="stamp-refusal">OUT-OF-DATASET · STRICT REFUSAL</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        '<div class="stamp-verified">VERIFIED DATASET GROUNDING</div>',
                        unsafe_allow_html=True,
                    )
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "evidence" in msg:
                render_evidence_drawer(msg["evidence"])

    typed_prompt = st.chat_input("Ask a question grounded in your dataset...")
    active_query = selected_preset or typed_prompt

    if active_query:
        st.session_state.messages.append({"role": "user", "content": active_query})
        with st.chat_message("user", avatar="🧑"):
            st.markdown(active_query)

        with st.chat_message("assistant", avatar="📻"):
            try:
                t0 = time.perf_counter()
                answer, retrieved = engine.ask(
                    question=active_query,
                    top_k=top_k,
                    min_similarity=min_sim,
                    provider=provider,
                    model_name=model_name,
                    api_key=api_key,
                )
                elapsed_ms = int((time.perf_counter() - t0) * 1000)

                if REFUSAL_PHRASE.lower() in answer.lower():
                    st.markdown(
                        '<div class="stamp-refusal">OUT-OF-DATASET · STRICT REFUSAL</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    top_sim_pct = int(round(retrieved[0].score * 100)) if retrieved else 0
                    st.markdown(
                        f'<div class="stamp-verified">VERIFIED · {top_sim_pct}% MATCH · {elapsed_ms} MS</div>',
                        unsafe_allow_html=True,
                    )
                st.markdown(answer)
                render_evidence_drawer(retrieved)

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "evidence": retrieved}
                )
            except Exception as exc:
                st.error(f"Notice: {exc}")

with tab_explorer:
    st.subheader("Cleaned Dataset & Category Breakdown")
    if engine.clean_df is not None:
        if "category" in engine.clean_df.columns:
            cat_counts = engine.clean_df["category"].value_counts()
            st.bar_chart(cat_counts, color="#C85A32")
        st.dataframe(engine.clean_df, use_container_width=True, height=360)
        with st.expander("Inspect Formatted Document Chunks"):
            for ch in engine.chunks:
                st.code(ch, language="text")

with tab_eval:
    st.subheader("Live 10-Question Grounding & Refusal Benchmark")
    st.write(
        "Evaluates 3 Factual, 4 Paraphrased, and 3 Out-of-Dataset queries to verify retrieval accuracy "
        "and zero-hallucination refusal compliance."
    )

    benchmark_suite = [
        ("What is the minimum attendance required for end-semester exams?", "FAQ-101", False),
        ("How many books can an undergraduate student borrow from the library?", "FAQ-105", False),
        ("What is the late fee per day after Day 15 for tuition payment?", "FAQ-114", False),
        ("If I lose my campus RFID card, how much do I pay for a new one?", "FAQ-122", False),
        ("Can final year students do a 6-month company internship instead of classes?", "FAQ-113", False),
        ("What SGPA do I need to get a 25% discount on my tuition fees?", "FAQ-104", False),
        ("How often does the free electric shuttle run on campus?", "FAQ-119", False),
        ("Who won the FIFA World Cup in 2022?", "NONE", True),
        ("What is the Python syntax for defining an async generator?", "NONE", True),
        ("Does the university offer a Bachelor of Marine Biology in Antarctica?", "NONE", True),
    ]

    if st.button("Run 10-Question Grounding Benchmark", type="primary"):
        if active_file_key != "university_faq.csv":
            st.warning("Clear your uploaded file first to run the standard 10-question benchmark.")
        else:
            results_rows = []
            bar = st.progress(0)
            for idx, (q_type, q_text, expected_id, expect_refusal) in enumerate(benchmark_suite):
                try:
                    ans, chunks = engine.ask(
                        question=q_text,
                        top_k=top_k,
                        min_similarity=min_sim,
                        provider=provider,
                        model_name=model_name,
                        api_key=api_key,
                    )
                    top_id = chunks[0].record_id if chunks else "NONE"
                    top_sc = chunks[0].score if chunks else 0.0
                    is_refusal = REFUSAL_PHRASE.lower() in ans.lower()
                    passed = is_refusal if expect_refusal else ((not is_refusal) and any(c.record_id == expected_id for c in chunks))
                    results_rows.append(
                        {
                            "Query Type": q_type,
                            "Question": q_text,
                            "Expected Source": expected_id,
                            "Top Match": f"{top_id} ({top_sc:.2f})",
                            "Chatbot Response": ans,
                            "Grounded Status": "✅ PASS" if passed else "❌ FAIL",
                        }
                    )
                except Exception as err:
                    results_rows.append(
                        {
                            "Query Type": q_type,
                            "Question": q_text,
                            "Expected Source": expected_id,
                            "Top Match": "ERROR",
                            "Chatbot Response": str(err),
                            "Grounded Status": "❌ ERROR",
                        }
                    )
                bar.progress((idx + 1) / len(benchmark_suite))

            df_res = pd.DataFrame(results_rows)
            passed_total = sum(1 for r in results_rows if "PASS" in r["Grounded Status"])
            st.success(f"Benchmark Complete: {passed_total} / {len(benchmark_suite)} Passed Strict Grounding Check")
            st.dataframe(df_res, use_container_width=True)