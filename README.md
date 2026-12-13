# 🌿 VeritasRAG Studio — Evidence-Grounded Dataset Chatbot

> **A strict, hallucination-free Retrieval-Augmented Generation (RAG) chatbot built with Python, Pandas, SentenceTransformers, FAISS, Streamlit, and Groq / Hugging Face / Ollama.**

VeritasRAG answers user questions **exclusively** from a supplied CSV or JSON dataset. Whenever a question cannot be verified from the retrieved dataset records, the system refuses to speculate and responds strictly with:
> `"I could not find this information in the provided dataset."`

---

## ✨ Key Architectural Highlights

1. **Automated Data Hygiene Pipeline (`rag_engine.py`):**
   - Ingests `.csv` and `.json` files via **Pandas**.
   - Automatically strips whitespace, normalizes missing values, removes duplicate records, and drops incomplete rows while reporting exact cleaning metrics in the UI.
2. **Semantic Vector Indexing (`SentenceTransformers` + `FAISS`):**
   - Converts each cleaned dataset row into a structured key-value document chunk.
   - Encodes chunks with L2-normalized embeddings (`all-MiniLM-L6-v2` or `BAAI/bge-small-en-v1.5`) and indexes them in **FAISS `IndexFlatIP`** for exact cosine similarity retrieval.
3. **Dual-Layer Anti-Hallucination Defense:**
   - **Threshold Gate:** Rejects queries whose maximum cosine similarity falls below a configurable threshold (`0.25` default).
   - **Strict Grounding Prompt (`temperature=0.0`):** Instructs the LLM to rely solely on the injected Top-K records and output inline record citations (`[FAQ-101]`).
4. **Verifiable Evidence Drawer & Live Evaluation Lab (`app.py`):**
   - Displays a **Grounded vs. Out-of-Dataset Refusal** badge on every reply.
   - Includes an expandable **Evidence Drawer** showing retrieved source rows and cosine similarity percentages.
   - Supports **custom CSV/JSON uploads**, **3 LLM backends** (Groq, Hugging Face Inference Router, local Ollama), and a **1-click 10-question benchmark tab**.

---

## 🏗️ System Architecture

```text
┌─────────────────────┐     ┌──────────────────────────┐     ┌────────────────────────┐
│  CSV / JSON Dataset │ ──▶ │ Pandas Cleaning & Chunking│ ──▶ │ SentenceTransformers   │
└─────────────────────┘     └──────────────────────────┘     │ (all-MiniLM-L6-v2)     │
                                                              └───────────┬────────────┘
                                                                          ▼
┌─────────────────────┐     ┌──────────────────────────┐     ┌────────────────────────┐
│  Streamlit UI +     │ ◀── │ Grounded LLM Generation  │ ◀── │ FAISS Vector Index     │
│  Evidence Drawer    │     │ (Groq / HF / Ollama)     │     │ (Top-K Cosine Search)  │
└─────────────────────┘     └──────────────────────────┘     └────────────────────────┘
```

---

## 📁 Repository Structure

```text
veritas_rag_chatbot/
├── app.py                     # Streamlit chat UI, dataset explorer & live benchmark lab
├── rag_engine.py              # Core RAG engine (cleaning, chunking, FAISS, LLM routing)
├── evaluate.py                # Standalone CLI test runner for generating test_results.csv
├── requirements.txt           # Python dependencies
├── .env.example               # Environment variable template for API keys
├── .gitignore                 # Git ignore rules
├── .streamlit/
│   └── config.toml            # Custom Warm Botanical Editorial UI theme
├── data/
│   └── university_faq.csv     # Primary University Policies & Campus FAQ dataset
└── docs/
    ├── TEST_REPORT.md         # Complete 10-question grounding & evaluation report
    └── screenshots/           # Place working UI screenshots here
```

---

## 🚀 Quickstart & Local Setup

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/veritas-rag-chatbot.git
cd veritas-rag-chatbot
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Your LLM API Key
Copy `.env.example` to `.env` and add your free **Groq API Key** (from [console.groq.com](https://console.groq.com/keys)) or **Hugging Face Token**:
```bash
cp .env.example .env
```
*(Alternatively, you can paste your API key directly into the Streamlit sidebar at runtime, or select **Ollama** to run 100% locally.)*

### 4. Launch the Streamlit Application
```bash
streamlit run app.py
```

### 5. Run the CLI Evaluation Suite (Optional)
```bash
python evaluate.py
```

---

## 🧪 Evaluation & Test Report

See [`docs/TEST_REPORT.md`](docs/TEST_REPORT.md) for the full 10-question evaluation table covering factual queries, paraphrased queries, and out-of-dataset refusal verification.
