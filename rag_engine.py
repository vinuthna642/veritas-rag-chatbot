"""
VeritasRAG Engine — Strict Grounded Retrieval-Augmented Generation Core
Handles dataset ingestion, cleaning, chunking, Sentence-Transformer embeddings,
FAISS L2/Cosine indexing, Top-k retrieval, and grounded LLM generation via Groq, Hugging Face, or Ollama.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
import pandas as pd
import requests
from sentence_transformers import SentenceTransformer

REFUSAL_PHRASE = "I could not find this information in the provided dataset."

STRICT_SYSTEM_PROMPT = (
    "You are VeritasRAG, a strict, evidence-grounded dataset assistant.\n"
    "CRITICAL RULES (MUST FOLLOW WITHOUT EXCEPTION):\n"
    "1. Answer using ONLY the retrieved context provided below.\n"
    "2. Do NOT use outside knowledge, general world facts, assumptions, or extrapolations.\n"
    "3. If the retrieved context does not explicitly contain the answer to the user's question, "
    "you MUST respond with the exact sentence:\n"
    f'"{REFUSAL_PHRASE}"\n'
    "4. Do not invent numbers, policies, dates, or names.\n"
    "5. When answering from the context, be concise, accurate, and cite the source record IDs "
    "(e.g., [FAQ-101] or [Row 1]) inline."
)


@dataclass
class RetrievedChunk:
    rank: int
    record_id: str
    score: float  # Cosine similarity in [0, 1]
    text: str
    metadata: Dict[str, Any]


@dataclass
class DatasetStats:
    raw_rows: int
    duplicates_removed: int
    null_rows_removed: int
    clean_rows: int
    columns: List[str]


class VeritasRAGEngine:
    """End-to-end RAG pipeline backed by SentenceTransformers + FAISS."""

    def __init__(self, embedding_model_name: str = "all-MiniLM-L6-v2") -> None:
        self.embedding_model_name = embedding_model_name
        self.embedder = SentenceTransformer(embedding_model_name)
        self.index: Optional[faiss.IndexFlatIP] = None
        self.chunks: List[str] = []
        self.records_meta: List[Dict[str, Any]] = []
        self.clean_df: Optional[pd.DataFrame] = None
        self.stats: Optional[DatasetStats] = None

    @staticmethod
    def load_and_clean_dataset(
        file_source: Any, filename: str = "dataset.csv"
    ) -> Tuple[pd.DataFrame, DatasetStats]:
        """Load CSV or JSON, drop exact duplicates, remove rows with critical nulls, and normalize text."""
        lower_name = filename.lower()
        if lower_name.endswith(".csv"):
            try:
                df = pd.read_csv(file_source)
            except pd.errors.ParserError:
                if hasattr(file_source, "seek"):
                    file_source.seek(0)
                df = pd.read_csv(file_source, engine="python", on_bad_lines="skip")
        elif lower_name.endswith(".json"):
            if hasattr(file_source, "read"):
                raw = json.load(file_source)
            else:
                with open(file_source, "r", encoding="utf-8") as fp:
                    raw = json.load(fp)
            if isinstance(raw, dict):
                # Support {"records": [...]} or {"data": [...]} wrappers
                for key in ("records", "data", "items", "faqs", "rows"):
                    if key in raw and isinstance(raw[key], list):
                        raw = raw[key]
                        break
            df = pd.DataFrame(raw)
        else:
            raise ValueError("Unsupported dataset format. Please supply a .csv or .json file.")

        raw_count = len(df)
        # Strip whitespace on string columns and treat empty strings as NaN
        for col in df.select_dtypes(include=["object", "string"]).columns:
            df[col] = df[col].astype(str).str.strip()
            df.loc[df[col].isin(["", "nan", "None", "null", "NaN"]), col] = np.nan

        # 1. Remove duplicate rows
        df_dedup = df.drop_duplicates().copy()
        dups_removed = raw_count - len(df_dedup)

        # 2. Remove rows where >50% of columns are null or core text columns are missing
        thresh = max(1, int(np.ceil(len(df_dedup.columns) * 0.6)))
        df_clean = df_dedup.dropna(thresh=thresh).copy()
        for critical_col in ("question", "answer", "text", "content", "description"):
            if critical_col in df_clean.columns:
                df_clean = df_clean.dropna(subset=[critical_col])

        df_clean = df_clean.fillna("N/A").reset_index(drop=True)
        nulls_removed = len(df_dedup) - len(df_clean)

        stats = DatasetStats(
            raw_rows=raw_count,
            duplicates_removed=dups_removed,
            null_rows_removed=nulls_removed,
            clean_rows=len(df_clean),
            columns=list(df_clean.columns),
        )
        return df_clean, stats

    @staticmethod
    def build_document_chunks(df: pd.DataFrame) -> Tuple[List[str], List[Dict[str, Any]]]:
        """Convert each clean dataframe row into a structured, searchable text chunk."""
        chunks: List[str] = []
        metas: List[Dict[str, Any]] = []

        for idx, row in df.iterrows():
            row_dict = row.to_dict()
            rec_id = str(row_dict.get("record_id", f"ROW-{idx + 1:03d}"))

            # Format key-value pairs cleanly so semantic search captures field context
            parts = [f"Record ID: {rec_id}"]
            for col, val in row_dict.items():
                if col == "record_id":
                    continue
                pretty_col = col.replace("_", " ").title()
                parts.append(f"{pretty_col}: {val}")

            chunk_text = " | ".join(parts)
            chunks.append(chunk_text)
            meta = {"record_id": rec_id, "row_index": int(idx), **row_dict}
            metas.append(meta)

        return chunks, metas

    def ingest(self, file_source: Any, filename: str = "dataset.csv") -> DatasetStats:
        """Full ingestion pipeline: Load -> Clean -> Chunk -> Embed -> Build FAISS Index."""
        df_clean, stats = self.load_and_clean_dataset(file_source, filename)
        chunks, metas = self.build_document_chunks(df_clean)

        if not chunks:
            raise ValueError("No valid records remained after cleaning the dataset.")

        embeddings = self.embedder.encode(
            chunks, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        ).astype("float32")

        dim = embeddings.shape[1]
        # Inner Product on L2-normalized vectors equals exact Cosine Similarity
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        self.clean_df = df_clean
        self.stats = stats
        self.chunks = chunks
        self.records_meta = metas
        self.index = index
        return stats

    def retrieve(
        self, query: str, top_k: int = 3, min_similarity: float = 0.25
    ) -> List[RetrievedChunk]:
        """Embed user question and retrieve top-k semantic matches from FAISS."""
        if self.index is None or not self.chunks:
            raise RuntimeError("Vector index is empty. Please ingest a dataset first.")

        q_vec = self.embedder.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        ).astype("float32")

        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(q_vec, k)

        results: List[RetrievedChunk] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx < 0:
                continue
            sim = float(score)
            if sim < min_similarity:
                continue
            meta = self.records_meta[idx]
            results.append(
                RetrievedChunk(
                    rank=rank,
                    record_id=meta["record_id"],
                    score=round(sim, 4),
                    text=self.chunks[idx],
                    metadata=meta,
                )
            )
        return results

    @staticmethod
    def format_context_block(retrieved: List[RetrievedChunk]) -> str:
        """Format retrieved chunks into a delimited context block for the LLM prompt."""
        if not retrieved:
            return "NO RELEVANT RECORDS RETRIEVED."
        blocks = []
        for item in retrieved:
            header = f"[Source {item.rank} | ID: {item.record_id} | Similarity: {item.score:.2f}]"
            blocks.append(header + "\n" + item.text)
        return "\n\n---\n\n".join(blocks)

    def generate_grounded_answer(
        self,
        question: str,
        retrieved: List[RetrievedChunk],
        provider: str = "Groq",
        model_name: str = "llama-3.3-70b-versatile",
        api_key: Optional[str] = None,
        temperature: float = 0.0,
    ) -> str:
        """Generate a strictly grounded answer using ONLY retrieved dataset records."""
        # Hard guardrail: if retrieval threshold yielded zero relevant chunks, refuse immediately
        if not retrieved:
            return REFUSAL_PHRASE

        context_block = self.format_context_block(retrieved)
        user_prompt = (
            "RETRIEVED DATASET CONTEXT:\n"
            "==========================\n"
            f"{context_block}\n"
            "==========================\n\n"
            f"USER QUESTION: {question}\n\n"
            "Remember: Answer using ONLY the retrieved context above. "
            f'If the context does not contain the answer, respond strictly with: "{REFUSAL_PHRASE}"'
        )

        provider_clean = provider.strip().lower()

        if provider_clean == "groq":
            key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()
            if not key:
                raise ValueError("GROQ_API_KEY is missing. Enter it in the sidebar or .env file.")
            from groq import Groq

            client = Groq(api_key=key)
            completion = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": STRICT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=512,
            )
            return completion.choices[0].message.content.strip()

        if provider_clean == "hugging face":
            key = (api_key or os.getenv("HF_TOKEN", "")).strip()
            if not key:
                raise ValueError("HF_TOKEN is missing. Enter your Hugging Face token in the sidebar.")
            api_url = "https://router.huggingface.co/v1/chat/completions"
            headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
            payload = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": STRICT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "max_tokens": 512,
            }
            resp = requests.post(api_url, headers=headers, json=payload, timeout=45)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()

        if provider_clean == "ollama":
            ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434") + "/api/chat"
            payload = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": STRICT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "options": {"temperature": temperature},
            }
            resp = requests.post(ollama_url, json=payload, timeout=60)
            resp.raise_for_status()
            return resp.json()["message"]["content"].strip()

        raise ValueError(f"Unsupported LLM provider: {provider}")

    def ask(
        self,
        question: str,
        top_k: int = 3,
        min_similarity: float = 0.25,
        provider: str = "Groq",
        model_name: str = "llama-3.3-70b-versatile",
        api_key: Optional[str] = None,
    ) -> Tuple[str, List[RetrievedChunk]]:
        """Convenience wrapper executing Retrieve -> Generate."""
        retrieved = self.retrieve(question, top_k=top_k, min_similarity=min_similarity)
        answer = self.generate_grounded_answer(
            question=question,
            retrieved=retrieved,
            provider=provider,
            model_name=model_name,
            api_key=api_key,
        )
        return answer, retrieved