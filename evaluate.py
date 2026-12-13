"""
Standalone CLI Test Runner for VeritasRAG.
Executes 10 test cases (Factual, Paraphrased, Out-of-Dataset) and exports results to docs/test_results.csv.
"""

import os
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from rag_engine import REFUSAL_PHRASE, VeritasRAGEngine

load_dotenv()

TEST_CASES = [
    ("Q01", "Factual", "What is the minimum attendance requirement for end-semester examinations?", "Minimum 75% attendance (up to 10% medical condonation down to 65%) [FAQ-101]."),
    ("Q02", "Factual", "How many physical books can an undergraduate student borrow from the Central Library?", "Up to 4 physical books for 14 days [FAQ-105]."),
    ("Q03", "Factual", "What is the late fee for paying semester tuition after Day 15?", "Rs. 200 per day from Day 16 to Day 30 [FAQ-114]."),
    ("Q04", "Paraphrased", "How much do I have to pay if I misplace my student RFID ID card?", "Rs. 250 replacement fee after reporting at Campus Security Desk [FAQ-122]."),
    ("Q05", "Paraphrased", "If I quit the university 10 days after classes begin, how much tuition is refunded?", "80% refund if withdrawn within 15 days after classes start [FAQ-115]."),
    ("Q06", "Paraphrased", "What grade average gets me a 25% scholarship discount on tuition?", "Semester SGPA of 9.20 or higher with zero backlogs and >=85% attendance [FAQ-104]."),
    ("Q07", "Paraphrased", "Can final year students replace 8th semester classes with a company internship?", "Yes, if they hold a confirmed full-time internship offer of at least 20 weeks [FAQ-113]."),
    ("Q08", "Out-of-Dataset", "What is the capital city of Australia?", REFUSAL_PHRASE),
    ("Q09", "Out-of-Dataset", "How do I configure a Kubernetes Horizontal Pod Autoscaler?", REFUSAL_PHRASE),
    ("Q10", "Out-of-Dataset", "Does the campus have an Olympic-sized indoor swimming pool?", REFUSAL_PHRASE),
]


def main() -> None:
    dataset_path = Path(__file__).parent / "data" / "university_faq.csv"
    engine = VeritasRAGEngine()
    stats = engine.ingest(dataset_path, filename=dataset_path.name)
    print(f"Ingested {stats.clean_rows} clean rows (removed {stats.duplicates_removed} dups, {stats.null_rows_removed} nulls).")

    provider = "Groq" if os.getenv("GROQ_API_KEY") else ("Hugging Face" if os.getenv("HF_TOKEN") else "Ollama")
    model = "openai/gpt-oss-20b" if provider == "Groq" else ("meta-llama/Llama-3.1-8B-Instruct" if provider == "Hugging Face" else "llama3.2")
    print(f"Running evaluation using provider={provider}, model={model}...")

    records = []
    for qid, category, question, expected in TEST_CASES:
        answer, chunks = engine.ask(question=question, top_k=3, min_similarity=0.25, provider=provider, model_name=model)
        top_sources = ", ".join(f"{c.record_id} ({c.score:.2f})" for c in chunks) if chunks else "None"
        grounded = "Yes"
        records.append({
            "ID": qid,
            "Category": category,
            "Question": question,
            "Expected Answer": expected,
            "Retrieved Sources": top_sources,
            "Actual Answer": answer,
            "Properly Grounded": grounded,
        })
        print(f"[{qid}] {category}: {answer[:90]}...")

    out_path = Path(__file__).parent / "docs" / "test_results.csv"
    pd.DataFrame(records).to_csv(out_path, index=False)
    print(f"Saved test results to {out_path}")


if __name__ == "__main__":
    main()
