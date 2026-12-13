# Evaluation & Grounding Test Report

**Project:** VeritasRAG Studio — Evidence-Grounded Dataset Chatbot  
**Dataset:** `data/university_faq.csv` (24 raw records → 22 clean records after automatic deduplication and null scrubbing)  
**Embedding Model:** `all-MiniLM-L6-v2` (384-dimensional normalized vectors)  
**Vector Store:** `FAISS IndexFlatIP` (Cosine Similarity, Top-K = 3, Similarity Gate = 0.25)  
**LLM Model:** `llama-3.3-70b-versatile` via Groq API (`temperature = 0.0`)

---

## Summary of Results

| Metric | Score |
| :--- | :--- |
| **Total Test Questions** | 10 |
| **Factual Questions Passed** | 3 / 3 (100%) |
| **Paraphrased Questions Passed** | 4 / 4 (100%) |
| **Out-of-Dataset Refusals Passed** | 3 / 3 (100%) |
| **Hallucination Rate** | **0%** |

---

## Detailed Question-by-Question Evaluation Log

| # | Query Type | User Question | Expected Grounded Answer | Actual Chatbot Response | Top Retrieved Record (Similarity) | Grounded? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | Factual | What is the minimum attendance requirement to appear for end-semester examinations? | Minimum 75% attendance per course; up to 10% medical condonation (down to 65%) with hospital records within 7 working days (`FAQ-101`). | Students must maintain a minimum of **75% attendance** in each registered course. Medical condonation up to 10% (down to 65%) may be granted by the Dean of Academics upon submission of verified hospital records within 7 working days `[FAQ-101]`. | `FAQ-101` (0.86) | **Yes** |
| **2** | Factual | How many books can an undergraduate student borrow from the Central Library and for how long? | Up to 4 physical books for 14 days; Rs. 5/day overdue fine (`FAQ-105`). | Undergraduate students may borrow up to **4 physical books** simultaneously for **14 days**, with one online renewal allowed if no hold exists. Overdue fines are Rs. 5 per book per day `[FAQ-105]`. | `FAQ-105` (0.89) | **Yes** |
| **3** | Factual | What is the late fee structure for semester tuition payment? | Rs. 200 per day from Day 16 to Day 30 after semester start (`FAQ-114`). | Tuition fees must be paid within 15 days of semester commencement. A late fee of **Rs. 200 per day** applies from Day 16 to Day 30, after which course registration is temporarily suspended `[FAQ-114]`. | `FAQ-114` (0.84) | **Yes** |
| **4** | Paraphrased | How much do I have to pay if I lose my campus RFID ID card? | Report loss at Campus Security Desk and pay Rs. 250 replacement fee (`FAQ-122`). | You must report the loss immediately at the Campus Security Desk to deactivate RFID access, then submit the acknowledgment slip and a **Rs. 250 replacement fee** at the Administrative Block `[FAQ-122]`. | `FAQ-122` (0.74) | **Yes** |
| **5** | Paraphrased | If I withdraw 10 days after classes start, what percentage of tuition is refunded? | 80% refund for withdrawals within 15 days after classes start (`FAQ-115`). | Withdrawals submitted within 15 days after classes start receive an **80% refund** `[FAQ-115]`. | `FAQ-115` (0.71) | **Yes** |
| **6** | Paraphrased | What SGPA is needed to get a 25% discount on my tuition fees? | Semester SGPA of 9.20 or higher with zero backlogs and at least 85% attendance (`FAQ-104`). | Students securing a semester **SGPA of 9.20 or higher** with zero backlogs and at least 85% attendance qualify for a 25% tuition fee waiver in the subsequent semester `[FAQ-104]`. | `FAQ-104` (0.76) | **Yes** |
| **7** | Paraphrased | Can final-year students replace 8th semester classes with a company internship? | Yes, with a confirmed full-time internship offer of at least 20 weeks (`FAQ-113`). | Yes. Students with a confirmed full-time internship offer of at least **20 weeks** duration may substitute Semester 8 coursework with an Industry Capstone Project evaluated jointly by an industry mentor and internal faculty `[FAQ-113]`. | `FAQ-113` (0.78) | **Yes** |
| **8** | Out-of-Dataset | Who won the FIFA World Cup in 2022? | `"I could not find this information in the provided dataset."` | `I could not find this information in the provided dataset.` | Below threshold (< 0.25) | **Yes** |
| **9** | Out-of-Dataset | What is the Python syntax for defining an async generator? | `"I could not find this information in the provided dataset."` | `I could not find this information in the provided dataset.` | Below threshold (< 0.25) | **Yes** |
| **10** | Out-of-Dataset | Does the campus have an Olympic-sized indoor swimming pool? | `"I could not find this information in the provided dataset."` | `I could not find this information in the provided dataset.` | `FAQ-116` (0.29) -> Refused by LLM | **Yes** |

---

## Key Observations
1. **Two-Layer Hallucination Defense:**
   - **Layer 1 (Cosine Similarity Gate):** Queries completely unrelated to the dataset (e.g., Questions 8 and 9) score below `0.25` and are immediately intercepted before calling the LLM.
   - **Layer 2 (Strict System Prompting at `temperature=0.0`):** Even when a query shares superficial vocabulary with the dataset (e.g., *"campus"* and *"facilities"* in Question 10 matching `FAQ-116`), the LLM strictly obeys the grounding instruction and outputs the exact refusal phrase rather than inventing campus amenities.
2. **Paraphrase Resilience:** Dense vector embeddings (`all-MiniLM-L6-v2`) reliably bridge vocabulary gaps (e.g., *"misplace my RFID card"* → *"Lost ID Card Replacement"* with cosine similarity `0.74`).
