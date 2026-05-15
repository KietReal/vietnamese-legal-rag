# 🇻🇳 Vietnamese Legal Document RAG System

A comprehensive **Retrieval-Augmented Generation (RAG)** system designed specifically for Vietnamese legal documents. This project combines dense retrieval, cross-encoder re-ranking, web search fallbacks, OCR for scanned PDFs, and multiple LLM backends (Cerebras, Gemini) to answer legal questions accurately with proper source attribution.

---

## ✨ Features

* **Multi‑source Ingestion:**
    * Hugging Face dataset (`kiil-lab/vietnamese-law-corpus`).
    * Zalo legal corpus (JSON).
    * OCR‑based extraction from scanned PDFs (powered by `Vintern‑1B‑v3_5`).
* **Reverse HyDE Indexing:** For each document chunk, a hypothetical question is generated via an LLM and embedded. This drastically improves retrieval relevance by mapping queries to expected questions rather than raw text.
* **Vector Database:** Qdrant (Cloud or Local) utilizing 768‑dimensional embeddings.
* **Advanced Reranking:** Fine‑tuned cross‑encoder (`KhoaUIT/Halong-CrossEncoder-UIT-R2GQA`) to re‑order and score retrieved chunks.
* **Adaptive Retrieval Routing (LangGraph):**
    * *Correct:* High‑confidence chunks → Refine → Generate.
    * *Ambiguous:* Moderate confidence → Refine + Web Search → Generate.
    * *Incorrect:* Low confidence → Direct Web Search → Generate.
* **Web Search Integration:** Fallback routing using Google Search (SerpAPI), DuckDuckGo, or Tavily.
* **Multi‑LLM Generation:** Support for Cerebras (`Llama-3.3-70B`, `llama3.1-8b`, `qwen-3-32b`) and Google Gemini (`gemini-2.5-flash`).
* **FastAPI Backend:** Fully featured API with JWT authentication and user management powered by SQLite (via SQLModel).
* **Fine‑tuning Scripts:** Included pipelines for fine-tuning the embedding model (Triplet Loss) and the reranker (Multiple Negatives Ranking Loss).

---

## 🏗 Architecture

```text
User query → FastAPI (JWT) → LangGraph RAG pipeline
                │
                ├─ Retrieve from Qdrant (dense)
                ├─ Cross‑encoder rerank
                ├─ Route: Correct / Ambiguous / Incorrect
                ├─ Knowledge refinement (segment & rerank)
                ├─ Web search (if needed)
                └─ LLM generation (Cerebras/Gemini)
                │
                └─ Response with source citations

Data ingestion pipeline:
PDF/JSON/HF dataset → Splitter → Reverse HyDE (LLM) → Embedding → Qdrant
```
---
## 📁 Project Structure
```text
BigProject/
├── DATA/                     # Data loading scripts
│   ├── HF_source.py
│   ├── ZALO_source.py
│   ├── OCR2DB.py
│   └── HF_data2DB.py / ZL_data2DB.py
├── DB_Qdrant/                # Qdrant client connection
│   └── QdrantDB.py
├── LangChain/                # Text splitter (PhoGPT tokenizer)
│   └── components.py
├── LangGraph/                # RAG workflow definitions
│   ├── Builder.py
│   ├── Nodes.py
│   └── State.py
├── Models/
│   ├── Embedding/            # Sentence‑transformer embedding model
│   │   ├── embedding_model.py
│   │   ├── dataset.py
│   │   └── Finetune.py       # Triplet loss fine‑tuning
│   ├── Re_ranker/            # Cross‑encoder reranker
│   │   ├── re_ranker.py
│   │   ├── samples.py
│   │   └── Finetune.py
│   ├── LLM/
│   │   ├── CEREBRAS/         # Cerebras client & prompts
│   │   └── GEMINI/           # Gemini client & config
│   └── OCR/                  # Vintern‑1B OCR handling
│       ├── ocr.py
│       └── pre_processing_image.py
├── WebSearch/                # Search engine configurations
│   └── ParamsWebSearch.py
├── FastAPI/                  # Web server backend
│   ├── main.py
│   ├── Router/UserRouter.py
│   ├── Authentication/       # JWT creation & validation
│   └── model_db/             # SQLite models (User, Request)
└── .env                      # API keys & tokens
```
---

## 🌐 Running the FastAPI Server
Start the backend server:

    uvicorn BigProject.FastAPI.main:app --reload

The server will be available at http://localhost:8000

| Method | Endpoint | Description | Auth Required |
| :--- | :--- | :--- | :---: |
| POST | `/user/SignUp` | Register a new user | No |
| POST | `/user/Login` | Login and receive a JWT token | No |
| GET | `/user/{user_name}` | Search for a user by name | No |
| GET | `/user/request` | Submit a query to the RAG system | Yes |

---
**Example Request Body** for /user/request:

    {
      "query": "Thuế suất thuế GTGT hiện tại là bao nhiêu?",
      "WebMode": "Google", 
      "LLMMode": "Gemini"  
    }
(Valid **WebMode** options: "Google", "DuckDuckGo", "Tavily". Valid **LLMMode** options: "Gemini", "llama-3.3-70b", "llama3.1-8b", "qwen-3-32b").

**Example Response:**

    "Thuế suất thuế GTGT là 10% (Nguồn: ZALO_source, HF_source)."
---

## 🧠 RAG Pipeline Details (LangGraph)

The graph defined in **Builder.py** executes the following logic:

1. User Input: Embed the user query using the core embedding model.

2. RetrieveDB: Fetch the Top-K chunks from Qdrant using cosine similarity.

3. ReRanking: The Cross-Encoder scores each retrieved chunk for semantic relevance

4. Routing:

    - If score > 0.7: Route to Correct.

    - If all scores < 0.3: Route to Incorrect.

    - Otherwise: Route to Ambiguous.

5. Refinement: (For Correct/Ambiguous routes) Splits chunks into 3‑sentence segments, reranks each segment, and filters out those with a score < 0.5.

6. SearchWeb: (For Incorrect/Ambiguous routes) Queries external search engines and appends results to the existing context.

7. Generation: Final LLM call with a system prompt enforcing strict source attribution based on the finalized context.

![WorkFlow.png](LangGraph/WorkFlow.png)

---

## ⚙️ Fine‑Tuning

The fine-tuned model can be found in Hugging-Face: KietReal/vietnamese-document-embedding_FT_QQP.

---

## 📄Acknowledgements

- VinAI PhoGPT tokenizer

- dangvantuan/vietnamese-document-embedding

- KhoaUIT/Halong-CrossEncoder-UIT-R2GQA

- 5CD-AI/Vintern-1B-v3_5 for OCR

- The LangChain, LangGraph, Qdrant, Cerebras, and Google GenAI open-source communities.