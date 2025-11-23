# MultiRAG-Explorer — 9 Advanced RAG Techniques in One Platform

A comprehensive implementation of **9 state-of-the-art Retrieval-Augmented Generation (RAG)** techniques with a unified Streamlit interface. Compare strategies side-by-side, upload your own PDFs, and explore how different RAG approaches handle the same questions.

> **Techniques included:** Standard RAG, Conversational RAG, Corrective RAG (CRAG), Adaptive RAG, Self-RAG, Fusion RAG, Speculative RAG, Agentic RAG, HyDE.

---

## 🧭 Table of Contents

* [Features](#features)
* [Architecture](#architecture)
* [Quickstart](#quickstart)
* [Data & Vector DB](#data--vector-db)
* [Usage](#usage)
* [Strategies](#strategies)
* [Project Structure](#project-structure)
* [Config & Environment](#config--environment)


---

## ✨ Features

* Pluggable **RAG strategies** behind a common interface.
* **Chroma** vector store (synthetic dataset generator included).
* Streamlit-powered **local app**: choose a strategy, ask a question.
* **📄 PDF Upload Support**: Upload any PDF and query it with all 9 RAG techniques.
* Clear separation of **data processing** vs **inference**.
* Easy to extend with your own documents.

---

## 🏗️ Architecture

```
User Query
   │
   ▼
[Strategy Router / Menu]
   │
   ├── Simple RAG + Memory
   ├── Corrective RAG (grader + re-retrieval)
   ├── Adaptive RAG (complexity-based)
   ├── Self-RAG (reflect + verify)
   ├── Fusion RAG (multi-source/results fusion)
   ├── Speculative RAG (drafter + verifier)
   ├── Agentic RAG (planner/researcher/synthesizer)
   └── HyDE (hypothetical doc embeddings)
   │
   ▼
Retriever (Chroma) ⇄ Embeddings
   │
   ▼
Generator (LLM)
   │
   ▼
Answer (+ optional citations/notes)
```

---

## ⚡ Quickstart

```bash
# Clone
git clone <your-repository-url>
cd MultiRAG-Explorer

# Create new environment with Python 3.11
python3.11 -m venv venv

# Activate
source venv/bin/activate
# (Windows PowerShell) .\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

---

## 📚 Data & Vector DB

You have **three options**:

### 1) Generate a synthetic vector DB (quick demo)

```bash
# From project root
python src/data_processor.py
```

### 2) Upload PDF files via the UI (NEW! ✨)

* Launch the app: `streamlit run src/app.py`
* Click **"Upload PDF"** in the sidebar
* Choose your PDF file
* Name your collection
* Click **"Process PDF"**
* Select your new collection from the dataset dropdown
* **All 9 RAG techniques work with uploaded PDFs!**

### 3) Use your own documents

* Add your docs to the appropriate `data/` location (see project structure).
* Build a Chroma vector DB from your docs.
  *(If you need a walkthrough, see my other RAG projects for doc ingestion → Chroma build steps.)*

---

## 🔄 Embedding Model & Vector Database

**Current Setup:**
- **Embeddings:** OpenAI `text-embedding-3-small` (1536-dim)
- **Vector DB:** ChromaDB (local, embedded, HNSW indexing)

**Note:** The code is modular and can be extended to support other embedding models or vector databases if needed.

---

## ▶️ Usage

Run the Streamlit app and choose a strategy from the menu:

```bash
# From project root
streamlit run src/app.py
```

* Select the desired **RAG strategy** from the sidebar.
* **Upload PDF** (optional): Use the sidebar upload feature to add your own documents.
* Choose your **dataset** (pre-loaded or uploaded PDF collection).
* Ask your question via the chat input.
* Review the model's response and the live retrieval logs.

---

## 📄 PDF Upload Feature

### How It Works:
1. **Upload**: Sidebar → "Upload PDF" → Choose file
2. **Process**: PDF is split into chunks (1000 chars, 200 overlap)
3. **Embed**: OpenAI embeddings created for each chunk
4. **Store**: Chunks stored in ChromaDB collection
5. **Query**: Use ANY of the 9 RAG techniques to query your PDF

### Compatible with ALL RAG Techniques:
✅ Standard RAG  
✅ Conversational RAG  
✅ Fusion RAG  
✅ HyDE  
✅ Self-RAG  
✅ Adaptive RAG  
✅ Corrective RAG (with web fallback)  
✅ Agentic RAG  
✅ Speculative RAG  

### Example Use Cases:
- Upload research papers and ask about methodology
- Upload legal documents and extract key clauses
- Upload manuals and get troubleshooting help
- Upload reports and generate summaries

---

## 🧪 Strategies

| Technique                 | What it adds                                    | Typical win                       |
| ------------------------- | ----------------------------------------------- | --------------------------------- |
| **Simple RAG w/ Memory**  | Session/user context recall                     | Personalization & coherence       |
| **Corrective RAG (CRAG)** | Grade retrieved docs, re-retrieve if weak       | Reliability on incomplete corpora |
| **Adaptive RAG**          | Vary retrieval depth by query complexity        | Efficiency & responsiveness       |
| **Self-RAG**              | Reflect, decide to retrieve, verify claims      | Factual robustness                |
| **Fusion RAG**            | Multi-retrieval + result fusion                 | Coverage of siloed sources        |
| **Speculative RAG**       | Small model drafts, large model verifies        | Speed at scale, cost control      |
| **Agentic RAG**           | Planner/Researcher/Synthesizer (+ tools)        | Multi-step reasoning & tools      |
| **HyDE**                  | Generate hypothetical answer → embed → retrieve | Zero-shot recall, quirky phrasing |

### Technical Stack

**Embeddings:** OpenAI `text-embedding-3-small` (1536-dim)  
**Similarity:** Cosine similarity (angle-based, scale-invariant)  
**Vector DB:** ChromaDB with HNSW indexing (O(log N) search)  
**LLM:** OpenAI GPT-4o-mini  
**Framework:** LangChain + Streamlit  

---

## 📁 Project Structure

```
MultiRAG-Explorer/
├─ src/
│ ├─ rag_techniques/
│ │ ├─ adaptive_rag.py
│ │ ├─ agentic_rag.py
│ │ ├─ conversational_rag.py
│ │ ├─ corrective_rag.py
│ │ ├─ fusion_rag.py
│ │ ├─ hyde_rag.py
│ │ ├─ speculative_rag.py
│ │ └─ standard_rag.py
│ ├─ app.py                      # Entry point: select strategy & Q&A loop
│ ├─ data_processor.py           # Build synthetic dataset & Chroma index
│ └─ pdf_processor.py            # NEW: PDF upload & processing
├─ configs/
│ └─ config.yml                  # Global config (model, retriever, paths)
├─ data/
│ └─ chroma_db/                  # Chroma persistent store
├─ requirements.txt              # Updated with pypdf dependency
├─ README.md
├─ .here                         # Required for using pyprojroot
├─ queries.txt                   # Sample queries
├─ references.txt                # Sources/links used while implementing
└─ .env.example                  # Environment template
```

---

## 🔧 Config & Environment

If your strategies require model/provider keys, export them before running:

```bash
# Example (adjust to your provider)
export OPENAI_API_KEY=xxxxxxxxxxxxxxxxxxxxxxxxxxxx
# or
export ANTHROPIC_API_KEY=xxxxxxxxxxxxxxxxxxxxxxxxx
# or
export COHERE_API_KEY=xxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

You can also place them in a local `.env` and load via your preferred method.

---

