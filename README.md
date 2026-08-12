# 📄 Document RAG Chatbot

An intelligent **Retrieval-Augmented Generation (RAG) chatbot** built with Python and Streamlit that allows users to upload documents and ask questions about their content.

The system combines **semantic vector search, TF-IDF keyword retrieval, hybrid ranking, and a Groq-powered LLM** to generate answers grounded in retrieved document evidence.

---

## 🚀 Features

- 📄 Upload and process documents
- 🔍 Semantic similarity search using embeddings
- 🔑 TF-IDF keyword-based retrieval
- 🧠 Hybrid retrieval combining semantic and keyword relevance
- 🤖 Groq LLM for answer generation
- 📝 Evidence-backed answers
- 📊 Retrieval relevance scores
- 🔎 Displays the document chunks used to generate an answer
- 🛡️ AI critic component for evaluating generated responses
- 💬 Interactive Streamlit chat interface

---

## 🏗️ Architecture

```text
                ┌─────────────────────┐
                │   User Uploads File │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │  Document Loader    │
                │  PDF / DOCX / TXT   │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │    Text Splitter    │
                │  Document Chunks    │
                └──────────┬──────────┘
                           │
                           ▼
              ┌──────────────────────────┐
              │     Embedding Model      │
              │   Semantic Embeddings    │
              └────────────┬─────────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │    Vector Store     │
                │       FAISS         │
                └──────────┬──────────┘
                           │
             ┌─────────────┴─────────────┐
             │                           │
             ▼                           ▼
    Semantic Retrieval           TF-IDF Retrieval
             │                           │
             └─────────────┬─────────────┘
                           ▼
                ┌─────────────────────┐
                │   Hybrid Retriever  │
                │  Ranking & Scoring   │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │      Groq LLM       │
                │   Answer Generation │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │    AI Critic Agent  │
                │ Answer Evaluation   │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │  Streamlit Response │
                │ + Evidence Sources  │
                └─────────────────────┘