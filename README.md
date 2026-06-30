# Financial Knowledge RAG Assistant

# Overview

Financial analysts, investors, and researchers regularly rely on SEC regulatory filings (10-K and 10-Q reports) to evaluate companies. These documents contain valuable information regarding financial performance, business strategy, operational risks, capital expenditures, management discussions, and future outlook.

However, SEC filings are:

- Hundreds of pages long
- Semi-structured HTML documents
- Filled with tables and XBRL metadata
- Difficult to search efficiently
- Time-consuming to analyze manually

The **Financial Knowledge RAG Assistant** addresses this challenge by combining:

- Hybrid Retrieval (Semantic + BM25)
- Financial metric extraction
- Citation-grounded reasoning
- Structured JSON outputs
- Large Language Models

The result is an explainable AI assistant capable of answering complex financial questions directly from official SEC filings while minimizing hallucinations.

---

# Key Features

- Download SEC filings directly from EDGAR
- Intelligent document cleaning and normalization
- Financial-aware section parsing
- HTML table extraction
- Hierarchical chunking
- Dense vector embeddings
- FAISS vector indexing
- BM25 lexical search
- Hybrid retrieval using Reciprocal Rank Fusion (RRF)
- Cross-Encoder reranking
- Context compression
- Financial metric extraction
- Structured LLM outputs using Pydantic
- Citation validation and source grounding
- Explainable JSON responses

---

# Architecture

```
                     SEC EDGAR API
                            │
                            ▼
                 Filing Downloader
                            │
                            ▼
                 Document Processing
      ┌─────────────────────────────────┐
      │ Cleaning                        │
      │ Section Splitting               │
      │ Table Extraction                │
      │ Metadata Tagging                │
      └─────────────────────────────────┘
                            │
                            ▼
                      Chunking Layer
      ┌─────────────────────────────────┐
      │ Section Chunker                 │
      │ Table Chunker                   │
      │ Overlap Manager                 │
      │ Hierarchy Builder               │
      └─────────────────────────────────┘
                            │
                            ▼
                  Embedding Pipeline
                            │
                            ▼
                 FAISS Vector Database
                            │
        ┌───────────────────┴───────────────────┐
        ▼                                       ▼
 Dense Vector Search                    BM25 Search
        └───────────────────┬───────────────────┘
                            ▼
                Reciprocal Rank Fusion
                            ▼
                  Cross Encoder Reranker
                            ▼
                  Context Compression
                            ▼
                 Financial Intelligence
                            ▼
                     Gemini 2.5 Flash
                            ▼
                  Citation Validation
                            ▼
                     Structured Output
```

---

# Project Structure

```text
Financial_Knowledge_RAG_Assistant/
│
├── configs/
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── parsed_filings/
│   ├── sec_filings/
│   ├── tables/
│   └── embeddings/
│
├── scripts/
│   ├── ingest_filings.py
│   ├── process_filings.py
│   └── build_index.py
│
├── src/
│   ├── ingestion/
│   ├── processing/
│   ├── chunking/
│   ├── embeddings/
│   ├── indexing/
│   ├── retrieval/
│   ├── financial_intelligence/
│   ├── llm/
│   └── citation/
│
├── output/
│
├── main.py
├── requirements.txt
├── README.md
└── .env
```

---

# Technology Stack

| Category | Technology |
|-----------|------------|
| Programming Language | Python |
| LLM | Google Gemini 2.5 Flash |
| Embedding Model | BAAI/bge-base-en-v1.5 |
| Vector Database | FAISS |
| Lexical Retrieval | BM25 (Rank-BM25) |
| Embedding Framework | HuggingFace |
| Data Validation | Pydantic |
| Data Source | SEC EDGAR API |
| IDE | PyCharm |

---

# Retrieval Pipeline

The retrieval engine combines multiple search strategies to maximize answer quality.

## 1. Dense Retrieval

- Sentence embeddings generated using **BAAI/bge-base-en-v1.5**
- Indexed with FAISS
- Captures semantic similarity

---

## 2. BM25 Retrieval

Keyword-based lexical retrieval for:

- Exact terminology
- Financial metrics
- Company names
- Accounting terms

---

## 3. Hybrid Search

Both retrieval engines are merged using:

**Reciprocal Rank Fusion (RRF)**

Benefits:

- Higher recall
- Better precision
- Improved robustness

---

## 4. Cross-Encoder Reranking

Retrieved passages are reranked using a Cross Encoder which jointly evaluates:

```
(Query, Document)
```

instead of independent embeddings.
This significantly improves retrieval quality.

---

## 5. Context Compression

Redundant legal boilerplate is removed before sending context to the LLM, reducing:

- Prompt length
- Latency
- Token cost

while preserving relevant financial information.

---

# Financial Intelligence Layer

The system performs structured extraction of financial insights including:

- Revenue growth
- Profitability metrics
- Cash flow analysis
- Capital expenditure
- Business trends
- Risk assessment

These extracted metrics are incorporated into the final LLM response.

---

# Citation Grounding

Every generated answer is grounded using citations extracted directly from SEC filings.

Example:

```json
{
  "citations": {
      "DOC-001": "NVDA (2026 10-K)"
  }
}
```

This improves:

- Transparency
- Explainability
- Trustworthiness

---

# Installation

Clone the repository.

```bash
git clone https://github.com/yourusername/Financial_Knowledge_RAG_Assistant.git

cd Financial_Knowledge_RAG_Assistant
```

Create a virtual environment.

```bash
python -m venv .venv
```

Activate it.

Windows

```bash
.venv\Scripts\activate
```

Linux / macOS

```bash
source .venv/bin/activate
```

Install dependencies.

```bash
pip install -r requirements.txt
```

---

# Environment Variables

Create a `.env` file.

```env
GOOGLE_API_KEY=YOUR_GEMINI_API_KEY
SEC_USER_AGENT=Your Name your_email@example.com
```

---

# Data Pipeline

## Step 1 — Download SEC Filings

```bash
python scripts/ingest_filings.py
```

Downloads filings directly from SEC EDGAR.

---

## Step 2 — Process Documents

```bash
python scripts/process_filings.py
```

Performs:

- Cleaning
- Section extraction
- Table parsing
- Metadata tagging

---

## Step 3 — Build Embeddings

```bash
python scripts/build_index.py
```

Creates:

- Embeddings
- FAISS index
- Metadata store

---

# Running the Assistant

Example valuation query

```bash
python main.py \
--index_dir ./data/embeddings \
--task valuation \
--ticker NVDA \
--query "Analyze management capex spend on AI infrastructure." \
--output ./output/nvda_valuation.json
```

Risk analysis

```bash
python main.py \
--task risk \
--ticker TSLA \
--query "What are the major supplier risks?"
```

Trend analysis

```bash
python main.py \
--task trend \
--ticker AMZN \
--query "Analyze AWS operating trends."
```

---

# Supported Tasks

- Valuation Analysis
- Risk Assessment
- Trend Analysis
- Company Comparison
- Financial Metric Extraction

---

# Example Output

```json
{
  "status": "VERIFIED",
  "data": {
      "ticker": "NVDA",
      "capital_allocation_summary": "...",
      "key_valuation_metrics": [...]
  },
  "citations": {
      "DOC-001": "NVDA (2026 10-K)"
  }
}
```

---

# Real-World Applications

- Equity Research
- Investment Banking
- Financial Due Diligence
- Asset Management
- Hedge Funds
- Portfolio Analysis
- Corporate Finance
- Financial Education
- Regulatory Research

---

# Future Improvements

- Multi-company comparison
- SEC filing auto-updates
- Multi-agent financial analysis
- GraphRAG integration
- Knowledge Graph support
- Evaluation framework
- Streamlit web interface
- Docker deployment
- REST API
- Cloud deployment

---

# Learning Objectives

This project demonstrates practical implementation of:

- Retrieval-Augmented Generation (RAG)
- Hybrid Search
- Dense Retrieval
- BM25 Retrieval
- Cross Encoder Reranking
- Context Compression
- Vector Databases
- Financial NLP
- Prompt Engineering
- Structured LLM Outputs
- Citation Grounding
- Production AI Pipelines

---

# Disclaimer

This project is intended for educational, research, and portfolio purposes.