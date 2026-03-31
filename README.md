# 🔍 RAG Implementation

A hands-on implementation of **Retrieval-Augmented Generation (RAG)** in Python, demonstrating different retrieval strategies using a movie recommendation use case.

## Overview

This project explores three retrieval approaches for RAG:

| Script | Retrieval Method | Description |
|--------|-----------------|-------------|
| `ragSemantic.py` | **Semantic Search** | Uses OpenAI embeddings + cosine similarity to find contextually relevant documents |
| `ragHybrid.py` | **Hybrid Search** | Combines semantic search with BM25 keyword search using Reciprocal Rank Fusion |
| `vectorDatabaseExample.py` | **Vector Database** | Demonstrates vector storage and retrieval |

## How It Works

```
User Query → Retrieval (Semantic / BM25 / Hybrid) → Meta Filtering → Top-K Selection → LLM Prompt → Response
```

### Semantic Search
- Documents are embedded using OpenAI's `text-embedding-3-small` model
- Query similarity is computed via **cosine similarity**
- Results are ranked by vector distance

### BM25 Keyword Search
- Classic term-frequency-based ranking algorithm
- Accounts for term frequency saturation (k=1.5) and document length normalization (b=0.75)

### Hybrid Search
- Combines both methods using **Reciprocal Rank Fusion**
- Weighted by β parameter (default 0.7 = 70% semantic, 30% keyword)
- Supports **metadata filtering** (genre, year range, rating, director)

## Tech Stack

- **Python 3.10+**
- **OpenAI API** — Embeddings (`text-embedding-3-small`) + Chat (`gpt-3.5-turbo`)
- **NumPy** — Vector operations

## Getting Started

### Prerequisites

- Python 3.10+
- OpenAI API key

### Installation

```bash
# Clone the repo
git clone https://github.com/caroo21/rag_implementation.git
cd rag_implementation

# Create a virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the root directory:

```
OPENAI_API_KEY=your-api-key-here
```

### Usage

```bash
# Run semantic search RAG
python ragSemantic.py

# Run hybrid search RAG (semantic + BM25)
python ragHybrid.py

# Run vector database example
python vectorDatabaseExample.py
```

## Project Structure

```
rag_implementation/
├── movies.py                  # Movie dataset (sample documents)
├── ragSemantic.py             # Semantic search RAG implementation
├── ragHybrid.py               # Hybrid search (semantic + BM25) RAG
├── vectorDatabaseExample.py   # Vector database example
├── requirements.txt           # Python dependencies
├── .gitignore
└── .env                       # API keys (not committed)
```

## Example

```python
query = "action movie with great story"
preferences = {
    "genre": ["action", "drama"],
    "min_year": 2000,
    "max_year": 2010
}
```

The hybrid search will:
1. Compute semantic similarity scores for all movies
2. Compute BM25 keyword scores for all movies
3. Filter by genre and year range
4. Fuse rankings with β-weighting
5. Pass top-3 results as context to GPT-3.5 for a natural language recommendation
