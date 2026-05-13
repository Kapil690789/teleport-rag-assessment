# Teleport RAG — Context-Aware Retrieval Engine

A production-grade RAG pipeline comparing two retrieval strategies:

| | Strategy A | Strategy B |
|---|---|---|
| Approach | Raw Vector Search | AI-Enhanced (Query Expansion) |
| LLM for query | No | Yes (Gemini rewrites query) |
| Embedding | Gemini text-embedding-004 | Gemini text-embedding-004 |
| Vector Store | MongoDB Atlas Vector Search | MongoDB Atlas Vector Search |

---

## Quick Start

### 1. Clone & Install

```bash
git clone <your-repo-url>
cd teleport_rag
pip install -r requirements.txt
```

### 2. Find Your Working Gemini Model

```bash
python check_gemini_models.py
# - paste API key when prompted
# - note which models show WORKS
```

### 3. Configure Environment

```bash
cp .env.example .env
# Edit .env with keys and model names
```

### 4. MongoDB Atlas Setup

1. Go to [MongoDB Atlas](https://cloud.mongodb.com)
2. Create a **free M0 cluster** (if you don't have one)
3. Get your connection string → paste in `.env` as `MONGODB_URI`
4. After running `--ingest` (Step 5), create a **Vector Search Index**:
   - Atlas UI → your cluster → **Search** tab → **Create Search Index**
   - Choose **Atlas Vector Search** (JSON editor)
   - Paste this config:

```json
{
  "fields": [
    {
      "type": "vector",
      "path": "embedding",
      "numDimensions": 768,  // use 3072 if gemini-embedding-2
      "similarity": "cosine"
    }
  ]
}
```
   - Index name: `vector_index`
   - Collection: `teleport_rag.documents`

Note: If using gemini-embedding-2, set numDimensions: 3072 in Atlas Search Index.

### 5. Ingest Documents

```bash
python main.py --ingest
```

### 6. Run the Benchmark

```bash
python main.py --benchmark
```

### 7. Run Tests

```bash
pytest tests/ -v
```

---

## Project Structure

```
teleport_rag/
├── check_gemini_models.py   # Run first — finds free-tier models
├── main.py                  # Entry point
├── .env.example             # Copy → .env
├── requirements.txt
├── retrieval_benchmark.md   # Auto-generated after benchmark run
├── benchmark_results.json   # Auto-generated (JSON format)
│
├── src/
│   ├── config.py            # Centralised settings
│   ├── embedder.py          # Gemini embedding (mocks gecko)
│   ├── vector_store.py      # MongoDB Atlas Vector Search
│   ├── retriever.py         # Strategy A & B
│   ├── query_expander.py    # Gemini query expansion
│   ├── pipeline.py          # Ingestion orchestrator
│   └── benchmarker.py       # Comparison report generator
│
├── data/
│   └── documents.py         # 10 technical paragraphs dataset
│
└── tests/
    ├── test_embedder.py     # Unit tests with mocked Gemini API
    ├── test_retriever.py    # Unit tests for Strategy A & B
    └── test_pipeline.py     # Unit tests for ingestion pipeline
```

---

## Design Decisions

### Why Cosine over Euclidean?

Cosine similarity measures the **angle** between vectors — it is invariant to
vector magnitude. Text embeddings encode semantic meaning in the **direction**
of the vector, not its length. Longer documents produce larger-magnitude
embeddings, which would unfairly penalise them under Euclidean distance.
Cosine is the standard for text retrieval tasks.

### Why MongoDB Atlas over FAISS/ChromaDB?

- **Managed** — no local index file management
- **Scalable** — handles millions of vectors with ANN indexing
- **Production-ready** — same store can be used in prod without migration
- **Free tier** — M0 cluster is sufficient for this assessment

### Migrating to Vertex AI Vector Search (Matching Engine)

The codebase uses Python **Protocol** classes (`EmbedderProtocol`,
`QueryExpanderProtocol`) as interfaces. Swapping to Vertex AI requires only:

1. Implement `EmbedderProtocol` using `vertexai.language_models.TextEmbeddingModel`
2. Implement a `VertexVectorStore` using `google.cloud.aiplatform.MatchingEngineIndex`
3. Implement `QueryExpanderProtocol` using `vertexai.generative_models.GenerativeModel`
4. Pass new implementations into `RAGRetriever(embedder=..., store=..., expander=...)`

Zero changes to retrieval or benchmarking logic.
