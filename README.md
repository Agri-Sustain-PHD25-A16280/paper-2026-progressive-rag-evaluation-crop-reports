# Progressive RAG Evaluation on Crop Reports

Source code for progressive RAG optimization and semantic chunking analysis on agricultural corpora.

Code and data sample accompanying the 2026 study: *Precision Retrieval in Semi-Structured Agricultural Documentation: A Component Ablation of a Progressive RAG Architecture for Recurring Crop Reports* (Computers and Electronics in Agriculture).

This repository contains the progressive ablation study evaluating how structural preprocessing and retrieval mechanisms impact Retrieval-Augmented Generation (RAG) accuracy on complex, recurring broadacre crop reports. 

## System Requirements

* **Python:** 3.11+
* **API Keys:** An active Azure OpenAI subscription with deployed Chat and Embedding models.

### Initial Setup

1. Clone this repository.
2. Install the strict dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Copy the environment template and populate it with your Azure credentials:
   ```bash
   cp .env.example .env
   ```

---

## Tier 1: Baseline RAG Architecture

The baseline architecture (`2_src/01_baseline_rag/`) implements a standard, unstructured vector retrieval pipeline. Documents are segmented using a strict 1000-character recursive character splitter without structural awareness, embedded, and stored in a local FAISS index.

### 1. Ingesting the Data

Place your sample agricultural PDF reports into the `1_data` directory. Then, compile the baseline FAISS vector database by running the ingestion script from the root of the repository:

```bash
python 2_src/01_baseline_rag/ingest.py
```
*Note: This script includes an exponential backoff mechanism to handle Azure API rate limits gracefully.*

### 2. Starting the Inference API

Once the vector store is compiled locally at `vector_store/baseline/`, spin up the FastAPI inference server:

```bash
uvicorn 2_src.01_baseline_rag.main:app --reload --port 8000
```
The API will be live at `http://localhost:8000`. You can view the interactive Swagger documentation by visiting `http://localhost:8000/docs`.

### 3. Querying the Baseline System

To test the system against the evaluation questions, you can send a POST request to the `/query` endpoint. The model is constrained to a temperature of 0.0 for deterministic fact retrieval.

**Example cURL Request:**
```bash
curl -X POST "http://localhost:8000/query" \
     -H "Content-Type: application/json" \
     -d '{"question": "What was the highest yielding wheat variety in the Albany port zone in 2025?"}'
```

**Expected JSON Response:**
```json
{
  "answer": "Scepter (4.2 t/ha).",
  "mean_relevance_score": 0.245,
  "retrieved_context": "...[Concatenated 1000-token chunks]..."
}
```