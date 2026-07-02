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

## Tier 1: General LLM Benchmark (No-Retrieval Baseline)

The first tier (`2_src/01_tier_non_retrieval_LLM/`) evaluates the zero-shot performance of the generative models against the agricultural question pool without any external document retrieval. It uses an LLM-as-a-judge framework to establish the baseline factual precision.

### Executing the Benchmark

Ensure evaluation dataset (`RAG_Question_Pool.xlsx`) is placed in the `1_data` directory. Then, execute the benchmark from the root of the repository:

```bash
python 2_src/01_tier_non_retrieval_LLM/general_LLM.py
```
*Note: This script will output graded matrices (`RAG_Question_Pool_answered_processed.xlsx`) back into the `1_data` folder and print the stratified accuracy breakdown to the terminal.*

---

## Tier 2: Baseline RAG Architecture

The _second tier_ (`2_src/02_tier_baseline_rag/`) implements a standard, unstructured vector retrieval pipeline. Documents are segmented using a strict 1000-character recursive character splitter without structural awareness, embedded, and stored in a local FAISS index.

### 1. Ingesting the Data

Place your sample agricultural PDF reports (Supplementary Materials Table 01) into the `1_data` directory. Then, compile the baseline FAISS vector database by running the ingestion script from the root of the repository:

```bash
python 2_src/02_tier_baseline_rag/ingest.py
```
*Note: This script includes an exponential backoff mechanism to handle Azure API rate limits gracefully.*

### 2. Starting the Inference API

Once the vector store is compiled locally at `vector_store/baseline/`, spin up the FastAPI inference server:

```bash
uvicorn 2_src.02_tier_baseline_rag.main:app --reload --port 8000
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
  "relevance_score": 0.245,
  "retrieved_context": "...[Concatenated 1000-token chunks]..."
}
```
---

## Tier 3: Progressive RAG Variants

The _third tier_ (`2_src/03_tier_progressive_rag/`) implements the progressive RAG architecture used in the ablation study. This tier starts with `advanced_ingest.py`, which preprocesses the crop report PDFs and prepares the richer metadata, vector, and graph-ready stores used by the progressive variants.

This tier relies on Azure Document Intelligence, Azure Cosmos DB, Azure OpenAI, and Neo4j. The goal is to test whether structured preprocessing and entity-level relationships improve retrieval quality on semi-structured crop reports.

### 1. Run the Advanced Ingestion Step

Start by running the preprocessing script from the root of the repository:

```bash
python 2_src/03_tier_progressive_rag/advanced_ingest.py
```

### 2. Run the Progressive Variants Separately

After ingestion is complete, run the individual main files separately depending on which variant you want to compare across questions:

```bash
python 2_src/03_tier_progressive_rag/main_graph.py
python 2_src/03_tier_progressive_rag/main_retrieval_Improved.py
python 2_src/03_tier_progressive_rag/main_meta_data_Ingestion.py
```

The metadata-ingestion variant is intentionally disabled as an ablation control in the current codebase and should be described that way in the manuscript.
