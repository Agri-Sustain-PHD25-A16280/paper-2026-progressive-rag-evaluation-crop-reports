import os
import shutil
import logging
import asyncio 
import re
import time
import tiktoken
from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from pydantic import BaseModel
from dotenv import load_dotenv

from azure.cosmos import CosmosClient
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter


# --- CONFIGURATION ---
load_dotenv()

# Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

# Reduce noise from common third-party libraries while keeping our app logs at INFO.
# Keep root level at INFO so our own `logging.info(...)` calls are visible.
for noisy in [
    'azure', 'httpx', 'urllib3', 'uvicorn', 'asyncio', 'langchain', 'botocore'
]:
    logging.getLogger(noisy).setLevel(logging.WARNING)

# Env Vars
COSMOS_ENDPOINT = os.getenv("AZURE_COSMOS_ENDPOINT")
COSMOS_KEY = os.getenv("AZURE_COSMOS_KEY")
DATABASE_NAME = os.getenv("AZURE_COSMOS_DB_NAME", "AgenticAIDB")
CONTAINER_NAME = os.getenv("AZURE_COSMOS_CONTAINER_NAME", "KnowledgeBase")

AZURE_CHAT_DEPLOYMENT = os.getenv("AZURE_CHAT_DEPLOYMENT")
AZURE_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")

PDF_DIRECTORY = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../1_data"))

# Stage-1 retrieval pool size. Final context is selected by token budget fill.
CANDIDATE_POOL_K = int(os.getenv("CANDIDATE_POOL_K", "1000"))

# Initialize App
app = FastAPI(title="Advanced Agricultural RAG API")

# --- GLOBAL CLIENTS ---
_cosmos_client = None
_container = None
_embeddings = None
_llm = None

def get_cosmos_client():
    global _cosmos_client, _container
    if _cosmos_client is None:
        _cosmos_client = CosmosClient(COSMOS_ENDPOINT, credential=COSMOS_KEY)
        database = _cosmos_client.get_database_client(DATABASE_NAME)
        _container = database.get_container_client(CONTAINER_NAME)
    return _cosmos_client, _container

def get_embeddings_client():
    global _embeddings
    if _embeddings is None:
        _embeddings = AzureOpenAIEmbeddings(azure_deployment=AZURE_EMBEDDING_DEPLOYMENT)
    return _embeddings

def get_llm_client():
    global _llm
    if _llm is None:
        _llm = AzureChatOpenAI(
            azure_deployment=AZURE_CHAT_DEPLOYMENT,
            temperature=0,
            api_version="2024-08-01-preview"
        )
    return _llm


gen_template = """ You are an expert Grain Grower Data Analyst in Australia. Your task is to answer the growers question using ONLY the provided retrieved context (Set of 
                    chunks). You must strictly adhere to the data; do not use outside knowledge or make assumptions.
                    
                    CONTEXT PROCESSING RULES
                    •	Analyse Query well understand what specific Crop/s, Year/s, Location/s, Trial type/s and Metric user include in the question. 
                    •	Strict Metadata Matching: Verify that the Table Header/Description matches the requested Trial Site/Region exactly. If it does not match, discard that 
                        chunk.
                    •	Analyse the chunks in the context. Context may contain text paragraphs, numbers, Table as a markdown, and flattened raw representations of a table. 
                        (This is important when you receive direct fact retrieval question just one row might be enough but if it is an aggregated or comparative question 
                        whole table is required.)
                    •	Based on the question decide which chunk should be considered. And when considered to table, LLMs often miss data in the middle or bottom of Markdown 
                        tables. You must process whole table using a Row-by-Row Extraction method. And traversal thought the whole table and understand exact cell values based 
                        on the column header and row entity. Do no shuffle or misinterpret values.
                    •	Identify the exact column index for the requested Year/Metric (e.g., if 2022 is the 6th column, only look at index 6). Create an internal list of EVERY 
                        variety name and its value from that specific column. Do not skip the "IMI-TOLERANT" or "Specialty" sections at the bottom of the table.
                    •	If a cell is empty | | or contains "Compromised trial," exclude that variety from the ranking. 
                    •	In the context read from top to bottom. If you found the answer within the top of the context and confident avoid next parts. But be carefull when you 
                        process flattend row data you might feel answer by seen one but you accualy need more. 

                    RESPONSE GENERATION RULES
                    Answer Format: Start directly with the answer sentence.
                    Data Integrity: You must include the numerical value in parentheses next to the variety name (e.g., Variety Name (Value)).
                    Ties: If varieties have the same value, list all of them ( Ex: When ask top 5 things there are 7 row has the same highest value then clearly mention that).
                    No Hallucination: If the specific Site, Year, or Variety is not in the text, respond: "Insufficient data in context."
                    NO REASONING OUTPUT: Do NOT output your internal list, chain of thought, or sorting steps. Output ONLY the final answer.

                    QUESTION: {question}

                    CONTEXT: {context}

                    ANSWER:
                """



gen_prompt = ChatPromptTemplate.from_template(gen_template)

accuracy_template = """
    You are an expert evaluator for a RAG system. Your goal is to determine if the generated 'Answer' is factually supported by the 'Context'.
    Rate the faithfulness of the 'Answer' based ONLY on the 'Context' on a scale of 0-100%.
    0%: The answer is completely unsupported or contradicts the context.
    100%: The answer is fully supported by the context.
    Note: context length is set to high and answer generation might be based on part of the context so be strict in your evaluation.
    The context contains data in Markdown tables. A variety name in a row and a number in a specific column represents the yield for that year. Verify the intersection of the variety and the year column before scoring.
    Ignore minor character encoding differences or missing trademark symbols (e.g., Brumby vs Brumby®) when verifying names.
    Return JSON: {{"score": int}}

    CONTEXT:
    {context}

    ANSWER:
    {answer}
    """

confidence_template = """
    You are an expert evaluator for a RAG system. Your goal is to rate the perceived confidence of the 'Answer's' tone.
    Rate the confidence on a scale of 0-100%.
    0%: Very unconfident (e.g., "I don't know," "it might be...").
    100%: Very confident (e.g., "The answer is...," "It was completed in...").

    Return JSON: {{"score": int}}

    QUERY:
    {question}
    
    ANSWER:
    {answer}
    """

# --- HELPER FUNCTIONS ---

async def get_cosmos_vector_search(query_text: str, k: int = 20):
    """Run the synchronous vector search in a thread to avoid blocking the async event loop."""
    return await asyncio.to_thread(_sync_cosmos_vector_search, query_text, k)


def _sync_cosmos_vector_search(query_text: str, k: int = 20):
    """
    Performs 'Dual-Path' Vector Search with a 50/50 budget split:
    - 50% Text-priority results.
    - 50% Table-priority results.
    
    Includes over-fetching for tables to ensure high-quality weighted matches.
    """
    embeddings_client = get_embeddings_client()
    query_vector = embeddings_client.embed_query(query_text)
    
    # Ensure query_vector is a standard list of floats
    if hasattr(query_vector, "tolist"):
        query_vector = query_vector.tolist()

    # 1. SET BUDGETS (50% Text, 50% Tables)
    k_text = int(k * 0.5) 
    k_tables = int(k * 0.5)
    
    _, container = get_cosmos_client()
    params = [{"name": "@embedding", "value": query_vector}]

    # --- QUERY 1: Text-Focus (50% of k) ---
    sql_text = f"""
    SELECT TOP {k_text} 
        c.id, c.content, c.doc_type, c.source_file, c.page_number, c.crop, c.state,
        VectorDistance(c.content_vector, @embedding) AS score
    FROM c
    WHERE 1=1
    AND UPPER(c.doc_type) != UPPER('table')
    ORDER BY VectorDistance(c.content_vector, @embedding)
    """

    # --- QUERY 2: Table-Focus (Over-fetching candidates for re-ranking) ---
    # We order by caption distance in SQL, then re-rank by weighted distance in Python
    sql_tables = f"""
    SELECT TOP {k} 
        c.id, c.content, c.doc_type, c.source_file, c.page_number, c.crop, c.state,
        VectorDistance(c.caption_vector, @embedding) AS cap_dist,
        VectorDistance(c.content_vector, @embedding) AS cont_dist
    FROM c
    WHERE IS_DEFINED(c.caption_vector) AND ARRAY_LENGTH(c.caption_vector) > 0 AND IS_DEFINED(c.caption)
    ORDER BY VectorDistance(c.caption_vector, @embedding)
    """

    # 2. EXECUTION
    text_results = list(container.query_items(sql_text, params, enable_cross_partition_query=True))
    table_candidates = list(container.query_items(sql_tables, params, enable_cross_partition_query=True))

    # 3. CONSOLIDATION & SAFE RE-RANKING
    final_results = []

    # Safe handling of text results
    for item in text_results:
        item['origin_path'] = 'text_75'
        # item['score'] is already provided by sql_text alias
        final_results.append(item)
    # Safe handling of table candidates with key checks to avoid KeyError
    processed_tables = []
    for item in table_candidates:
        cap_dist = item.get('cap_dist')
        cont_dist = item.get('cont_dist')
        
        if cap_dist is not None and cont_dist is not None:
            # Weighted Distance Formula: 0.8 Caption / 0.2 Content
            item['score'] = (cap_dist * 1) 
            item['origin_path'] = 'table_25'
            processed_tables.append(item)
        elif 'score' in item:
            # Fallback if query returns only a 'score'
            item['origin_path'] = 'table_fallback'
            processed_tables.append(item)
        else:
            # Last resort penalty score
            item['score'] = 2.0
            item['origin_path'] = 'table_error'
            processed_tables.append(item)

    # Sort candidates by our custom weighted score and take the top k_tables
    processed_tables.sort(key=lambda x: x['score'])
    final_results.extend(processed_tables[:k_tables])
    # 4. FINAL GLOBAL SORT (Lowest distance is most relevant)
    final_results.sort(key=lambda x: x['score'])
    return final_results

def background_ingest_task(file_path: str, filename: str):
    """Background ingestion is intentionally disabled in this ablation variant."""
    logging.info(f"Skipping background ingest for {filename} in chunking-only ablation mode.")

# --- API MODELS ---

class QueryRequest(BaseModel):
    question: str
    target_chunk_id: Optional[str] = None


class ElbowGraph(BaseModel):
    metric: str
    image_base64: str
    optimum_k: int


class ScoredAnswer(BaseModel):
    answer: str
    relevance_score: float = 0.0
    processing_time_ms: float = 0.0
    target_chunk_id: Optional[str] = None
    target_chunk_rank: Optional[int] = None
    target_chunk_mrr: float = 0.0
    accuracy_score: int
    confidence_score: int
    chunks: List[str] = []
    retrieved_context: str
    elbow_graphs: List[ElbowGraph] = []
# --- ENDPOINTS ---

@app.post("/query", response_model=ScoredAnswer)
async def query_rag(request: QueryRequest):
    logging.info(f"Received query: {request.question}")
    start_time = time.perf_counter()

    # 1. Stage-1 pure vector retrieval pool for chunking ablation
    # (no metadata filters, no reranking).
    vector_docs = await get_cosmos_vector_search(request.question, k=CANDIDATE_POOL_K)
    logging.warning(f"Retrieved {len(vector_docs)} initial vector documents.")
    if not vector_docs:
        raise HTTPException(status_code=404, detail="No relevant context found.")

    # Optional evaluation hook: compute reciprocal rank for a target chunk ID.
    target_chunk_rank = None
    target_chunk_mrr = 0.0
    hard_coded_target_chunk_id = "0000"  # old: request.target_chunk_id
    if hard_coded_target_chunk_id is not None:
        target_id = str(hard_coded_target_chunk_id)
        for idx, chunk in enumerate(vector_docs, start=1):
            if str(chunk.get("id")) == target_id:
                target_chunk_rank = idx
                target_chunk_mrr = 1.0 / float(idx)
                break

        if target_chunk_rank is not None:
            logging.info(
                "Target chunk %s found at rank %s (MRR=%.6f)",
                target_id,
                target_chunk_rank,
                target_chunk_mrr
            )
        else:
            logging.info("Target chunk %s not found in vector candidate list.", target_id)

    def count_tokens(text: str, model_name: str = "gpt-4") -> int:
        """Returns the number of tokens in a text string."""
        try:
            encoding = tiktoken.encoding_for_model(model_name)
        except KeyError:
            # Fallback to cl100k_base if model not recognized
            encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))

    # Configuration
    TOKEN_LIMIT = 5000# 20000 
    MODEL_NAME = "gpt-4" # or "gpt-4o"

    def build_final_context(candidates, token_limit=20000):
        final_chunks = []
        current_token_count = 0
        # Keep vector ordering only (lower distance is better).
        all_candidates = sorted(candidates, key=lambda x: x.get('score', float('inf')))
        
        for chunk in all_candidates:
            # Measure this chunk's token size
            chunk_text = f"\n--- CHUNK ---\n{chunk['content']}"
            chunk_tokens = count_tokens(chunk_text, MODEL_NAME)
            
            # Check if it fits in the remaining budget
            if current_token_count + chunk_tokens > token_limit:
                logging.info(f"Budget reached. Stopped at {len(final_chunks)} chunks.")
                break
                
            final_chunks.append(chunk)
            current_token_count += chunk_tokens
            
        return final_chunks, current_token_count

    final_chunks, _ = build_final_context(vector_docs, TOKEN_LIMIT)

    # Format context string for LLM (content only - no metadata noise)
    # Add chunk separators and headers for clarity
    separator = "\n" + "-" * 10 + "\n"
    chunks_str = []

    for idx,d in enumerate(final_chunks, 1):
        chunk_header = f"--- CHUNK {idx} , ID {d['id']} ---\n"
        chunks_str.append(chunk_header + d['content'])
    vector_context_str = separator.join(chunks_str)

    # Format context string with metadata for response traceability
    chunks_with_sources = []
    for idx, d in enumerate(reversed(final_chunks), 1):
        chunk_header = f"--- CHUNK {idx} ---\n[Source: {d['source_file']} (p{d['page_number']}) | Score: {d['score']:.4f}]\n"
        chunks_with_sources.append(chunk_header + d['content'])
    vector_context_with_sources = separator.join(chunks_with_sources)
    
    if final_chunks:
        # Assuming VectorDistance (0=Identical). Relevance = 1.0 - AvgDistance
        avg_distance = sum(d['score'] for d in final_chunks) / len(final_chunks)
        relevance_score = avg_distance
    else:
        relevance_score = 1.0

    # Send only content to LLM for generation
    full_context = f"""
    --- VECTOR RETRIEVAL ---
    {vector_context_str}
    """
    
    # 2. Generation
    # Build generation chain lazily (ensure llm is initialized)
    try:
        llm_client = get_llm_client()
        gen_prompt = ChatPromptTemplate.from_template(gen_template)
        generation_chain_local = gen_prompt | llm_client | StrOutputParser()
        answer = generation_chain_local.invoke({
            "context": full_context,
            "question": request.question
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM Generation failed: {e}")

    try:
        # Build judge chains lazily
        llm_client = get_llm_client()
        accuracy_prompt = ChatPromptTemplate.from_template(accuracy_template)
        accuracy_chain_local = accuracy_prompt | llm_client | JsonOutputParser()
        confidence_prompt = ChatPromptTemplate.from_template(confidence_template)
        confidence_chain_local = confidence_prompt | llm_client | JsonOutputParser()

        # Accuracy: evaluate against vector content only (stricter evaluation)
        logging.info("Evaluating accuracy...")
    except Exception:
        acc_res = {"score": -1, "justification": "Error"}
        conf_res = {"score": -1, "justification": "Error"}

    processing_time_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
    return {
        "answer": answer,
        "relevance_score": relevance_score,
        "processing_time_ms": processing_time_ms,
        "target_chunk_id": hard_coded_target_chunk_id,  # old: request.target_chunk_id
        "target_chunk_rank": target_chunk_rank,
        "target_chunk_mrr": round(target_chunk_mrr, 6),
        "accuracy_score": 0,
        "confidence_score": 0,
        "chunks": [str(d.get("id")) for d in final_chunks if d.get("id") is not None],
        "retrieved_context": full_context,
        "elbow_graphs": []
    }

@app.post("/upload")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    try:
        os.makedirs(PDF_DIRECTORY, exist_ok=True)
        # Sanitize filename to prevent path traversal
        safe_name = os.path.basename(file.filename)
        safe_name = safe_name.replace("..", "_")
        file_path = os.path.join(PDF_DIRECTORY, safe_name)
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        logging.info(f"File saved: {safe_name}. Scheduling ingestion...")
        background_tasks.add_task(background_ingest_task, file_path, safe_name)

        return {
            "message": "File uploaded successfully. Processing started in background.",
            "filename": file.filename,
            "status": "processing"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {e}")

@app.get("/")
def read_root():
    return {"message": "Advanced Agricultural RAG API is running."}