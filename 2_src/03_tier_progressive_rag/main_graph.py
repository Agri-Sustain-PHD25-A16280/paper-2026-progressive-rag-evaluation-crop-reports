import os
import shutil
import logging
import asyncio 
import re
import time
import requests
import nltk
import tiktoken
from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from pydantic import BaseModel
from dotenv import load_dotenv
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Azure & LangChain Imports
from azure.cosmos import CosmosClient
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter

import importlib
from importlib import util as importlib_util
from pathlib import Path

ingest_advanced = None
KNOWN_CROPS = []

# --- CONFIGURATION ---
load_dotenv()

# Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

# Reduce noise from common third-party libraries while keeping our app logs at INFO.
# Keep root level at INFO so our own `logging.info(...)` calls are visible.
for noisy in [
    'azure', 'httpx', 'neo4j', 'urllib3', 'uvicorn', 'asyncio', 'langchain', 'botocore'
]:
    logging.getLogger(noisy).setLevel(logging.WARNING)

# Env Vars
COSMOS_ENDPOINT = os.getenv("AZURE_COSMOS_ENDPOINT")
COSMOS_KEY = os.getenv("AZURE_COSMOS_KEY")
DATABASE_NAME = os.getenv("AZURE_COSMOS_DB_NAME", "AgenticAIDB")
CONTAINER_NAME = os.getenv("AZURE_COSMOS_CONTAINER_NAME", "KnowledgeBase")

AZURE_CHAT_DEPLOYMENT = os.getenv("AZURE_CHAT_DEPLOYMENT")
AZURE_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")
PDF_DIRECTORY = "./data"
# Metadata filter lists (loaded from env vars, comma-separated)
# Example: KNOWN_STATES="Western Australia,Queensland" KNOWN_REGIONS="Albony,Region2"
KNOWN_STATES = [s.strip() for s in os.getenv("KNOWN_STATES", "").split(",") if s.strip()]
KNOWN_REGIONS = [r.strip() for r in os.getenv("KNOWN_REGIONS", "").split(",") if r.strip()]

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

graph = None

def get_graph_client():
    """Lazy loads the Neo4j Graph connection."""
    global graph
    if graph is None:
        try:
            # Re-use the setup function from your ingest script to ensure consistency
            lazy_import_ingest()
            if ingest_advanced:
                graph, _ = ingest_advanced.setup_graph_store()
                logging.info("Neo4j Graph connection established.")
            else:
                logging.error("Ingest module missing, cannot connect to Graph.")
        except Exception as e:
            logging.error(f"Failed to connect to Neo4j: {e}")
    return graph

def lazy_import_ingest():
    """Import the ingest module lazily to avoid import-time failures if env vars are missing."""
    global ingest_advanced, KNOWN_CROPS
    if ingest_advanced is None:
        try:
            module_path = Path(__file__).resolve().with_name("advanced_ingest.py")
            spec = importlib_util.spec_from_file_location("advanced_ingest", module_path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Unable to load module from {module_path}")
            ingest_advanced = importlib_util.module_from_spec(spec)
            spec.loader.exec_module(ingest_advanced)
            KNOWN_CROPS = getattr(ingest_advanced, "KNOWN_CROPS", [])
            logging.info("Imported ingest module lazily.")
        except Exception as e:
            logging.warning(f"Could not import ingest module: {e}")


def ensure_nltk_resources():
    """Download NLTK resources only if they are missing."""
    resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
    ]
    for resource_path, package_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package_name, quiet=True)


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

# 3. Entity Extraction for Graph Search
# We inject the KNOWN_CROPS list so the LLM knows what matters!
entity_extract_template = """
Extract the key agricultural entities from the question to query a knowledge graph.
Focus on: Crops, Varieties, Zones, Locations, and Diseases.

Known Crop Types to look for: {known_crops}

Return them as a comma-separated list of strings. Do not add labels, just the names.
If none, return "NONE".

QUESTION: {question}
"""

def extract_metadata_filters(query_text: str):

    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import JsonOutputParser

    # Local known crops fallback (upper-case for easier matching)
    KNOWN_CROPS_LOCAL = [
        "WHEAT", "BARLEY", "CANOLA", "FABA BEAN", "FIELD PEA", "LENTIL",
        "LUPIN", "OAT", "SORGHUM", "MAIZE", "SAFFLOWER", "CHICKPEA",
    ]
    KNOWN_STATES = [
        "North",
        "South",
        "West"
    ]
    KNOWN_REGIONS = [
        "Central New South Wales",
        "Central Queensland",
        "Northern New South Wales",
        "Southern New South Wales",
        "Southern Queensland",
        "Central south australia (mid north & yorke peninsula)",
        "Eyre Peninsula",
        "High rainfall south australia, victoria and tasmania",
        "Mallee South Australia and Victoria",
        "Northern Victoria",
        "Wimmera & Upper South East South",
        "Albany",
        "Esperance",
        "Geraldton",
        "Kwinana East",
        "Kwinana West"
    ]

    def _ensure_list_raw(v):
        if v is None:
            return []
        if isinstance(v, list):
            return [str(x).strip() for x in v if str(x).strip()]
        return [str(v).strip()]

    text = str(query_text or "").strip()
    text_lower = text.lower()

    # Regex / substring based extraction
    matched_states = []
    for s in KNOWN_STATES:
        if not s:
            continue
        if s.lower() in text_lower:
            matched_states.append(s)
    # common abbreviations -> map to canonical state name where possible
    abbrev_map = {
        "nsw": "New South Wales",
        "qld": "Queensland",
        "sa": "South Australia",
        "vic": "Victoria",
        "tas": "Tasmania",
        "wa": "Western Australia",
    }
    for abbr, full in abbrev_map.items():
        if re.search(rf"\b{abbr}\b", text_lower) and full not in matched_states:
            # prefer a known state that contains this full name if available
            for s in KNOWN_STATES:
                if full.lower() in s.lower():
                    matched_states.append(s)
                    break

    matched_regions = []
    for r in KNOWN_REGIONS:
        if not r:
            continue
        if r.lower() in text_lower:
            matched_regions.append(r)

    matched_crops = []
    for c in KNOWN_CROPS_LOCAL:
        if c.lower() in text_lower:
            matched_crops.append(c)

    # Years
    years_full = re.findall(r"\b((?:19|20)\d{2})\b", text)

    # Performance metrics heuristics
    metric_keywords = ["yield", "protein", "sowing date", "rainfall", "end point royalty", "epr", "test weight"]
    matched_metrics = [kw for kw in metric_keywords if kw in text_lower]

    # If regex found everything, return early
    found_any = bool(matched_states and matched_regions and matched_crops and years_full and matched_metrics)

    # If some fields missing, call LLM prompt for structured extraction
    llm_results = {}
    try:
        # Build and call LLM only when needed
        if not found_any:
            prompt_text = """
Extract agricultural search keywords from the question using the rules and
NVT taxonomy below.

NVT TAXONOMY
North: Central New South Wales, Central Queensland, Northern New South Wales,
       Southern New South Wales, Southern Queensland
South: Central south australia (mid north & yorke peninsula), Eyre Peninsula,
       'High rainfall south australia, victoria and tasmania',
       Mallee South Australia and Victoria, Northern Victoria,
       Wimmera & upper south east south
West:  Albany, Esperance, Geraldton, Kwinana East, Kwinana West

EXTRACTION RULES
Always extract (if mentioned):
- Crop name eg: [
        "WHEAT", "BARLEY", "CANOLA", "FABA BEAN", "FIELD PEA", "LENTIL",
        "LUPIN", "OAT", "SORGHUM", "MAIZE", "SAFFLOWER", "CHICKPEA",
    ]
- Year / reporting period
- Performance metrics or attributes — only if explicitly stated
- location: State (strict to these 3 states: West, South, North)
            , trial site

For location, follow this priority order:

 STEP 1 — Explicit state/ region match
 If the question directly names an NVT region from the taxonomy above,
 use it exactly.

STEP 2 —Not- Explicit state/ region match
 If the question indirectly names an NVT region from the taxonomy above,
 Match it for above taxonomu.
Only normalize if the abbreviation or shorthand clearly and unambiguously refers to one NVT region. If ambiguous, extract the state name as-is and skip region mapping.

 STEP 3 — Explicit city/ trial site match
 If the question names a known trial site (e.g. Emerald, Springsure), map it to the closest NVT region(s) from the above taxonomy.

 STEP 4 — No location signal at all
 If no location can be determined through steps 1-3, skip state and region.

OUTPUT RULES
- Do not add terms beyond what the question states or what NVT taxonomy mapping in Steps 1-3 produces
- Do not paraphrase or rephrase extracted crop names, metrics, or trial sites
- If a field has no value, output an empty array []
- Output ONLY the JSON object below, no explanation

QUESTION: {question}

Output:
{{ "Crop name": [], "Year": [], "State": [], "Region": [], "Trial site": [], "Performance metrics or attributes": [] }}
"""
            llm = get_llm_client()
            prompt = ChatPromptTemplate.from_template(prompt_text)
            chain = prompt | llm | JsonOutputParser()
            llm_results = chain.invoke({"question": query_text})
    except Exception as e:
        logging.warning(f"LLM metadata extraction failed: {e}")

    # Reconcile: prefer regex/substr hits; fall back to LLM output
    def _take(regex_list, llm_list):
        if regex_list:
            return regex_list
        if not llm_list:
            return []
        # normalize llm outputs to list
        if isinstance(llm_list, list):
            return [str(x).strip() for x in llm_list if str(x).strip()]
        return [str(llm_list).strip()]

    final_states = _take(matched_states, llm_results.get("State") if isinstance(llm_results, dict) else None)
    final_regions = _take(matched_regions, llm_results.get("Region") if isinstance(llm_results, dict) else None)
    final_crops = _take(matched_crops, llm_results.get("Crop name") if isinstance(llm_results, dict) else None)
    final_trial_sites = _take([], llm_results.get("Trial site") if isinstance(llm_results, dict) else None)
    final_metrics = _take(matched_metrics, llm_results.get("Performance metrics or attributes") if isinstance(llm_results, dict) else None)
    final_years = years_full or (llm_results.get("Year") if isinstance(llm_results, dict) else [])

    # Ensure all outputs are lists of strings
    def _norm_list(v):
        if v is None:
            return []
        if isinstance(v, list):
            return [str(x).strip() for x in v if str(x).strip()]
        return [str(v).strip()]
    
    # Validation function: filter values against a known list (case-insensitive)
    def _validate_against_known(values_list: list, known_list: list) -> list:
        """Filter values_list to keep only items that match (case-insensitive) against known_list."""
        if not values_list or not known_list:
            logging.warning(f"_validate_against_known: Empty input - values_list={values_list}, known_list={known_list}")
            return []
        
        logging.info(f"_validate_against_known: Starting validation")
        logging.info(f"  Input values_list: {values_list}")
        logging.info(f"  Known list: {known_list}")
        
        known_list_lower = [str(k).lower().strip() for k in known_list]
        validated = []
        
        for val in values_list:
            val_lower = str(val).lower().strip()
            logging.debug(f"  Checking value: '{val}' (normalized: '{val_lower}')")
            matched = False
            
            # Find the original value from known_list that matches (case-insensitive)
            for known_val in known_list:
                known_val_lower = str(known_val).lower().strip()
                if val_lower == known_val_lower:
                    validated.append(known_val)
                    logging.info(f"    ✓ MATCH FOUND: '{val}' -> '{known_val}'")
                    matched = True
                    break
            
            if not matched:
                logging.warning(f"    ✗ NO MATCH: '{val}' not found in known list")
        
        logging.info(f"_validate_against_known: Final validated list: {validated}")
        return validated
    
    # Normalize and validate each field
    norm_states = _norm_list(final_states)
    norm_regions = _norm_list(final_regions)
    norm_crops = _norm_list(final_crops)
    norm_trial_sites = _norm_list(final_trial_sites)
    norm_metrics = _norm_list(final_metrics)
    
    # Filter against known lists
    validated_states = _validate_against_known(norm_states, KNOWN_STATES)
    validated_regions = _validate_against_known(norm_regions, KNOWN_REGIONS)
    validated_crops = _validate_against_known(norm_crops, KNOWN_CROPS_LOCAL)

    return {
        "states": validated_states,
        "regions": validated_regions,
        "crops": validated_crops,
        "trial_sites": norm_trial_sites,
        "performance_metrics": norm_metrics,
        "years": "",#_norm_list(final_years),
    }



# --- HELPER FUNCTIONS ---

async def get_cosmos_vector_search(query_text: str, k: int = 5, metadata_filters: dict = None):
    """Run the synchronous vector search in a thread to avoid blocking the async event loop."""
    return await asyncio.to_thread(_sync_cosmos_vector_search, query_text, k, metadata_filters)


# def _sync_cosmos_vector_search(query_text: str, k: int = 5, metadata_filters: dict = None):
#     """
#     Performs 'Dual-Path' Vector Search with optional metadata filtering:
#     1. Searches 'content_vector' (Best for Text & Rows)
#     2. Searches 'caption_vector' (Best for Tables - more focused/curated)
#     3. Merges with weighted scoring: 0.1 * content + 0.9 * caption
    
#     Metadata filters: If multiple values found (e.g., wheat AND barley), uses OR logic.
#     Example: If crops=["Wheat", "Barley"] -> WHERE (crop='Wheat' OR crop='Barley')
    
#     Rationale: Content vectors often have low scores due to table volume.
#     Captions are more meaningful, so we weight them heavily (0.9).
#     """
#     embeddings_client = get_embeddings_client()
#     query_vector = embeddings_client.embed_query(query_text)
    
#     # Build WHERE clause from metadata filters (supports multiple values with OR)
#     where_conditions = []
#     if metadata_filters:
#         if metadata_filters.get("states"):
#             states_or = " OR ".join([f"UPPER(c.state) = UPPER('{s}')" for s in metadata_filters['states']])
#             where_conditions.append(f"({states_or})")
#         if metadata_filters.get("regions"):
#             regions_or = " OR ".join([f"UPPER(c.region) = UPPER('{r}')" for r in metadata_filters['regions']])
#             where_conditions.append(f"({regions_or})")
#         if metadata_filters.get("crops"):
#             crops_or = " OR ".join([f"UPPER(c.crop) = UPPER('{c}')" for c in metadata_filters['crops']])
#             where_conditions.append(f"({crops_or})")
    
#     where_clause = "WHERE 1=1" if not where_conditions else "WHERE " + " AND ".join(where_conditions)
    
#     # --- QUERY 1: Content Vector Search with metadata filtering ---
#     sql_content = f"""
#     SELECT TOP {k} 
#         c.id, c.content, c.doc_type, c.source_file, c.page_number, 
#         VectorDistance(c.content_vector, @embedding) AS score
#     FROM c
#     {where_clause}
#     ORDER BY VectorDistance(c.content_vector, @embedding)
#     """
    
#     # --- QUERY 2: Caption Vector Search with metadata filtering ---
#     sql_caption = f"""
#     SELECT TOP {k} 
#         c.id, c.content, c.doc_type, c.source_file, c.page_number, 
#         VectorDistance(c.caption_vector, @embedding) AS score
#     FROM c
#     {where_clause} AND IS_DEFINED(c.caption_vector) AND ARRAY_LENGTH(c.caption_vector) > 0 AND IS_DEFINED(c.caption)
#     ORDER BY VectorDistance(c.caption_vector, @embedding)
#     """
    
#     # Execute (Sequential for now, can be parallelized with asyncio)
#     _, container = get_cosmos_client()
#     content_results = list(container.query_items(
#         query=sql_content,
#         parameters=[{"name": "@embedding", "value": query_vector}],
#         enable_cross_partition_query=True
#     ))
    
#     caption_results = list(container.query_items(
#         query=sql_caption,
#         parameters=[{"name": "@embedding", "value": query_vector}],
#         enable_cross_partition_query=True
#     ))
    
#     # --- FUSION & WEIGHTED SCORING ---
#     # Step 1: Add all content results as baseline
#     merged_results = {}
#     for item in content_results:
#         merged_results[item['id']] = item
    
#     # Step 2: Process caption results with weighted scoring (only if captions exist)
#     # Weighted formula: 0.1 * content_score + 0.9 * caption_score
#     # - If doc in both: use actual content_score
#     # - If doc only in captions: treat content_score as 0 (weighted: 0.9 * caption_score)
#     if caption_results:
#         for caption_item in caption_results:
#             doc_id = caption_item['id']
#             caption_score = caption_item['score']
            
#             if doc_id in merged_results:
#                 # Document has both content and caption - blend them
#                 content_score = merged_results[doc_id]['score']
#                 weighted_score = 0.1 * content_score + 0.9 * caption_score
#             else:
#                 # Document only has caption - apply formula with content_score=0
#                 # This gives: 0.1 * 0 + 0.9 * caption_score = 0.9 * caption_score
#                 weighted_score = 0.1 * 0 + 0.9 * caption_score
#                 # Add the caption item to results
            
#             caption_item['score'] = weighted_score
#             merged_results[doc_id] = caption_item
    
#     # Step 3: Sort by score (ASCENDING because VectorDistance is 'distance', lower is better)
#     final_results = list(merged_results.values())
#     final_results.sort(key=lambda x: x['score'])
    
#     return final_results[:k]

def build_where_clause(metadata_filters: dict) -> str:
    """
    Constructs a SQL WHERE clause for Cosmos DB.
    Example Input: {"crops": ["Wheat", "Barley"], "states": ["WA"]}
    Example Output: "WHERE (UPPER(c.crop) = UPPER('Wheat') OR UPPER(c.crop) = UPPER('Barley')) AND (UPPER(c.state) = UPPER('WA'))"
    """
    where_conditions = []

    where_conditions.append("(NOT IS_DEFINED(c.doc_type) OR UPPER(c.doc_type) != UPPER('table_row'))")
    
    if not metadata_filters:
        return "WHERE 1=1"
    
    # Process Regions
    if metadata_filters.get("regions"):
        regions_or = " OR ".join([f"UPPER(c.region) = UPPER('{r}')" for r in metadata_filters['regions']])
        where_conditions.append(f"({regions_or})")

        # Process Crops
        if metadata_filters.get("crops"):
            crops_or = " OR ".join([f"UPPER(c.crop) = UPPER('{c}')" for c in metadata_filters['crops']])
            where_conditions.append(f"({crops_or})")

    # Process States
    elif metadata_filters.get("states"):
        states_or = " OR ".join([f"UPPER(c.state) = UPPER('{s}')" for s in metadata_filters['states']])
        where_conditions.append(f"({states_or})")
        
        # Process Crops
        if metadata_filters.get("crops"):
            crops_or = " OR ".join([f"UPPER(c.crop) = UPPER('{c}')" for c in metadata_filters['crops']])
            where_conditions.append(f"({crops_or})")

    # Process Crops
    elif metadata_filters.get("crops"):
        crops_or = " OR ".join([f"UPPER(c.crop) = UPPER('{c}')" for c in metadata_filters['crops']])
        where_conditions.append(f"({crops_or})")

        

        
    # Join all groups with AND
    if not where_conditions:
        return "WHERE 1=1"
    
    return "WHERE " + " AND ".join(where_conditions)

def preprocess_text(text: str) -> List[str]:
    """Basic NLP cleaning: lowercase, alphanumeric only, stopword removal, lemmatization."""
    ensure_nltk_resources()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text.lower())
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    
    tokens = text.split()
    clean_tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in stop_words]
    return list(set(clean_tokens)) 

def _sync_cosmos_vector_search(query_text: str, k: int = 20, metadata_filters: dict = None):
    """
    Performs 'Dual-Path' Vector Search with a 75/25 budget split:
    - 75% Text-priority results.
    - 25% Table-priority results.
    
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
    
    where_clause = build_where_clause(metadata_filters)
    _, container = get_cosmos_client()
    params = [{"name": "@embedding", "value": query_vector}]

    # --- QUERY 1: Text-Focus (50% of k) ---
    sql_text = f"""
    SELECT TOP {k_text} 
        c.id, c.content, c.doc_type, c.source_file, c.page_number, c.crop, c.state,
        VectorDistance(c.content_vector, @embedding) AS score
    FROM c
    {where_clause}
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
    {where_clause} AND IS_DEFINED(c.caption_vector) AND ARRAY_LENGTH(c.caption_vector) > 0 AND IS_DEFINED(c.caption)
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
    # Rank table candidates with keyword overlap scoring.
    try:
        # Build keyword string from metadata_filters to avoid extra LLM calls
        kw_parts = []
        if metadata_filters:
            for fld in ["trial_sites", "performance_metrics", "years"]:
                vals = metadata_filters.get(fld) or []
                if isinstance(vals, (list, tuple)):
                    kw_parts.extend([str(v) for v in vals if v])
                elif vals:
                    kw_parts.append(str(vals))
        keyword_string = " ".join(kw_parts).strip()
        table_candidates = asyncio.run(
            calculate_keyword_scores(query_text, table_candidates, keyword_string=keyword_string if keyword_string else None)
        )
    except Exception as e:
        logging.warning(f"Keyword-score reranking failed for table candidates, falling back to vector score: {e}")

    processed_tables = []
    for item in table_candidates:
        kw_score = item.get('kw_score', 0.0)
        # Keep ascending sort semantics in global pipeline by converting to distance-like score.
        item['score'] = 1.0 - kw_score
        item['origin_path'] = 'table_25_kw'
        processed_tables.append(item)

    # Sort candidates by keyword score (highest first) and keep top table budget.
    processed_tables.sort(key=lambda x: x.get('kw_score', 0.0), reverse=True)
    final_results.extend(processed_tables[:k_tables])
    # 4. FINAL GLOBAL SORT (Lowest distance is most relevant)
    final_results.sort(key=lambda x: x['score'])
    return final_results

# async def extract_search_keywords(question: str) -> str:
#     """Uses LLM to strip noise and return only domain-specific keywords."""
#     keyword_extract_template = """
#                                     Extract only the core agricultural search terms and metadata needed to retrieve relevant document chunks. 
                                    
#                                     Rules: 
#                                     - Remove question intent, reasoning, and counts, Adjectives
#                                     - Keep only domain-specific entities explicitly mentioned 
#                                     - Do not normalize, paraphrase, or rephrase 
#                                     - Do not infer or add missing terms 
#                                     - Output raw terms exactly as they appear in the question 
                                    
#                                     extract only: 
#                                     - Location 
#                                     - Crop name
#                                     - Year 
#                                     - Performance metrics or attributes (only if explicitly stated) 
                                    
#                                     QUESTION: {question}
                                    
#                                     Output: Single space-separated string of keywords.
#                                 """
#     llm = get_llm_client()
#     prompt = ChatPromptTemplate.from_template(keyword_extract_template)
#     chain = prompt | llm | StrOutputParser()
#     try:
#         # Returns a string like "Gnowangerup Main Season Wheat 2022 Yield"
#         keyword_string = await chain.ainvoke({"question": question})
#         return keyword_string
#     except Exception as e:
#         logging.error(f"Keyword extraction failed, falling back to raw query: {e}")
#         return question




async def calculate_keyword_scores(query: str, chunks: List[dict], keyword_string: Optional[str] = None) -> List[dict]:
    """Calculates query-to-chunk overlap ratio to avoid length bias.

    Accepts an optional `keyword_string` composed from `metadata_filters` so
    we avoid extra LLM calls. If `keyword_string` is None, fallback to using
    the raw `query` text.
    """
    if keyword_string:
        filtered_query = keyword_string
    else:
        # Fallback: use raw query (previously this invoked an LLM to extract keywords)
        filtered_query = query
    logging.info(f"Original Query: {query}")
    logging.info(f"Using Filtered Keywords: {filtered_query}")

    query_keywords = preprocess_text(filtered_query)
    
    if not query_keywords:
        for c in chunks:
            c['kw_score'] = 0.0
        return chunks

    scored_chunks = []
    for chunk in chunks:
        # logging.error("-----------------")
        # We use 'content' for matching because it has the full markdown table data
        content_keywords = set(preprocess_text(chunk.get('content', '')))
        
        # Count matches
        matches = sum(1 for k in query_keywords if k in content_keywords)
        
        # Score = (Matches / Total Query Keywords) 
        # This tells us how much of the user's intent is in this chunk.
        chunk['kw_score'] = matches / len(query_keywords)
        scored_chunks.append(chunk)
        # logging.error(f"Chunk ID: {chunk.get('id')} \nquery_keywords: {query_keywords} \ncontent_keywords: {content_keywords} \nScore: {chunk['kw_score']} \nMatches: {matches} ")
    # Sort by keyword score descending
    scored_chunks.sort(key=lambda x: x['kw_score'], reverse=True)
    return scored_chunks

def get_graph_search(query_text: str):
    """
    Performs a keyword/entity lookup in Neo4j.
    """
    # GET THE CLIENT HERE
    graph_client = get_graph_client()

    if not graph_client:
        return "Graph DB unavailable."

    # Ensure ingest module is available for known crops
    lazy_import_ingest()

    # Build and run entity extraction chain lazily (so LLM client is available)
    llm = get_llm_client()
    prompt = ChatPromptTemplate.from_template(entity_extract_template)
    entity_chain_local = prompt | llm | StrOutputParser()
    known_crops_str = ", ".join(KNOWN_CROPS) if KNOWN_CROPS else ""
    entities_str = entity_chain_local.invoke({
        "question": query_text,
        "known_crops": known_crops_str
    })
    
    if not entities_str or entities_str.strip().upper() == "NONE":
        return ""
    
    entities = [e.strip() for e in entities_str.split(",")]
    graph_context = []
    
    for entity in entities:
        # Cypher query: Find node and 1-hop neighbors
        # Basic sanitization to reduce injection risk (escape single quotes)
        safe_entity = entity.replace("'", "\\'")
        query = f"""
        MATCH (n)-[r]-(m)
        WHERE toLower(n.id) CONTAINS toLower('{safe_entity}') OR toLower(n.name) CONTAINS toLower('{safe_entity}')
        RETURN n.id AS source, type(r) AS rel, m.id AS target, m.name AS target_name
        LIMIT 5
        """
        try:
            results = graph_client.query(query)
            for r in results:
                target_label = r.get('target_name') or r.get('target')
                fact = f"{r['source']} {r['rel']} {target_label}"
                graph_context.append(fact)
        except Exception as e:
            logging.warning(f"Graph query failed for {entity}: {e}")

    return "\n".join(graph_context)

def background_ingest_task(file_path: str, filename: str):
    """Wrapper to run the ingest_advanced logic in the background."""
    logging.info(f"STARTING BACKGROUND INGEST for {filename}")
    try:
        lazy_import_ingest()
        if ingest_advanced is None:
            logging.error("Ingest module unavailable; skipping background ingest.")
            return

        # Re-use setup from ingest module
        graph_store, transformer = ingest_advanced.setup_graph_store()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

        result = ingest_advanced.analyze_pdf(file_path)

        # Run processing
        processed_data = ingest_advanced.process_document_content(
            result, filename, text_splitter, graph_store, transformer
        )

        # Upload
        if processed_data:
            # Ensure we have a container client from the lazy getter
            _, container = get_cosmos_client()
            ingest_advanced.vectorize_and_upload(processed_data, container)
            logging.info(f"BACKGROUND INGEST FINISHED for {filename}")
        else:
            logging.warning(f"No data processed for {filename}")

    except Exception as e:
        logging.error(f"BACKGROUND INGEST FAILED for {filename}: {e}")


# --- API MODELS ---

class QueryRequest(BaseModel):
    question: str
    # target_chunk_id: Optional[str] = None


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
    # accuracy_justification: str
    # confidence_justification: str
    retrieved_context: str
    elbow_graphs: List[ElbowGraph] = []


# --- ENDPOINTS ---

@app.post("/query", response_model=ScoredAnswer)
async def query_rag(request: QueryRequest):
    logging.info(f"Received query: {request.question}")
    start_time = time.perf_counter()
    target_chunk_id = "00000"

    # 0. Extract metadata filters using keyword matching (no LLM call needed)
    metadata_filters = extract_metadata_filters(request.question)
    if metadata_filters["states"] or metadata_filters["regions"] or metadata_filters["crops"]:
        logging.info(f"Extracted metadata filters: {metadata_filters}")
    
    # 1. Hybrid Retrieval with metadata filtering
    # Use configurable retrieval count (RETRIEVAL_K). You can override with env var RETRIEVAL_K.
    # vector_docs = await get_cosmos_vector_search(request.question, k=RETRIEVAL_K, metadata_filters=metadata_filters)
    # 1. Fetch large pool (Stage 1)
    vector_docs = await get_cosmos_vector_search(request.question, k=1000, metadata_filters=metadata_filters)
    logging.warning(f"Retrieved {len(vector_docs)} initial vector documents.")
    if not vector_docs:
        raise HTTPException(status_code=404, detail="No relevant context found.")

    # Build keyword string from extracted metadata to avoid extra LLM calls
    kw_parts = []
    for fld in ["trial_sites", "performance_metrics", "years"]:
        vals = metadata_filters.get(fld) or []
        if isinstance(vals, (list, tuple)):
            kw_parts.extend([str(v) for v in vals if v])
        elif vals:
            kw_parts.append(str(vals))
    keyword_string = " ".join(kw_parts).strip()
    kw_docs = await calculate_keyword_scores(request.question, vector_docs, keyword_string=keyword_string if keyword_string else None)

    # Optional evaluation hook: compute reciprocal rank for a target chunk ID.
    target_chunk_rank = None
    target_chunk_mrr = 0.0
    # if request.target_chunk_id is not None:
    #     target_id = str(request.target_chunk_id)
    #     for idx, chunk in enumerate(kw_docs, start=1):
    #         if str(chunk.get("id")) == target_id:
    #             target_chunk_rank = idx
    #             target_chunk_mrr = 1.0 / float(idx)
    #             break
    #     if target_chunk_rank is not None:
    #         logging.info(
    #             "Target chunk %s found at rank %s (MRR=%.6f)",
    #             target_id,
    #             target_chunk_rank,
    #             target_chunk_mrr
    #         )
    #     else:
    #         logging.info("Target chunk %s not found in keyword-score candidate list.", target_id)
    for idx, chunk in enumerate(kw_docs, start=1):
        if str(chunk.get("id")) == target_chunk_id:
            target_chunk_rank = idx
            target_chunk_mrr = 1.0 / float(idx)
            break
    if target_chunk_rank is not None:
        logging.info(
            "Target chunk %s found at rank %s (MRR=%.6f)",
            target_chunk_id,
            target_chunk_rank,
            target_chunk_mrr
        )
    else:
        logging.info("Target chunk %s not found in keyword-score candidate list.", target_chunk_id)

    def count_tokens(text: str, model_name: str = "gpt-4") -> int:
        try:
            encoding = tiktoken.encoding_for_model(model_name)
        except KeyError:
            encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))

    # Configuration
    TOKEN_LIMIT = 5000# 20000 
    MODEL_NAME = "gpt-4" # or "gpt-4o"

    def build_final_context(candidates, token_limit=20000):
        final_chunks = []
        current_token_count = 0
        all_candidates = sorted(candidates, key=lambda x: x.get('kw_score', 0.0), reverse=True)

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

    final_chunks, _ = build_final_context(kw_docs, TOKEN_LIMIT)
    final_chunks.sort(key=lambda x: x.get('kw_score', 0.0), reverse=True)

    # Format context string for LLM (content only - no metadata noise)
    # Add chunk separators and headers for clarity
    separator = "\n" + "-" * 10 + "\n"
    chunks_str = []
    # for idx, d in enumerate(reversed(vector_docs), 1):
    #     chunk_header = f"--- CHUNK {idx} ---\n"
    #     chunks_str.append(chunk_header + d['content'])
    # vector_context_str = separator.join(chunks_str)

    for idx,d in enumerate(final_chunks, 1):
        chunk_header = f"--- CHUNK {idx} , ID {d['id']} ---\n"
        chunks_str.append(chunk_header + d['content'])
    vector_context_str = separator.join(chunks_str)

    if final_chunks:
        avg_distance = sum(d['score'] for d in final_chunks) / len(final_chunks)
        relevance_score = avg_distance
        # Clamp to [0,1]
        # relevance_score = max(0.0, min(1.0, relevance_score))
    else:
        relevance_score = 1.0

    graph_context_str = get_graph_search(request.question)

    # Send only content to LLM for generation
    full_context = f"""
    --- VECTOR RETRIEVAL ---
    {vector_context_str}
    
    --- KNOWLEDGE GRAPH FACTS ---
    {graph_context_str if graph_context_str else "No specific graph facts found."}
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
        # answer ="disable"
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
        logging.info("Evaluating accuracy..................................................................................")
        # acc_res = accuracy_chain_local.invoke({"context": vector_context_str, "answer": answer})
        # conf_res = confidence_chain_local.invoke({"question": request.question, "answer": answer})
    except Exception:
        acc_res = {"score": -1, "justification": "Error"}
        conf_res = {"score": -1, "justification": "Error"}

    processing_time_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
    return {
        "answer": answer,
        "relevance_score": relevance_score,
        "processing_time_ms": processing_time_ms,
        "target_chunk_id": target_chunk_id,
        "target_chunk_rank": target_chunk_rank,
        "target_chunk_mrr": round(target_chunk_mrr, 6),
        # "accuracy_score": acc_res.get("score", 0),
        # "confidence_score": conf_res.get("score", 0),
        "accuracy_score": 0,
        "confidence_score": 0,
        "chunks": [str(d.get("id")) for d in final_chunks if d.get("id") is not None],
        # "accuracy_justification": acc_res.get("justification", "N/A"),
        # "confidence_justification": conf_res.get("justification", "N/A"),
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