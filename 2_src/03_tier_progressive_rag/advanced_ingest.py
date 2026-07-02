import os
import uuid
import json
import time
import logging
import re
from dotenv import load_dotenv
from typing import List, Dict, Any, Union, Mapping
from functools import wraps

from azure.core.credentials import AzureKeyCredential
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import AnalyzeResult
from azure.cosmos import CosmosClient, PartitionKey

from langchain_neo4j import Neo4jGraph
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_core.documents import Document

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from pydantic import BaseModel, Field
from collections.abc import Mapping

# --- Load Environment Variables ---
load_dotenv()

# --- Logging Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
for noisy in [
    'azure', 'httpx', 'neo4j', 'urllib3', 'asyncio', 'langchain', 'botocore'
]:
    logging.getLogger(noisy).setLevel(logging.WARNING)


# --- CONFIGURATION ---
PDF_DIRECTORY = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../1_data"))

# --- METADATA CONFIGURATION ---
KNOWN_CROPS = [
    "WHEAT", "BARLEY", "CANOLA", "FABA BEAN", "FIELD PEA", "LENTIL", "LUPIN", "OAT", "SORGHUM", "MAIZE", "SAFFLOWER", "CHICKPEA"
]

# --- Azure Config ---
COSMOS_ENDPOINT = os.getenv("AZURE_COSMOS_ENDPOINT")
COSMOS_KEY = os.getenv("AZURE_COSMOS_KEY")
DATABASE_NAME = os.getenv("AZURE_COSMOS_DB_NAME", "AgenticAIDB")
CONTAINER_NAME = os.getenv("AZURE_COSMOS_CONTAINER_NAME", "KnowledgeBase")
NEO4J_URI = os.getenv("NEO4J_URI") 
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

DOC_INTEL_ENDPOINT = os.getenv("DOC_INTEL_ENDPOINT")
DOC_INTEL_KEY = os.getenv("DOC_INTEL_KEY")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")
AZURE_CHAT_DEPLOYMENT = os.getenv("AZURE_CHAT_DEPLOYMENT")
API_VERSION = "2024-08-01-preview"

# --- Environment Variable Validation (lazy) ---
REQUIRED_ENV_VARS = [
    "AZURE_COSMOS_ENDPOINT", "AZURE_COSMOS_KEY", "DOC_INTEL_ENDPOINT", "DOC_INTEL_KEY",
    "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "AZURE_EMBEDDING_DEPLOYMENT", "AZURE_CHAT_DEPLOYMENT",
    "NEO4J_URI", "NEO4J_PASSWORD"
]

def validate_env_vars():
    missing_vars = [v for v in REQUIRED_ENV_VARS if not os.getenv(v)]
    if missing_vars:
        logging.error(f"Missing required environment variables: {missing_vars}")
        raise RuntimeError(f"Missing required environment variables: {missing_vars}")

# --- Lazy Client Initialization ---
def get_doc_intel_client():
    validate_env_vars()
    return DocumentIntelligenceClient(
        endpoint=DOC_INTEL_ENDPOINT,
        credential=AzureKeyCredential(DOC_INTEL_KEY)
    )

def get_embeddings_client():
    validate_env_vars()
    return AzureOpenAIEmbeddings(
        azure_deployment=AZURE_EMBEDDING_DEPLOYMENT,
        openai_api_key=AZURE_OPENAI_API_KEY,
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_version=API_VERSION
    )

def get_llm_client():
    validate_env_vars()
    return AzureChatOpenAI(
        azure_deployment=AZURE_CHAT_DEPLOYMENT,
        openai_api_key=AZURE_OPENAI_API_KEY,
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_version=API_VERSION,
        temperature=0.0
    )

def get_cosmos_client():
    validate_env_vars()
    return CosmosClient(COSMOS_ENDPOINT, credential=COSMOS_KEY)

# --- GRAPH SCHEMA DEFINITIONS (Pydantic) ---
# These definitions provide semantic context to the LLM during extraction

class State(BaseModel):
    """The Australian state where the trial occurred (e.g., 'Western', 'North')."""
    name: str = Field(description="Name of the State.")

class Zone(BaseModel):
    """Specific agricultural region or zone (e.g., 'Albany', 'Kwinana East', 'Kwinana West', 'Central Queensland', 'Mallee South Australia and Victoria')."""
    name: str = Field(description="Name of the Zone.")

class Year(BaseModel):
    """The calendar year of the harvest or trial (e.g., '2024')."""
    year: str = Field(description="The four-digit year.")

class CropType(BaseModel):
    """The species of crop being tested (e.g., 'Wheat', 'Barley', 'Canola')."""
    name: str = Field(description="The common name of the crop species.")

class Variety(BaseModel):
    """A specific plant cultivar or genetic line of a CropType (e.g., 'Scepter')."""
    name: str = Field(description="The formal name of the variety.")

class Breeder(BaseModel):
    """The company or institution that owns or developed the variety (e.g., 'InterGrain')."""
    name: str = Field(description="Name of the breeder or owner.")

class Royalty(BaseModel):
    """End Point Royalty (EPR) associated with a variety."""
    amount: str = Field(description="The dollar amount per tonne.")

class Disease(BaseModel):
    """Specific pathogens or infections (e.g., 'Stripe Rust', 'Powdery Mildew')."""
    name: str = Field(description="The common name of the disease.")

class DiseaseRating(BaseModel):
    """The resistance/susceptibility level (e.g., 'MR', 'SVS')."""
    rating: str = Field(description="The code rating from R to VS.")

class Classification(BaseModel):
    """The grain marketing or botanical classification (e.g., 'APW', 'Malt', 'TT')."""
    grade: str = Field(description="The classification code or type.")

class Cooperator(BaseModel):
    """The farm or entity managing the trial site (e.g., 'Mayfield Grains')."""
    name: str = Field(description="The name of the farm or person.")

class TrialSite(BaseModel):
    """The specific location of a trial (e.g., 'Gnowangerup')."""
    name: str = Field(description="The name of the trial location.")

class SoilConstraint(BaseModel):
    """Specific soil issues noted at a trial site (e.g., 'Salinity')."""
    description: str = Field(description="The specific soil issue.")

class YieldPerformance(BaseModel):
    """The yield change percentage relative to the trial mean."""
    value: str = Field(description="The percentage value, e.g., '105%'.")

class MeanYield(BaseModel):
    """The absolute yield value in tonnes per hectare (t/ha)."""
    value: str = Field(description="The absolute yield, e.g., '4.13 t/ha'.")

class MainSeason(BaseModel):
    """A trial conducted during the primary growing season."""
    details: str = Field(description="Trial details for the main season.")

class EarlySeason(BaseModel):
    """A trial conducted during the early break or early season."""
    details: str = Field(description="Trial details for the early season.")

class Metadata(BaseModel):
    """Source information, authors, and publication dates of the report."""
    info: str = Field(description="General report metadata.")

class MaturityDate(BaseModel):
    """The estimated or recorded date/group of crop maturity."""
    date: str = Field(description="The maturity group or date.")

class SowingDate(BaseModel):
    """The specific date the trial was sown at a site."""
    date: str = Field(description="The calendar date of sowing.")

class Irrigation(BaseModel):
    """Amount of water applied via irrigation systems (mm)."""
    amount: str = Field(description="The amount in mm.")

class Rainfall(BaseModel):
    """Recorded rainfall, often split into J-M or A-O periods (mm)."""
    amount: str = Field(description="The amount in mm.")

class TestWeight(BaseModel):
    """Grain quality metric measured in kg/hl."""
    value: str = Field(description="The weight value in kg/hl.")

class Screening(BaseModel):
    """The percentage of grain falling below a standard size (%)."""
    percentage: str = Field(description="The screening percentage.")

class ProteinPercentage(BaseModel):
    """The nitrogen/protein content of the grain (%)."""
    percentage: str = Field(description="The protein percentage value.")

def setup_graph_store():
    """Initializes the Neo4j Graph connection and the LLM Transformer with all 25 Pydantic definitions."""
    logging.info(f"Setting up Graph Store (Neo4j): {NEO4J_URI}")
    try:
        # Initialize the Graph Wrapper
        graph = Neo4jGraph(url=NEO4J_URI, username=NEO4J_USER, password=NEO4J_PASSWORD)
        
        # Initialize the Transformer using your specific Pydantic class names
        # This forces the LLM to use the definitions provided 
        transformer = LLMGraphTransformer(
            llm=get_llm_client(),
            allowed_nodes=[
                State.__name__, Zone.__name__, Year.__name__, CropType.__name__,
                Variety.__name__, Breeder.__name__, Royalty.__name__, Disease.__name__,
                DiseaseRating.__name__, Classification.__name__, Cooperator.__name__,
                TrialSite.__name__, SoilConstraint.__name__, YieldPerformance.__name__,
                MeanYield.__name__, MainSeason.__name__, EarlySeason.__name__,
                Metadata.__name__, MaturityDate.__name__, SowingDate.__name__,
                Irrigation.__name__, Rainfall.__name__, TestWeight.__name__,
                Screening.__name__, ProteinPercentage.__name__
            ],
            # Comprehensive relationship set based on the report structure
            allowed_relationships=[
                            "LOCATED_IN",           # TrialSite -> State
                            "LOCATED_IN_ZONE",      # TrialSite -> Zone
                            "OCCURRED_IN",          # TrialSite -> Year
                            "REPORTED_FOR",         # Year -> Metadata
                            "HAS_TYPE",             # Variety -> CropType
                            "DEVELOPED_BY",         # Variety -> Breeder
                            "HAS_ROYALTY",          # Variety -> Royalty
                            "CLASSIFIED_AS",        # Variety -> Classification
                            "HAS_MATURITY",         # Variety -> MaturityDate
                            "TESTED_AT",            # Variety -> TrialSite
                            "MANAGED_BY",           # TrialSite -> Cooperator
                            "IS_CROP",              # TrialSite -> CropType
                            "PART_OF_SEASON",       # TrialSite -> MainSeason/EarlySeason
                            "RECORDED_AT",          # Rainfall/Irrigation -> TrialSite
                            "SOWN_ON",              # Variety -> SowingDate
                            "HAS_CONSTRAINT",       # TrialSite -> SoilConstraint
                            "HAS_YIELD",            # Variety -> YieldPerformance
                            "HAS_MEAN_YIELD",       # TrialSite -> MeanYield
                            "ACHIEVED_TEST_WEIGHT", # Variety -> TestWeight
                            "ACHIEVED_SCREENING",   # Variety -> Screening
                            "ACHIEVED_PROTEIN",     # Variety -> ProteinPercentage
                            "RATED_FOR",            # Variety -> DiseaseRating
                            "ASSOCIATED_WITH",      # DiseaseRating -> Disease
                            "REPORTED_IN"           # TrialSite -> Metadata
            ],
            node_properties=True 
        )
        logging.info("Neo4j Graph Store and Transformer ready with all 25 node definitions.")
        return graph, transformer
    except Exception as e:
        logging.error(f"Critical Error connecting to Neo4j: {type(e).__name__}: {str(e)[:200]}")
        raise

# --- RETRY DECORATOR (Exponential Backoff) ---
def retry_with_backoff(max_retries=3, initial_delay=1, backoff_factor=2):
    """Decorator for retrying functions with exponential backoff."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            delay = initial_delay
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if attempt == max_retries - 1:
                        logging.error(f"Failed after {max_retries} attempts: {type(e).__name__}: {str(e)[:100]}")
                        raise
                    logging.warning(f"Attempt {attempt + 1} failed: {type(e).__name__}. Retrying in {delay}s...")
                    time.sleep(delay)
                    delay *= backoff_factor
        return wrapper
    return decorator

# --- DATABASE SETUP (Cosmos DB) ---

def setup_cosmos_db():
    """
    Creates the Database and Container with Vector Search Policies if they don't exist.
    """
    logging.info(f"Setting up Cosmos DB: {DATABASE_NAME} / {CONTAINER_NAME}")
    
    # Create Database
    cosmos_client = get_cosmos_client()
    database = cosmos_client.create_database_if_not_exists(id=DATABASE_NAME)
    logging.info(f"Database '{DATABASE_NAME}' ready.")

    # 2. Define Vector Embedding Policy
    """
    - We define TWO vector paths: one for raw content, one for the caption/summary.
    - Dimensions must match the model (text-embedding-3-large is 3072, text-embedding-3-small is 1536).
    """
    VECTOR_DIMENSIONS = 1536 
    
    vector_embedding_policy = {
        "vectorEmbeddings": [
            {
                "path": "/content_vector",
                "dataType": "float32",
                "distanceFunction": "cosine",
                "dimensions": VECTOR_DIMENSIONS
            },
            {
                "path": "/caption_vector",
                "dataType": "float32",
                "distanceFunction": "cosine",
                "dimensions": VECTOR_DIMENSIONS
            }
        ]
    }

    # 3. Define Indexing Policy
    # Include vector indexes for both paths
    indexing_policy = {
        "indexingMode": "consistent",
        "automatic": True,
        "includedPaths": [{"path": "/*"}],
        "excludedPaths": [{"path": "/_etag/?"}, {"path": "/content_vector/*"}, {"path": "/caption_vector/*"}],
        "vectorIndexes": [
            {"path": "/content_vector", "type": "quantizedFlat"}, 
            {"path": "/caption_vector", "type": "quantizedFlat"}
        ]
    }

    # 4. Create Container
    try:
        container = database.create_container_if_not_exists(
            id=CONTAINER_NAME,
            partition_key=PartitionKey(path="/source_file"), 
            indexing_policy=indexing_policy,
            vector_embedding_policy=vector_embedding_policy
        )
        logging.info(f"Container '{CONTAINER_NAME}' ready with Vector Policies and source_file partitioning.")
        return container
    except Exception as e:
        logging.error(f"Error creating container: {type(e).__name__}: {str(e)[:200]}")
        raise

# --- NEW GRAPH INGESTION LOGIC ---

def extract_and_insert_graph(text: str, doc_id: str, filename: str, graph_store, transformer):
    """
    Uses LLMGraphTransformer to extract relationships from text and insert into Neo4j.
    """
    if not text.strip():
        return
    
    # Wrap text into a LangChain Document object
    doc = Document(
        page_content=text, 
        metadata={"id": doc_id, "source": filename}
    )

    try:
        # Convert text to GraphDocuments
        graph_documents = transformer.convert_to_graph_documents([doc])
        
        # Push to Neo4j (handles MERGE and relationships internally)
        graph_store.add_graph_documents(
            graph_documents, 
            baseEntityLabel=True,
            include_source=True    
        )
        logging.debug(f"Successfully processed graph extraction for chunk: {doc_id}.")
    except Exception as e:
        logging.warning(f"Failed graph extraction for chunk {doc_id}. Error: {str(e)[:150]}")

def extract_filename_metadata(filename: str) -> dict:
    """
    Extracts State, Region, and Year from a filename like:
    'WesternAustralia_Albany_2025'
    Returns a dictionary: {'state': 'Western Australia', 'region': 'Albany', 'year': '2025'}
    """
    # Remove extension if present
    name = re.sub(r'\.[A-Za-z0-9]+$', '', filename)

    # Split by underscore
    parts = name.split('_')
    if len(parts) < 3:
        raise ValueError("Filename format must be State_Region_Year")

    raw_state, raw_region, raw_year = parts[0], parts[1], parts[2]

    # Validate year
    if not re.match(r'^(19|20)\d{2}$', raw_year):
        raise ValueError("Year must be a valid 4-digit year")

    # Convert state from CamelCase to spaced words
    state = " ".join(re.findall(r'[A-Z][a-z]*', raw_state)) or raw_state
    region = raw_region.capitalize()

    return {
        "state": state,
        "region": region,
        "year": raw_year
    }

def build_crop_map(result: AnalyzeResult) -> List[Dict]:
    """
    Scans paragraphs to find Crop Section Headers.
    Returns a list of ranges: [{'start_offset': 0, 'crop': 'General'}, ...]
    """
    crop_ranges = []
    current_crop = "General"
    crop_ranges.append({"start_offset": 0, "crop": current_crop})

    for p in result.paragraphs:
        if p.role in ["sectionHeading", "title"]:
            text = p.content.upper()
            found_crop = next((crop for crop in KNOWN_CROPS if crop in text), None)
            
            if found_crop:
                start_offset = p.spans[0].offset
                current_crop = found_crop.title()
                crop_ranges.append({"start_offset": start_offset, "crop": current_crop})
                
    return crop_ranges

def get_crop_for_offset(offset: int, crop_ranges: List[Dict]) -> str:
    """Finds which Crop Section an offset belongs to."""
    selected_crop = "General"
    for r in crop_ranges:
        if r['start_offset'] <= offset:
            selected_crop = r['crop']
        else:
            break
    return selected_crop

# --- PROCESSING FUNCTIONS ---

@retry_with_backoff(max_retries=3, initial_delay=1)
def analyze_pdf(file_path: str) -> AnalyzeResult:
    """Reads a PDF using Azure Doc Intel Layout Model with retry logic."""
    logging.info(f"Analyzing {os.path.basename(file_path)}...")
    doc_intel_client = get_doc_intel_client()
    with open(file_path, "rb") as f:
        poller = doc_intel_client.begin_analyze_document(
            "prebuilt-layout",
            body=f,
            content_type="application/octet-stream"
        )
    return poller.result()

def generate_table_caption(markdown_table: str, original_caption: str) -> str:
    """Uses GPT to write a keyword-rich, descriptive metadata summary for a table for RAG retrieval."""
    prompt_text = """
    ### Role
    You are an expert AI Data Engineer.  Your task is to generate a keyword-rich, descriptive metadata summary for a table to optimize RAG retrieval.

    ### Input
    - **Original Caption:** {original_caption}
    - **Table Content:** {table_content}

    ### Instructions
    Write a dense, descriptive summary that will act as a "Search Index" for this table. Follow these rules:

    1. **Context Integration:** Incorporate the original caption and clarify what the table represents.
    2. **Schema Mapping:** List all Column Headers exactly as they appear. These are the primary keywords for retrieval.
    3. **Domain Identification:** For each major column, briefly state the **domain** or **unit of measure** 
    4. **Entity Extraction:** Exhaustively list the Row Entities (e.g., Variety names, Company names, or Site names). 
    5. **Strict Exclusion:** DO NOT include any numerical cell values, sparse data indicators, or individual row results. Focus entirely on the structure and the entities the table covers.
    6. **No Hallucinations:** Do not summarize the findings (e.g., do not say "Variety X performed best"); instead, describe the *availability* of that data.
    7. **No Prose:** Use a structured, pipe-separated or comma-separated format. Avoid introductory filler text.

    ### Output Format
    Original Caption, Headers, Domains, Entities

    ### Example Summary:
    "Table 2: 2023 NVT Wheat Yield Results for albany Western Australia. Contains data for varieties Scepter, RockStar, and Vixen. Columns include Mean Yield (t/ha), Protein (%), Test Weight (kg/hl), and Resistance Ratings. Covers sites in Geraldton, Merredin, and Katanning."
    """

    prompt = ChatPromptTemplate.from_template(prompt_text)
    llm_client = get_llm_client()
    chain = prompt | llm_client | StrOutputParser()
    return chain.invoke({"table_content": markdown_table, "original_caption": original_caption})

def table_to_markdown(t) -> str:
    """Convert a table (SDK object or dict) into a Markdown table.

    This handles both object-style tables (attributes) and mapping-style
    tables (dicts with keys like 'rowIndex' / 'columnIndex'). It finds the
    min row/column indices and normalizes indices so the top-left cell is
    preserved even when indices don't start at 0.
    """

    # Support both mapping (dict) and object-style tables
    if isinstance(t, Mapping):
        cells = t.get("cells", []) or []
    else:
        cells = getattr(t, "cells", []) or []

    if not cells:
        return ""

    def _get_idx(cell, a, b):
        if isinstance(cell, Mapping):
            return cell.get(a) if a in cell else cell.get(b)
        return getattr(cell, a, None) or getattr(cell, b, None)

    def _get_text(cell):
        if isinstance(cell, Mapping):
            return cell.get("content") or cell.get("text") or ""
        return getattr(cell, "content", None) or getattr(cell, "text", None) or ""

    # Determine bounds
    min_r, min_c = float("inf"), float("inf")
    max_r, max_c = -1, -1
    found = False

    for cell in cells:
        r = _get_idx(cell, "row_index", "rowIndex")
        c = _get_idx(cell, "column_index", "columnIndex")
        if r is None or c is None:
            # try alternate keys sometimes used
            if isinstance(cell, Mapping):
                r = r or cell.get("r")
                c = c or cell.get("c")
        try:
            if r is not None and c is not None:
                ri = int(r)
                ci = int(c)
                min_r = min(min_r, ri)
                min_c = min(min_c, ci)
                max_r = max(max_r, ri)
                max_c = max(max_c, ci)
                found = True
        except Exception:
            continue

    if not found:
        return ""

    rows = max_r - min_r + 1
    cols = max_c - min_c + 1

    # Build empty grid and populate
    grid = [["" for _ in range(cols)] for _ in range(rows)]
    for cell in cells:
        r = _get_idx(cell, "row_index", "rowIndex")
        c = _get_idx(cell, "column_index", "columnIndex")
        try:
            ri = int(r)
            ci = int(c)
        except Exception:
            continue
        text = _get_text(cell)
        grid[ri - min_r][ci - min_c] = str(text).strip().replace("\n", " ")

    # Render markdown (first row as header)
    header = "| " + " | ".join((cell or "") for cell in grid[0]) + " |"
    sep = "| " + " | ".join("---" for _ in range(cols)) + " |"
    lines = [header, sep]
    for r in range(1, rows):
        lines.append("| " + " | ".join((cell or "") for cell in grid[r]) + " |")

    return "\n".join(lines)

def flatten_azure_table_with_nulls(table_data, global_metadata_str=""):
    """
    Converts complex Azure Layout JSON into semantic sentences,
    EXPLICITLY handling empty cells as 'Not Reported'.
    """
    rows = table_data['rowCount']
    cols = table_data['columnCount']
    
    # 1. Initialize Grid with a default "Empty" object
    # We use a placeholder that specifically says "Empty" so we can detect it later
    grid = [[{"content": "", "is_header": False, "is_null": True} for _ in range(cols)] for _ in range(rows)]
    
    # 2. Fill Grid and Handle Spans (Merged Cells)
    for cell in table_data['cells']:
        row_idx = cell['rowIndex']
        col_idx = cell['columnIndex']
        row_span = cell.get('rowSpan', 1)
        col_span = cell.get('columnSpan', 1)
        
        # Azure sometimes returns empty strings for content. We treat "" as NULL.
        raw_content = cell.get('content', "").strip()
        is_null_cell = len(raw_content) == 0
        
        cell_data = {
            "content": raw_content,
            "is_header": cell.get("kind") == "columnHeader",
            "is_null": is_null_cell
        }
        
        # Fill the main cell and all its "shadow" cells (merges)
        for r in range(row_idx, row_idx + row_span):
            for c in range(col_idx, col_idx + col_span):
                if r < rows and c < cols:
                    grid[r][c] = cell_data

    # 3. Identify Header Rows
    header_rows_indices = []
    data_rows_indices = []
    
    for r in range(rows):
        is_header = False
        # If the first cell is a header, assume the row is a header row
        if grid[r][0]['is_header']:
            is_header = True
        
        if is_header:
            header_rows_indices.append(r)
        else:
            data_rows_indices.append(r)

    # 4. Construct Composite Column Headers
    column_headers = []
    for c in range(cols):
        header_text_parts = []
        for r in header_rows_indices:
            cell = grid[r][c]
            if not cell['is_null']:
                txt = cell['content']
                if txt not in header_text_parts: 
                    header_text_parts.append(txt)
        
        full_header = " | ".join(header_text_parts)
        column_headers.append(full_header)

    # 5. Generate Chunk Sentences (With Explicit Null Handling)
    chunks = []
    
    for r in data_rows_indices:
        # Get Entity Name (Column 0)
        entity_cell = grid[r][0]
        entity_name = entity_cell['content'] if not entity_cell['is_null'] else "Unknown Variety"
        entity_name = entity_name.replace('\n', ' ')
        
        row_statements = []
        
        for c in range(1, cols): # Skip Col 0
            val_cell = grid[r][c]
            col_header = column_headers[c]
            
            if val_cell['is_null']:
                # Explicitly state that data is missing
                val_text = "Not Reported" 
            else:
                val_text = val_cell['content'].strip()
            
            # Create the statement
            # "Year | 2020 | 3.80" -> value is "Not Reported"
            statement = f"[{col_header}] value is {val_text}"
            row_statements.append(statement)
            
        full_chunk = f"""
        {global_metadata_str}
        Entity: {entity_name}
        Context: {column_headers[0]} 
        Data: {"; ".join(row_statements)}
        """
        
        chunks.append(" ".join(full_chunk.split()))

    return chunks

def process_document_content(result: AnalyzeResult, filename: str, text_splitter, graph_store, transformer) -> List[Dict]:
    """
    Core Logic:
    1. Filter noise (headers/footers).
    2. Filter duplicates (remove text inside tables).
    3. Process TABLES > Markdown > GenAI Caption. Table Strategy A: Whole Table Markdown + GenAI Caption (Context)
    4. Process TABLES > Flattened Rows + Explicit Nulls (Precision)
    5. Process TEXT > Group by Context > Chunk > Inject Metadata ONCE per chunk.
    """
    processed_items = []

    # 1. EXTRACT GLOBAL METADATA (State, Region, Year)
    file_meta = extract_filename_metadata(filename)
    logging.info(f"Metadata identified: {file_meta}")

    # 2. BUILD CROP CONTEXT MAP (Pre-pass)
    # We scan the document boundaries before processing content
    crop_ranges = build_crop_map(result)

    # Helper to generate the "Injection String"
    def make_meta_string(crop_name, section_heading="", meta_data=""):
        if meta_data!="":
            return f"State: {file_meta['state']} | Region: {file_meta['region']} | Year: {file_meta['year']} | Crop: {crop_name} | Section: {section_heading} | Additional Info: {meta_data}"
        else:
            return f"State: {file_meta['state']} | Region: {file_meta['region']} | Year: {file_meta['year']} | Crop: {crop_name} | Section: {section_heading}"

    # --- A. Identify Table Zones to avoid text duplication ---
    # List of (offset, length) for every table
    table_spans = []
    if result.tables:
        for t in result.tables:
            for span in t.spans:
                table_spans.append((span.offset, span.length))

    def is_inside_table(para_offset):
        for t_offset, t_length in table_spans:
            if t_offset <= para_offset < (t_offset + t_length):
                return True
        return False

    # --- B. Process Tables ---   
    if result.tables:
        logging.info(f"Found {len(result.tables)} tables. Processing...")
        tables_to_process = result.tables
        for i, t in enumerate(tables_to_process):

            page_number = t.bounding_regions[0].page_number if t.bounding_regions else 1

            table_meta_data = ""
            if hasattr(t, 'caption') and t.caption:
                table_meta_data = t.caption.content

            # IDENTIFY CROP FOR THIS TABLE
            # We look at the table's start offset
            table_start_offset = t.spans[0].offset
            table_crop = get_crop_for_offset(table_start_offset, crop_ranges)
            
            # Generate Metadata String for Injection
            meta_str = make_meta_string(table_crop, section_heading="Data Table", meta_data=table_meta_data)

            # === STRATEGY 1: MARKDOWN + CAPTION (The "Overview") ===
            try:
                markdown_content = table_to_markdown(t)
            
                # Generate AI Caption
                caption = generate_table_caption(markdown_content, table_meta_data)
                logging.debug(f"Table {i+1} Caption: {caption[:50]}...")

                table_item_id = str(uuid.uuid4())
            
                item = {
                    "id": table_item_id,
                    "doc_type": "table",
                    "source_file": filename,
                    "page_number": page_number,
                    "state": file_meta['state'],
                    "region": file_meta['region'],
                    "year": file_meta['year'],
                    "crop": table_crop,
                    "content": f"{meta_str}\n\n{markdown_content}",
                    "caption": caption,
                    "content_vector": [],
                    "caption_vector": []
                }
                processed_items.append(item)
            except Exception as e:
                logging.error(f"Strategy 1 (Markdown) failed for table {i}: {e}")

            # === STRATEGY 2: FLATTENED ROWS (The "Precision") ===
            try:
                row_sentences = flatten_azure_table_with_nulls(t, meta_str)
                
                for row_text in row_sentences:
                    item_row = {
                        "id": str(uuid.uuid4()),
                        "doc_type": "table_row",
                        "parent_id": table_item_id,
                        "source_file": filename,
                        "page_number": page_number,
                        "state": file_meta['state'],
                        "region": file_meta['region'],
                        "year": file_meta['year'],
                        "crop": table_crop,
                        "content": row_text, 
                        "heading": "Table Data",
                        "caption": None, # Rows contain their own context, no separate caption needed
                        "content_vector": [],
                        "caption_vector": [] 
                    }
                    processed_items.append(item_row)
            except Exception as e:
                logging.error(f"Strategy 2 (Flattening) failed for table {i}: {e}")

    # --- C. Process Text (Clean Narrative) ---
    logging.info(f"Processing text paragraphs with Context Grouping...")
    
    # 1. Initialize Groups List
    # Structure: { "crop": str, "heading": str, "page": int, "text_buffer": [] }
    text_groups = []
    
    current_group = None
    current_heading = "General"

    for p in result.paragraphs:
        # 1. Filter Noise
        if p.role in ["pageHeader", "pageFooter", "pageNumber"]:
            continue
        
        # 2. Filter Table Overlap (guard for empty spans)
        if not getattr(p, "spans", None) or not p.spans:
            continue
        if is_inside_table(p.spans[0].offset):
            continue

        # 3. Track Headings (Metadata)
        if p.role == "sectionHeading":
            current_heading = p.content
        # Use the existing current_page as a fallback
        para_page = p.bounding_regions[0].page_number if p.bounding_regions else current_page

        # Update current_page so it persists for the next loop
        current_page = para_page

        # 4. Determine Crop for this paragraph
        para_crop = get_crop_for_offset(p.spans[0].offset, crop_ranges)

        # 2. Check if we need to start a NEW group
        # Change happens if: Crop changes OR Heading changes (optional, but good for context)
        if current_group is None:
            # First paragraph ever
            current_group = {
                "crop": para_crop,
                "heading": current_heading,
                "page": para_page,
                "text_buffer": [p.content]
            }
        else:
            # Compare current context with group context
            if para_crop != current_group["crop"] or current_heading != current_group["heading"]:
                # Context Changed! Save the old group.
                text_groups.append(current_group)
                
                # Start new group
                current_group = {
                    "crop": para_crop,
                    "heading": current_heading,
                    "page": para_page,
                    "text_buffer": [p.content]
                }
            else:
                # Same context, just append text
                current_group["text_buffer"].append(p.content)

    if current_group:
        text_groups.append(current_group)

    logging.info(f"Grouped text into {len(text_groups)} semantic blocks. Now chunking...")

    # 3. Process Each Group Independently
    for group in text_groups:
        # Join the text for this group
        group_text_clean = "\n\n".join(group["text_buffer"])
        
        if not group_text_clean.strip():
            continue

        # Split THIS group
        group_splits = text_splitter.split_text(group_text_clean)
        
        # Create Metadata String ONCE for this group
        group_meta_str = make_meta_string(group["crop"], group["heading"])

        for chunk in group_splits:
            item_id = str(uuid.uuid4())
            
            # INJECTION: We prepend the metadata to the chunk here
            # Now it appears only once at the top of the chunk
            final_chunk_content = f"{{Metadata: {group_meta_str}}}\n{chunk}"

            # 2. Create Vector Item (Vector Path)
            item = {
                "id": item_id,
                "doc_type": "text",
                "source_file": filename,
                "page_number": group["page"], # Use the start page of the group
                "state": file_meta['state'],
                "region": file_meta['region'],
                "year": file_meta['year'],
                "crop": group["crop"], 
                "content": final_chunk_content, # Contains the injected metadata
                "heading": group["heading"],
                "caption": None,
                "content_vector": [],
                "caption_vector": []
            }
            processed_items.append(item)

    return processed_items

# --- VECTORIZATION & UPLOAD ---

def vectorize_and_upload(items: List[Dict], container):
    """
    Generates embeddings for content and captions, then uploads to Cosmos DB.
    """
    logging.info(f"Generating embeddings for {len(items)} items...")
    embeddings_client = get_embeddings_client()
    for item in items:
        # 1. Embed Content (Always exists)
        item["content_vector"] = embeddings_client.embed_query(item["content"])
        # 2. Embed Caption (Only for tables)
        if item["doc_type"] == "table" and item["caption"]:
            item["caption_vector"] = embeddings_client.embed_query(item["caption"])
        # 3. Upload to Cosmos DB
        try:
            container.upsert_item(item)
        except Exception as e:
            logging.error(f"Error uploading item {item['id']}: {type(e).__name__}: {str(e)[:200]}")
    logging.info(f"Successfully uploaded {len(items)} items to Cosmos DB.")

# --- MAIN EXECUTION ---

if __name__ == "__main__":
    graph_store = None
    try:
        # 1. Setup DB
        try:
            container = setup_cosmos_db()
            graph_store, transformer = setup_graph_store()
        except Exception as e:
            logging.critical("Critical Error setting up Database. Aborting.")
            exit()

        # 2. Setup Text Splitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        # 3. Iterate Data Folder
        if not os.path.exists(PDF_DIRECTORY):
            logging.error(f"Data directory not found at {PDF_DIRECTORY}")
        else:
            logging.info(f"Scanning directory: {PDF_DIRECTORY}")
            for filename in os.listdir(PDF_DIRECTORY):
                if filename.endswith(".pdf"):
                    pdf_path = os.path.join(PDF_DIRECTORY, filename)
                    
                    try:
                        # A. Analyze
                        result = analyze_pdf(pdf_path)
                        result_dict = result.as_dict()
                        out_json_path = os.path.join(PDF_DIRECTORY, f"{os.path.splitext(filename)[0]}_result.json")

                        with open(out_json_path, "w", encoding="utf-8") as jf:
                            # Save the dictionary instead of the raw result object
                            json.dump(result_dict, jf, ensure_ascii=False, indent=2)

                        # B. Process (Graph logic included)
                        processed_data = process_document_content(result, filename, text_splitter, graph_store, transformer)
                        # C. Embed & Store Vectors
                        if processed_data:
                            try:
                                out_json_path = os.path.join(PDF_DIRECTORY, f"{os.path.splitext(filename)[0]}_processed.json")
                                with open(out_json_path, "w", encoding="utf-8") as jf:
                                    json.dump(processed_data, jf, ensure_ascii=False, indent=2)
                                logging.info(f"Saved processed data JSON: {out_json_path}")
                            except Exception as e:
                                logging.error(f"Failed saving processed JSON for {filename}: {e}")

                            # Continue with embedding
                            vectorize_and_upload(processed_data, container)
                        else:
                            logging.warning(f"No content extracted from {filename}")

                    except Exception as e:
                        logging.error(f"Failed to process file {filename}: {type(e).__name__}: {str(e)[:200]}")

        logging.info("Ingestion Complete.")
    finally:
        # Cleanup
        logging.info("Ingestion process finished.")