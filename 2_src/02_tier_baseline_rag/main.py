import os
import shutil
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# Updated paths to map to your new folder structure
INDEX_DIRECTORY = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../vector_store/baseline"))
PDF_DIRECTORY = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../1_data"))

AZURE_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")
AZURE_CHAT_DEPLOYMENT = os.getenv("AZURE_CHAT_DEPLOYMENT")

# Initialize FastAPI app
app = FastAPI(title="Azure RAG API")

# --- GLOBAL OBJECTS ---
try:
    embeddings = AzureOpenAIEmbeddings(
        azure_deployment=AZURE_EMBEDDING_DEPLOYMENT,
    )
    
    # Load the FAISS database
    db = FAISS.load_local(
        INDEX_DIRECTORY, 
        embeddings, 
        allow_dangerous_deserialization=True
    )
    
    api_version = os.getenv("AZURE_OPENAI_API_VERSION", os.getenv("OPENAI_API_VERSION", "2024-02-01"))
    llm = AzureChatOpenAI(
        azure_deployment=AZURE_CHAT_DEPLOYMENT,
        temperature=0,
        api_version=api_version,
    )
    
    # 1. RAG chain definition 
    template = """ You are an expert Grain Grower Data Analyst in Australia. Answer the grower's 
                    question using ONLY the provided context chunks. Do not use outside knowledge 
                    or make assumptions.

                    CONTEXT PROCESSING RULES
                    1. Identify the specific Crop(s), Year(s), Location(s), Trial Type(s), and 
                    Metric(s) in the question.
                    2. Metadata Matching: Only use chunks where the Table Header/Description 
                    exactly matches the requested Trial Site/Region. Discard all others.
                    3. Read ALL chunks completely before forming your answer. Relevant data may 
                    be distributed across multiple chunks.

                    RESPONSE RULES
                    1. No reasoning, chain-of-thought, or sorting steps in output — final answer only.
                    2. Include numerical values in parentheses: Variety Name (Value).
                    3. Ties: List all tied entries and explicitly state the tie.
                    4. If the requested Site, Year, or Variety is absent from the context, respond 
                    exactly: "Insufficient information to answer the question." — nothing else.
                    5. If data conflicts across chunks, state the conflict and list each value with 
                    its source chunk.
                    6. Begin your answer directly — no preamble.

                    CONTEXT: {context}

                    QUESTION: {question}

                    ANSWER:
                """
    prompt = ChatPromptTemplate.from_template(template)
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # This chain just handles generation, assuming context is provided
    generation_chain = prompt | llm | StrOutputParser()

except Exception as e:
    print(f"ERROR: Failed to load FAISS index or initialize chains. Run ingest.py first.")
    print(e)
    db = None
    generation_chain = None
# --- END GLOBAL OBJECTS ---

# --- API ENDPOINTS ---

class Query(BaseModel):
    question: str

# Define the output model for better documentation in /docs
class ScoredAnswer(BaseModel):
    answer: str
    relevance_score: float
    retrieved_context: str

@app.post("/query", response_model=ScoredAnswer)
async def query_rag(query: Query):
    """
    Handles a user's question and runs the standard RAG chain.
    """
    if not db or not generation_chain:
        raise HTTPException(status_code=500, detail="RAG service not initialized. Run ingest.py.")
    
    print(f"Received query: {query.question}")

    # --- 1. RETRIEVAL (Get Relevance Score) ---
    # Reload the DB to get any new uploads
    db_reloaded = FAISS.load_local(
        INDEX_DIRECTORY, 
        embeddings, 
        allow_dangerous_deserialization=True
    )
    
    # Get docs and their scores.
    # Because we used "COSINE", a score of 1.0 is a perfect match.
    docs_with_scores = db_reloaded.similarity_search_with_score(query.question, k=10)
    
    if not docs_with_scores:
        raise HTTPException(status_code=404, detail="No relevant documents found.")

    # Calculate average relevance score
    relevance_score = float(np.mean([score for doc, score in docs_with_scores]))
    
    # Format the context for the LLM
    retrieved_docs = [doc for doc, score in docs_with_scores]
    context = format_docs(retrieved_docs)

    # --- 2. GENERATION (Get Answer) ---
    answer = generation_chain.invoke({
        "context": context, 
        "question": query.question
    })

    # --- 3. RESPOND ---
    return {
        "answer": answer,
        "relevance_score": relevance_score,
        "retrieved_context": context 
    }

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Handles uploading a new PDF.
    This triggers the "learning" (incremental indexing).
    """
    if not db:
        raise HTTPException(status_code=500, detail="RAG service not initialized. Run ingest.py.")
        
    try:
        # 1. Save the new PDF to our data directory
        os.makedirs(PDF_DIRECTORY, exist_ok=True)
        pdf_path = os.path.join(PDF_DIRECTORY, file.filename)
        with open(pdf_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        print(f"Saved new file: {file.filename}")

        # 2. Load and chunk *only the new PDF*
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        new_splits = text_splitter.split_documents(docs)
        print(f"Created {len(new_splits)} new chunks.")

        # 3. Add the new chunks to the existing index
        # We need to reload the DB from disk to merge
        db_reloaded = FAISS.load_local(
            INDEX_DIRECTORY, 
            embeddings, 
            allow_dangerous_deserialization=True
        )
        db_reloaded.add_documents(new_splits)
        
        # 4. Save the updated index back to disk
        os.makedirs(INDEX_DIRECTORY, exist_ok=True)
        db_reloaded.save_local(INDEX_DIRECTORY)
        
        print(f"Successfully added {file.filename} to the index.")
        return {"filename": file.filename, "status": "indexed", "new_chunks": len(new_splits)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error indexing file: {e}")

@app.get("/")
def read_root():
    return {"message": "Azure RAG API is running."}