"""
Baseline RAG Ingestion Pipeline
This script implements the baseline unstructured vector retrieval pipeline.
"""
import os
import time
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import AzureOpenAIEmbeddings
from tenacity import retry, stop_after_attempt, wait_exponential
from openai import RateLimitError

load_dotenv() 

# Adjusted paths to match the new repository structure
PDF_DIRECTORY = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../1_data"))
INDEX_DIRECTORY = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../vector_store/baseline"))

AZURE_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")

def check_azure_env_vars():
    """Checks if all required Azure environment variables are set."""
    if not AZURE_EMBEDDING_DEPLOYMENT or not os.getenv("AZURE_OPENAI_API_KEY"):
        print("Error: Environment variables not set.")
        return False
    return True

@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=4, max=60),
    reraise=True
)
def create_embedding_with_retry(text: str, embeddings):
    """
    Create a single embedding with exponential backoff retry logic.
    
    Retries up to 5 times with exponential backoff (4s, 8s, 16s, 32s, 60s)
    in case of rate limit errors.
    """
    return embeddings.embed_query(text)

def build_initial_index():
    """
    Builds the vector store from all PDFs in the PDF_DIRECTORY
    and saves it to disk.
    """
    if not check_azure_env_vars():
        return
        
    if not os.path.exists(PDF_DIRECTORY):
        print(f"Error: PDF directory not found at {PDF_DIRECTORY}")
        return

    if not os.path.exists(INDEX_DIRECTORY):
        os.makedirs(INDEX_DIRECTORY)

    all_splits = []
    
    # 1. Load and chunk all PDFs
    print("Loading documents from data directory ...")
    for filename in os.listdir(PDF_DIRECTORY):
        if filename.endswith(".pdf"):
            pdf_path = os.path.join(PDF_DIRECTORY, filename)
            loader = PyPDFLoader(pdf_path)
            docs = loader.load()
            
            # Updated to 1000 to match the paper's methodology
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000, 
                chunk_overlap=100
            )
            splits = text_splitter.split_documents(docs)
            all_splits.extend(splits)
            print(f"Loaded and chunked {filename} ({len(splits)} chunks)")

    if not all_splits:
        print("No documents found. Aborting.")
        return

    # 2. Create the FAISS index from all chunks
    print("Creating embeddings and building FAISS index...")
    
    # Configure Azure OpenAI settings explicitly for better error handling
    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    api_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01")
    
    if not api_key or not api_endpoint or not AZURE_EMBEDDING_DEPLOYMENT:
        print("Error: Missing required Azure OpenAI configuration")
        return
        
    embeddings = AzureOpenAIEmbeddings(
        azure_deployment=AZURE_EMBEDDING_DEPLOYMENT,
        openai_api_key=api_key,
        azure_endpoint=api_endpoint,
        api_version=api_version
    )
    
    # 3. Generate embeddings one-by-one with retry logic (avoids rate limit)
    print(f"Generating embeddings for {len(all_splits)} chunks (one-by-one with retry)...")
    
    documents_with_embeddings = []
    for i, doc in enumerate(all_splits):
        try:
            embedding = create_embedding_with_retry(doc.page_content, embeddings)
            doc_with_embedding = {"doc": doc, "embedding": embedding}
            documents_with_embeddings.append(doc_with_embedding)
            
            if (i + 1) % 50 == 0:
                print(f"  ✓ Embedded {i + 1}/{len(all_splits)} chunks")
                
        except RateLimitError as e:
            print(f"Rate limit error at chunk {i+1}/{len(all_splits)}: {e}")
            return
        except Exception as e:
            print(f"Unexpected error embedding chunk {i+1}: {e}")
            return
    
    # 4. Create FAISS index from pre-embedded documents
    print("Building FAISS index from embeddings...")
    try:
        vectorstore = FAISS.from_embeddings(
            text_embeddings=[(doc["doc"].page_content, doc["embedding"]) for doc in documents_with_embeddings],
            embedding=embeddings,
            metadatas=[doc["doc"].metadata for doc in documents_with_embeddings],
            distance_strategy="COSINE"
        )
    except Exception as e:
        print(f"Error building FAISS index: {e}")
        return
    
    # 5. Save the persistent index to disk
    vectorstore.save_local(INDEX_DIRECTORY)
    print(f"--- Successfully built and saved index to {INDEX_DIRECTORY} ---")

if __name__ == "__main__":
    build_initial_index()