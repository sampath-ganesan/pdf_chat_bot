from typing import List
from chromadb.utils import embedding_functions
from helpers.ollamahelper import ensure_ollama_model
from helpers.documenthelper import clean_text
from tenacity import retry, stop_after_attempt, wait_exponential
import time
import chromadb

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def add_chunks_to_collection(collection, documents, ids, metadatas):
    """Add chunks to collection with retry logic"""
    collection.add(
        documents=documents,
        ids=ids,
        metadatas=metadatas
    )

def store_chunks_in_db(chunks: List[str], collection):
    """Store document chunks in ChromaDB with validation"""
    if not chunks:
        return
    
    # Validate and prepare chunks
    valid_chunks = []
    valid_ids = []
    valid_metadata = []
    
    for i, chunk in enumerate(chunks):
        try:
            # Basic validation
            if not isinstance(chunk, str):
                continue
            if len(chunk) < 1 or len(chunk) > 2048:  # Reasonable length limits
                continue
                
            # Clean the chunk
            cleaned_chunk = clean_text(chunk)
            if not cleaned_chunk:
                continue
                
            valid_chunks.append(cleaned_chunk)
            valid_ids.append(f"chunk_{i}")
            valid_metadata.append({"source": "pdf"})
            
        except Exception as e:
            print(f"Skipping invalid chunk {i}: {str(e)}")
            continue
    
    if not valid_chunks:
        print("No valid chunks to store")
        return
    
    print(f"Storing {len(valid_chunks)} validated chunks...")
    
    # Process in smaller batches
    batch_size = 50
    for i in range(0, len(valid_chunks), batch_size):
        batch_end = min(i + batch_size, len(valid_chunks))
        try:
            collection.add(
                documents=valid_chunks[i:batch_end],
                ids=valid_ids[i:batch_end],
                metadatas=valid_metadata[i:batch_end]
            )
            print(f"Successfully stored batch {i//batch_size + 1}")
            time.sleep(1)  # Small delay between batches
        except Exception as e:
            print(f"Error storing batch {i//batch_size + 1}: {str(e)}")
            continue

def initialize_vector_db():
    """Initialize ChromaDB client and collection"""
    model_name = "llama2"
    model_name = ensure_ollama_model(model_name)
    
    client = chromadb.PersistentClient(
        path="./vector_db"  # Remove settings parameter and just use path
    )
    
    embedding_function = embedding_functions.OllamaEmbeddingFunction(
        model_name=model_name,
        url="http://localhost:11434",
        timeout=60
    )
    
    try:
        collection = client.get_collection(
            name="pdf_chunks",
            embedding_function=embedding_function
        )
        print("Using existing collection")
    except:
        print("Creating new collection")
        collection = client.create_collection(
            name="pdf_chunks",
            embedding_function=embedding_function
        )
    
    return collection
