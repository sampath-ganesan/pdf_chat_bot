from typing import List, Tuple
from chromadb.utils import embedding_functions
from tenacity import retry, stop_after_attempt, wait_exponential
import time
import chromadb
import PyPDF2
import os
import ollama

def validate_response(response: str, context: str) -> bool:
    """
    Validate that the response is reasonably grounded in the context
    using a more sophisticated matching approach
    """
    # Normalize text
    def normalize_text(text):
        return ' '.join(text.lower().split())
    
    response = normalize_text(response)
    context = normalize_text(context)
    
    # Break into words and create sets
    response_words = set(response.split())
    context_words = set(context.split())
    
    # Remove common stop words that might inflate similarity
    stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'is', 'are', 'was', 'were'}
    response_words = response_words - stop_words
    context_words = context_words - stop_words
    
    # Calculate different similarity metrics
    word_overlap = len(response_words.intersection(context_words))
    total_response_words = len(response_words)
    
    if total_response_words == 0:
        return False
    
    # Calculate coverage ratio (how many response words are found in context)
    coverage_ratio = word_overlap / total_response_words
    
    # Look for key phrases (3-word sequences) from response in context
    response_phrases = [' '.join(response.split()[i:i+3]) for i in range(len(response.split())-2)]
    context_text = ' '.join(context.split())
    phrase_matches = sum(1 for phrase in response_phrases if phrase in context_text)
    
    # Combined validation criteria
    has_minimum_overlap = word_overlap >= 3  # At least 3 meaningful words match
    has_reasonable_coverage = coverage_ratio >= 0.3  # At least 30% of response words found in context
    has_phrase_matches = phrase_matches > 0  # At least one key phrase match
    
    return has_minimum_overlap and (has_reasonable_coverage or has_phrase_matches)

def retrieve(query: str, top_k: int = 3, min_score: float = 0.5) -> List[Tuple[str, float]]:
    """Retrieve most relevant chunks using ChromaDB with minimum relevance threshold"""
    results = collection.query(
        query_texts=[query],
        n_results=top_k
    )
    
    chunks = results['documents'][0]
    scores = results['distances'][0]
    
    # Filter results by minimum score (lowered threshold)
    filtered_results = [(chunk, score) for chunk, score in zip(chunks, scores) 
                    if score >= min_score]
    return filtered_results

def generate_response(query: str):
    """Generate a response using the retrieved context with strict ground rules"""
    model_name = "llama2"
    retrieved = retrieve(query)
    
    if not retrieved:
        print("I cannot find any relevant information in the documents to answer your question.")
        return
        
    # Format context more clearly
    context = "\n".join([f"Document chunk {i+1}:\n{chunk}\n" 
                        for i, (chunk, score) in enumerate(retrieved)])
    
    instruction_prompt = f"""You are a specialized assistant that ONLY answers questions based on the provided context.

STRICT RULES:
1. ONLY use information explicitly stated in the context provided
2. If the context doesn't contain enough information to answer the question, say "I cannot answer this question based on the available documents."
3. Do not use any external knowledge or make assumptions
4. If only partial information is available, explicitly state what part you can answer
5. Format responses with clear references to the context
6. Never make up or infer information that isn't directly supported by the context

Context:
{context}

Question: {query}

Remember: If you're unsure or the information isn't explicitly in the context, admit that you cannot answer."""

    response_stream = ollama.chat(
        model=model_name,
        messages=[
            {"role": "system", "content": instruction_prompt},
            {"role": "user", "content": query}
        ],
        stream=True
    )
    
    # Collect the full response
    full_response = ""
    print("\nChatbot response:")
    for chunk in response_stream:
        content = chunk['message']['content']
        full_response += content
        print(content, end='', flush=True)
    print("\n")

    # Validate the response against the context
    if not validate_response(full_response, context):
        print("\nWarning: Response Validation:")
        print("- The response may contain information not strongly supported by the source documents")
        print("- Please verify the answer against the source materials below")
        print("- If the answer seems incorrect, try rephrasing your question\n")
    
    # Print source chunks for transparency
    print("\nSource documents used:")
    for chunk, score in retrieved:
        print(f"- Relevance score: {score:.4f}")
        print(f"  Excerpt: {chunk[:150]}...")
        print()

def ensure_ollama_model(model_name: str) -> str:
    """
    Ensure the Ollama model is downloaded and available.
    Returns the model name that will be used.
    """
    import subprocess
    import os

    OLLAMA_MODELS_PATH = "D:\\ollama\\models"
    
    try:
        print(f"Checking for model {model_name}...")
        # First try to list available models
        try:
            models = ollama.list()
            available_models = []
            if isinstance(models, dict) and 'models' in models:
                for model in models['models']:
                    if isinstance(model, dict) and 'name' in model:
                        available_models.append(model['name'])
            print("Available models:", available_models if available_models else "None")
            
            # Check if model exists locally
            if model_name in available_models:
                print(f"Model {model_name} found locally")
                return model_name
        except Exception as e:
            print(f"Warning: Could not list models: {e}")
            
        print(f"Model not found in Ollama. Checking local files in {OLLAMA_MODELS_PATH}")
        
        if os.path.exists(OLLAMA_MODELS_PATH):
            try:                
                # Create model directory
                user_model_dir = os.path.expanduser("~/.ollama/models")
                os.makedirs(user_model_dir, exist_ok=True)
                
                # Copy model files
                import shutil
                for item in os.listdir(OLLAMA_MODELS_PATH):
                    src = os.path.join(OLLAMA_MODELS_PATH, item)
                    dst = os.path.join(user_model_dir, item)
                    if os.path.isdir(src):
                        shutil.copytree(src, dst, dirs_exist_ok=True)
                    else:
                        shutil.copy2(src, dst)
                
                # Start Ollama server
                subprocess.Popen(["ollama", "serve"])
                import time
                time.sleep(5)  # Wait for server to start
                
                print(f"Successfully linked existing model files")
                return model_name
                
            except Exception as e:
                print(f"Error linking model files: {str(e)}")
                
        # If we get here, try regular download
        print("Downloading model...")
        ollama.pull(model_name)
        print(f"Successfully downloaded {model_name}")
        return model_name
        
    except Exception as e:
        raise Exception(
            f"Failed to initialize {model_name}.\n"
            f"Error: {str(e)}\n"
            "Please ensure:\n"
            "1. Ollama server is running (ollama serve)\n"
            "2. You have a stable internet connection\n"
            f"3. The model files in {OLLAMA_MODELS_PATH} are complete"
        )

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

def clean_text(text: str) -> str:
    """Clean and normalize text"""
    text = ' '.join(text.split())
    text = text.replace('\x00', '')
    return text.strip() or "Empty section"

def load_pdf_content(pdf_path: str, chunk_size: int = 1000) -> List[str]:
    """Load and chunk content from a PDF file with improved text cleaning"""
    chunks = []
    
    try:
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            
            # Extract text from each page
            full_text = ""
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    full_text += clean_text(page_text) + " "
            
            # Remove any remaining problematic characters
            full_text = clean_text(full_text)
            
            # Split into sentences (rough approximation)
            sentences = [s.strip() + '.' for s in full_text.replace('\n', ' ').split('.') if s.strip()]
            
            # Create chunks while preserving sentence boundaries
            current_chunk = []
            current_length = 0
            
            for sentence in sentences:
                sentence_length = len(sentence) + 1  # +1 for space
                
                if current_length + sentence_length > chunk_size and current_chunk:
                    # Store current chunk
                    chunk_text = ' '.join(current_chunk)
                    if len(chunk_text) > 0:  # Ensure chunk is not empty
                        chunks.append(chunk_text)
                    current_chunk = []
                    current_length = 0
                
                current_chunk.append(sentence)
                current_length += sentence_length
            
            # Add the last chunk if it exists
            if current_chunk:
                chunk_text = ' '.join(current_chunk)
                if len(chunk_text) > 0:
                    chunks.append(chunk_text)
        
        # Validate chunks before returning
        valid_chunks = []
        for chunk in chunks:
            # Ensure minimum length and remove any problematic chunks
            if len(chunk) >= 10 and len(chunk) <= 2048:  # Reasonable size limits
                valid_chunks.append(chunk)
        
        print(f"Processed {len(valid_chunks)} valid chunks from {pdf_path}")
        return valid_chunks
        
    except Exception as e:
        print(f"Error processing {pdf_path}: {str(e)}")
        return []

# Replace the static chunks with PDF loading
def load_documents(pdf_directory: str) -> List[str]:
    """Load all PDFs from a directory"""
    all_chunks = []
    for filename in os.listdir(pdf_directory):
        if filename.lower().endswith('.pdf'):
            pdf_path = os.path.join(pdf_directory, filename)
            print(f"Loading {filename}...")
            all_chunks.extend(load_pdf_content(pdf_path))
    return all_chunks

def main():
    global collection
    collection = initialize_vector_db()
    pdf_directory = r'D:\chatbot\pdfs'
    os.makedirs(pdf_directory, exist_ok=True)
    
    chunks = load_documents(pdf_directory)
    if chunks:
        store_chunks_in_db(chunks, collection)
    else:
        print(f"No PDF files found in: {pdf_directory}")
        return
    
    # Main interaction loop
    while True:
        user_query = input("\nAsk me a question (or 'exit' to quit): ")
        if user_query.lower() in ['exit', 'quit', 'bye']:
            break
        generate_response(user_query)

if __name__ == '__main__':
    main()