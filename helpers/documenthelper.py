from typing import List
import PyPDF2
import os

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
    pdfs = "./pdfs"
    for filename in os.listdir(pdfs):
        if filename.lower().endswith('.pdf'):
            pdf_path = os.path.join(pdfs, filename)
            print(f"Loading {filename}...")
            all_chunks.extend(load_pdf_content(pdf_path))
    return all_chunks
