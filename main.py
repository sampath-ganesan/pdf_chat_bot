from helpers.databasehelper import initialize_vector_db, store_chunks_in_db
from helpers.documenthelper import load_documents
from helpers.responsehelper import ResponseHelper
import os

def main():
    collection = initialize_vector_db()
    pdf_directory = r'D:\chatbot\pdfs'
    os.makedirs(pdf_directory, exist_ok=True)
    
    chunks = load_documents(pdf_directory)
    if chunks:
        store_chunks_in_db(chunks, collection)
    else:
        print(f"No PDF files found in: {pdf_directory}")
        return
    
    response_helper = ResponseHelper(collection)
    
    # Main interaction loop
    while True:
        user_query = input("\nAsk me a question (or 'exit' to quit): ")
        if user_query.lower() in ['exit', 'quit', 'bye']:
            break
        response_helper.generate_response(user_query)

if __name__ == '__main__':
    main()