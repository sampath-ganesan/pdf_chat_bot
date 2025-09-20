from typing import List, Tuple
import ollama

class ResponseHelper:
    def __init__(self, collection):
        self.collection = collection        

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

    def retrieve(self, query: str, top_k: int = 3, min_score: float = 0.5) -> List[Tuple[str, float]]:
        """Retrieve most relevant chunks using ChromaDB with minimum relevance threshold"""
        results = self.collection.query(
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
        retrieved = ResponseHelper.retrieve(query)
        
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
        if not ResponseHelper.validate_response(full_response, context):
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
