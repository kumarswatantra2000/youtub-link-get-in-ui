import os
import openai
import numpy as np
from embeddings import search_similar_segments, create_embeddings

class VideoQASystem:
    def __init__(self, transcript_segments, frame_captions, summary):
        """
        Initialize the Video QA System.
        
        Args:
            transcript_segments (list): List of transcript segment dictionaries
            frame_captions (list): List of frame caption dictionaries
            summary (str): Overall summary of the video
        """
        self.transcript_segments = transcript_segments
        self.frame_captions = frame_captions
        self.summary = summary
        
        # Create embeddings and index
        self.index, self.documents = create_embeddings(transcript_segments, frame_captions)
        
        # Set OpenAI API key if available
        self.use_openai = bool(os.environ.get("OPENAI_API_KEY"))
    
    def answer_question(self, question, max_context_items=5):
        """
        Answer a question about the video content.
        
        Args:
            question (str): User's question
            max_context_items (int): Maximum number of context items to include
            
        Returns:
            tuple: (answer, citations) where answer is a string and citations is a list of citation dictionaries
        """
        try:
            # Search for relevant segments
            relevant_items = search_similar_segments(question, self.index, self.documents, top_k=max_context_items)
            
            # Prepare context from relevant items
            context = self._prepare_context(relevant_items)
            
            # Generate answer
            if self.use_openai:
                answer = self._generate_answer_openai(question, context, relevant_items)
            else:
                answer = self._generate_answer_local(question, context, relevant_items)
            
            # Prepare citations
            citations = self._prepare_citations(relevant_items)
            
            return answer, citations
            
        except Exception as e:
            print(f"Error answering question: {str(e)}")
            return f"Error answering question: {str(e)}", []
    
    def _prepare_context(self, relevant_items):
        """
        Prepare context from relevant items for the language model.
        
        Args:
            relevant_items (list): List of relevant document dictionaries
            
        Returns:
            str: Formatted context string
        """
        context_parts = [f"VIDEO SUMMARY:\n{self.summary}\n\nRELEVANT CONTENT:"]
        
        for i, item in enumerate(relevant_items):
            if item["type"] == "transcript":
                context_parts.append(f"[TRANSCRIPT {i+1}] {item['timestamp']}:\n{item['text']}")
            else:  # frame caption
                context_parts.append(f"[FRAME {i+1}] {item['timestamp']}:\n{item['text']}")
        
        return "\n\n".join(context_parts)
    
    def _generate_answer_openai(self, question, context, relevant_items):
        """
        Generate an answer using OpenAI's API.
        
        Args:
            question (str): User's question
            context (str): Prepared context
            relevant_items (list): List of relevant document dictionaries
            
        Returns:
            str: Generated answer
        """
        try:
            # Initialize OpenAI client
            client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
            
            # Prepare the prompt
            prompt = f"""You are an AI assistant that answers questions about video content. 
            Answer the question based ONLY on the provided context. If you cannot answer the question 
            based on the context, say "I don't have enough information to answer this question."
            
            When referencing specific parts of the video, include the timestamp in your answer.
            
            CONTEXT:
            {context}
            
            QUESTION: {question}
            
            ANSWER:"""
            
            # Generate completion
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",  # or gpt-4 if available
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that answers questions about video content based on provided context."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=500,
                temperature=0.3
            )
            
            # Extract and return the answer
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            print(f"Error generating answer with OpenAI: {str(e)}")
            return self._generate_answer_local(question, context, relevant_items)  # Fallback to local
    
    def _generate_answer_local(self, question, context, relevant_items):
        """
        Generate an answer using a simple local approach (fallback).
        
        Args:
            question (str): User's question
            context (str): Prepared context
            relevant_items (list): List of relevant document dictionaries
            
        Returns:
            str: Generated answer
        """
        # This is a simple fallback when OpenAI is not available
        # In a real implementation, you might want to use a local language model
        
        # For now, we'll just return the most relevant segment with a simple prefix
        if relevant_items:
            top_item = relevant_items[0]
            answer = f"Based on the video at {top_item['timestamp']}, I found this relevant information: {top_item['text']}"
            
            # Add a note about additional context if available
            if len(relevant_items) > 1:
                answer += f"\n\nThere are {len(relevant_items)-1} more relevant segments in the video that might help answer your question."
        else:
            answer = "I don't have enough information to answer this question based on the video content."
        
        return answer
    
    def _prepare_citations(self, relevant_items):
        """
        Prepare citations from relevant items.
        
        Args:
            relevant_items (list): List of relevant document dictionaries
            
        Returns:
            list: List of citation dictionaries
        """
        citations = []
        
        for item in relevant_items:
            citation = {
                "text": item["text"],
                "timestamp": item["timestamp"],
                "timestamp_seconds": item["timestamp_seconds"],
                "type": item["type"],
                "score": item.get("score", 0)
            }
            
            citations.append(citation)
        
        return citations