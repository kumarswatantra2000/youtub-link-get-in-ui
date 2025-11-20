import os
import numpy as np
import faiss
import torch
from transformers import AutoTokenizer, AutoModel
import openai

# Check if CUDA is available and set device accordingly
device = "cuda" if torch.cuda.is_available() else "cpu"

def create_embeddings(transcript_segments, frame_captions=None):
    """
    Create embeddings for transcript segments and frame captions.
    
    Args:
        transcript_segments (list): List of transcript segment dictionaries
        frame_captions (list, optional): List of frame caption dictionaries
        
    Returns:
        tuple: (index, documents) where index is the FAISS index and documents is the list of documents
    """
    try:
        # Prepare documents from transcript segments and frame captions
        documents = []
        
        # Add transcript segments
        for segment in transcript_segments:
            documents.append({
                "text": segment["text"],
                "type": "transcript",
                "timestamp": segment["timestamp"],
                "timestamp_seconds": segment["timestamp_seconds"],
                "start": segment["start"],
                "end": segment["end"]
            })
        
        # Add frame captions if provided
        if frame_captions:
            for frame in frame_captions:
                documents.append({
                    "text": frame["caption"],
                    "type": "frame",
                    "timestamp": frame["timestamp"],
                    "timestamp_seconds": frame["timestamp_seconds"],
                    "image_path": frame["path"]
                })
        
        # Create embeddings using OpenAI's API or a local model
        if os.environ.get("OPENAI_API_KEY"):
            # Use OpenAI's embeddings API
            embeddings = create_openai_embeddings([doc["text"] for doc in documents])
        else:
            # Use a local model as fallback
            embeddings = create_local_embeddings([doc["text"] for doc in documents])
        
        # Create a FAISS index for fast similarity search
        dimension = embeddings.shape[1]  # Get embedding dimension
        index = faiss.IndexFlatL2(dimension)  # L2 distance index
        
        # Add embeddings to the index
        index.add(embeddings)
        
        print(f"Created embeddings for {len(documents)} documents with dimension {dimension}")
        return index, documents
        
    except Exception as e:
        print(f"Error creating embeddings: {str(e)}")
        raise e

def create_openai_embeddings(texts):
    """
    Create embeddings using OpenAI's API.
    
    Args:
        texts (list): List of text strings
        
    Returns:
        numpy.ndarray: Array of embeddings
    """
    try:
        # Ensure API key is set
        if not os.environ.get("OPENAI_API_KEY"):
            raise ValueError("OpenAI API key not found in environment variables")
        
        # Initialize OpenAI client
        client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        
        # Create embeddings in batches (to avoid API limits)
        batch_size = 100
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            
            response = client.embeddings.create(
                input=batch_texts,
                model="text-embedding-ada-002"  # or the latest embedding model
            )
            
            # Extract embeddings from response
            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)
        
        # Convert to numpy array
        embeddings_array = np.array(all_embeddings, dtype=np.float32)
        
        return embeddings_array
        
    except Exception as e:
        print(f"Error creating OpenAI embeddings: {str(e)}")
        raise e

def create_local_embeddings(texts):
    """
    Create embeddings using a local model (sentence-transformers).
    
    Args:
        texts (list): List of text strings
        
    Returns:
        numpy.ndarray: Array of embeddings
    """
    try:
        # Load model and tokenizer
        tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        model = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2").to(device)
        
        # Create embeddings in batches
        batch_size = 32
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            
            # Tokenize and prepare input
            encoded_input = tokenizer(batch_texts, padding=True, truncation=True, 
                                     max_length=512, return_tensors='pt').to(device)
            
            # Get model output
            with torch.no_grad():
                model_output = model(**encoded_input)
                
            # Mean pooling to get sentence embeddings
            attention_mask = encoded_input['attention_mask']
            token_embeddings = model_output.last_hidden_state
            
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            batch_embeddings = (sum_embeddings / sum_mask).cpu().numpy()
            
            all_embeddings.append(batch_embeddings)
        
        # Combine all batches
        embeddings_array = np.vstack(all_embeddings).astype(np.float32)
        
        return embeddings_array
        
    except Exception as e:
        print(f"Error creating local embeddings: {str(e)}")
        raise e

def search_similar_segments(query, index, documents, top_k=5):
    """
    Search for segments similar to the query.
    
    Args:
        query (str): Query text
        index (faiss.Index): FAISS index of embeddings
        documents (list): List of document dictionaries
        top_k (int): Number of results to return
        
    Returns:
        list: List of similar document dictionaries with scores
    """
    try:
        # Create embedding for the query
        if os.environ.get("OPENAI_API_KEY"):
            query_embedding = create_openai_embeddings([query])
        else:
            query_embedding = create_local_embeddings([query])
        
        # Search the index
        distances, indices = index.search(query_embedding, top_k)
        
        # Get the corresponding documents
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(documents):  # Ensure index is valid
                result = documents[idx].copy()
                result["score"] = float(1.0 - distances[0][i])  # Convert distance to similarity score
                results.append(result)
        
        return results
        
    except Exception as e:
        print(f"Error searching similar segments: {str(e)}")
        raise e