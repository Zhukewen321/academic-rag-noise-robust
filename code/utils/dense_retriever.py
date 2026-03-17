# ==========================================
# File: utils/dense_retriever.py
# Description: Dense retriever using FAISS
# ==========================================

import numpy as np
from typing import List, Dict

class DenseRetriever:
    """Dense retriever using sentence embeddings and FAISS"""
    
    def __init__(self, embedding_model, faiss_index, papers_metadata: List[Dict]):
        """
        Initialize dense retriever
        
        Args:
            embedding_model: SentenceTransformer model
            faiss_index: FAISS index
            papers_metadata: List of paper metadata dicts
        """
        self.embedding_model = embedding_model
        self.faiss_index = faiss_index
        self.papers_metadata = papers_metadata
        
        print(f"   Dense retriever initialized with {len(papers_metadata)} papers")
    
    def retrieve(self, query: str, top_k: int = 100) -> List[Dict]:
        """
        Retrieve top-k papers using dense embeddings
        
        Args:
            query: Query string
            top_k: Number of results to return
            
        Returns:
            List of paper dicts with similarity scores
        """
        
        # Encode query
        query_embedding = self.embedding_model.encode([query])
        query_embedding = query_embedding.astype('float32')
        
        # Search FAISS index
        distances, indices = self.faiss_index.search(query_embedding, top_k)
        
        # Format results
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            paper = self.papers_metadata[idx]
            similarity_score = 1 / (1 + distance)
            
            results.append({
                'id': paper['id'],
                'title': paper['title'],
                'abstract': paper['abstract'],
                'similarity': float(similarity_score),
                'distance': float(distance),
                'rank': len(results) + 1
            })
        
        return results