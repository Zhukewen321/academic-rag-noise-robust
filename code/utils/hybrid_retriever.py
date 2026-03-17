# ==========================================
# File: utils/hybrid_retriever.py
# Description: Hybrid retriever using RRF to combine multiple methods
# ==========================================

import numpy as np
from typing import List, Dict

class HybridRetriever:
    """Hybrid retriever combining Dense and BM25 using RRF"""
    
    def __init__(self, dense_retriever, bm25_retriever, query_expander, rrf_k: int = 60):
        """
        Initialize hybrid retriever
        
        Args:
            dense_retriever: DenseRetriever instance
            bm25_retriever: BM25Retriever instance
            query_expander: QueryExpander instance
            rrf_k: RRF parameter (default: 60)
        """
        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.query_expander = query_expander
        self.rrf_k = rrf_k
        
        print(f"   Hybrid retriever initialized with RRF k={rrf_k}")
    
    def _compute_rrf_score(self, rank: int) -> float:
        """
        Compute RRF score for a given rank
        
        Args:
            rank: Rank position (1-indexed)
            
        Returns:
            RRF score
        """
        return 1.0 / (self.rrf_k + rank)
    
    def _merge_with_rrf(self, results_list: List[List[Dict]]) -> List[Dict]:
        """
        Merge multiple result lists using RRF
        
        Args:
            results_list: List of result lists from different methods
            
        Returns:
            Merged and deduplicated results
        """
        
        # Collect all paper IDs and their RRF scores
        paper_scores = {}
        paper_data = {}
        
        for results in results_list:
            for rank, paper in enumerate(results, start=1):
                paper_id = paper['id']
                rrf_score = self._compute_rrf_score(rank)
                
                if paper_id not in paper_scores:
                    paper_scores[paper_id] = 0
                    paper_data[paper_id] = paper
                
                paper_scores[paper_id] += rrf_score
        
        # Sort by RRF score
        sorted_paper_ids = sorted(
            paper_scores.keys(), 
            key=lambda x: paper_scores[x], 
            reverse=True
        )
        
        # Build final results
        merged_results = []
        for paper_id in sorted_paper_ids:
            paper = paper_data[paper_id].copy()
            paper['hybrid_score'] = paper_scores[paper_id]
            paper['rank'] = len(merged_results) + 1
            merged_results.append(paper)
        
        return merged_results
    
    def retrieve(self, query: str, top_k: int = 100, 
                 use_query_expansion: bool = False) -> List[Dict]:
        """
        Retrieve papers using hybrid method
        
        Args:
            query: Query string
            top_k: Number of final results
            use_query_expansion: Whether to use query expansion
            
        Returns:
            List of papers with hybrid scores
        """
        
        # Optionally expand query
        if use_query_expansion:
            query = self.query_expander.expand(query)
        
        # Retrieve from both methods
        dense_results = self.dense_retriever.retrieve(query, top_k=100)
        bm25_results = self.bm25_retriever.retrieve(query, top_k=100)
        
        # Merge with RRF
        merged_results = self._merge_with_rrf([dense_results, bm25_results])
        
        return merged_results[:top_k]
    
    def retrieve_all_methods(self, query: str, top_k: int = 100) -> Dict[str, List[Dict]]:
        """
        Retrieve papers using all methods separately
        
        Args:
            query: Query string
            top_k: Number of results per method
            
        Returns:
            Dictionary with results from each method
        """
        
        # Dense
        dense_results = self.dense_retriever.retrieve(query, top_k=top_k)
        
        # BM25
        bm25_results = self.bm25_retriever.retrieve(query, top_k=top_k)
        
        # Hybrid (no expansion)
        hybrid_results = self.retrieve(query, top_k=top_k, use_query_expansion=False)
        
        # Hybrid with expansion
        expanded_query = self.query_expander.expand(query)
        hybrid_expansion_results = self.retrieve(
            expanded_query, 
            top_k=top_k, 
            use_query_expansion=False
        )
        
        return {
            'dense': dense_results,
            'bm25': bm25_results,
            'hybrid': hybrid_results,
            'hybrid_expansion': hybrid_expansion_results,
            'expanded_query': expanded_query
        }