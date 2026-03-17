# ==========================================
# File: utils/bm25_retriever.py
# Description: BM25 retriever for keyword-based search
# ==========================================

import pickle
import numpy as np
from typing import List, Dict
from collections import Counter
import math

class BM25Retriever:
    """BM25 retriever for keyword-based search"""
    
    def __init__(self, papers_metadata: List[Dict], k1: float = 1.5, b: float = 0.75):
        """
        Initialize BM25 retriever
        
        Args:
            papers_metadata: List of paper metadata dicts
            k1: BM25 parameter (term frequency saturation)
            b: BM25 parameter (length normalization)
        """
        self.papers_metadata = papers_metadata
        self.k1 = k1
        self.b = b
        
        print("   Building BM25 index...")
        self._build_index()
        print(f"   BM25 index built: {len(self.papers_metadata)} papers")
    
    def _build_index(self):
        """Build inverted index and compute document statistics"""
        
        # Tokenize all documents
        self.tokenized_docs = []
        for paper in self.papers_metadata:
            text = paper['title'] + " " + paper['abstract']
            tokens = self._tokenize(text)
            self.tokenized_docs.append(tokens)
        
        # Compute document lengths
        self.doc_lengths = [len(doc) for doc in self.tokenized_docs]
        self.avg_doc_length = sum(self.doc_lengths) / len(self.doc_lengths)
        
        # Build inverted index: term -> [(doc_id, term_freq), ...]
        self.inverted_index = {}
        for doc_id, tokens in enumerate(self.tokenized_docs):
            term_freqs = Counter(tokens)
            for term, freq in term_freqs.items():
                if term not in self.inverted_index:
                    self.inverted_index[term] = []
                self.inverted_index[term].append((doc_id, freq))
        
        # Compute IDF for each term
        num_docs = len(self.tokenized_docs)
        self.idf = {}
        for term, postings in self.inverted_index.items():
            df = len(postings)  # document frequency
            idf = math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)
            self.idf[term] = idf
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization: lowercase and split"""
        return text.lower().split()
    
    def retrieve(self, query: str, top_k: int = 100) -> List[Dict]:
        """
        Retrieve top-k papers using BM25
        
        Args:
            query: Query string
            top_k: Number of results to return
            
        Returns:
            List of paper dicts with BM25 scores
        """
        
        query_tokens = self._tokenize(query)
        
        # Compute BM25 scores for all documents
        scores = np.zeros(len(self.papers_metadata))
        
        for term in query_tokens:
            if term not in self.inverted_index:
                continue
            
            idf = self.idf[term]
            
            for doc_id, term_freq in self.inverted_index[term]:
                doc_length = self.doc_lengths[doc_id]
                
                # BM25 formula
                numerator = term_freq * (self.k1 + 1)
                denominator = term_freq + self.k1 * (
                    1 - self.b + self.b * (doc_length / self.avg_doc_length)
                )
                
                scores[doc_id] += idf * (numerator / denominator)
        
        # Get top-k results
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # Only include papers with non-zero scores
                paper = self.papers_metadata[idx]
                results.append({
                    'id': paper['id'],
                    'title': paper['title'],
                    'abstract': paper['abstract'],
                    'bm25_score': float(scores[idx]),
                    'rank': len(results) + 1
                })
        
        return results
    
    def save(self, filepath: str):
        """Save BM25 index to disk"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'papers_metadata': self.papers_metadata,
                'tokenized_docs': self.tokenized_docs,
                'doc_lengths': self.doc_lengths,
                'avg_doc_length': self.avg_doc_length,
                'inverted_index': self.inverted_index,
                'idf': self.idf,
                'k1': self.k1,
                'b': self.b
            }, f)
    
    @classmethod
    def load(cls, filepath: str):
        """Load BM25 index from disk"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        retriever = cls.__new__(cls)
        retriever.papers_metadata = data['papers_metadata']
        retriever.tokenized_docs = data['tokenized_docs']
        retriever.doc_lengths = data['doc_lengths']
        retriever.avg_doc_length = data['avg_doc_length']
        retriever.inverted_index = data['inverted_index']
        retriever.idf = data['idf']
        retriever.k1 = data['k1']
        retriever.b = data['b']
        
        return retriever