# ==========================================
# File: utils/query_expander.py
# Description: Query expansion using GPT-4o-mini
# ==========================================

import os
from typing import List
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

class QueryExpander:
    """Expand queries using LLM to improve retrieval"""
    
    def __init__(self, api_key: str, base_url: str, model: str = "gpt-4o-mini"):
        """
        Initialize query expander
        
        Args:
            api_key: OpenAI API key
            base_url: API base URL
            model: Model name (default: gpt-4o-mini)
        """
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        
        os.environ["OPENAI_API_KEY"] = api_key
        
        self.llm = ChatOpenAI(
            model=model,
            temperature=0.3,
            base_url=base_url,
            api_key=api_key,
            timeout=30
        )
        
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a query expansion expert for academic paper search.

Given a query, expand it by adding:
1. Synonyms and related terms
2. Common abbreviations and full forms
3. Related technical concepts

Rules:
- Keep the expansion concise (max 20 words)
- Focus on technical/academic terms
- Do NOT change the core meaning
- Output ONLY the expanded query, no explanation

Example:
Input: "transformer attention mechanism"
Output: "transformer self-attention mechanism multi-head attention architecture neural network"
"""),
            ("user", "Query: {query}\n\nExpanded query:")
        ])
        
        print(f"   Query expander initialized with model: {model}")
    
    def expand(self, query: str) -> str:
        """
        Expand a query
        
        Args:
            query: Original query string
            
        Returns:
            Expanded query string
        """
        try:
            response = self.llm.invoke(
                self.prompt.format_messages(query=query)
            )
            expanded = response.content.strip()
            return expanded
        except Exception as e:
            print(f"   Warning: Query expansion failed: {e}")
            print(f"   Falling back to original query")
            return query
    
    def expand_batch(self, queries: List[str]) -> List[str]:
        """
        Expand multiple queries
        
        Args:
            queries: List of query strings
            
        Returns:
            List of expanded query strings
        """
        return [self.expand(q) for q in queries]