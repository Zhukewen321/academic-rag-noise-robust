# ==========================================
# File: 02_seed_topics_retrieval.py
# Description: Multi-channel retrieval for seed topics
# ==========================================

import os
import sys
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import pickle
import json
from tqdm import tqdm
import glob

sys.path.append('/autodl-fs/data/RAG_ML/code2/utils')

from bm25_retriever import BM25Retriever
from dense_retriever import DenseRetriever
from query_expander import QueryExpander
from hybrid_retriever import HybridRetriever

# ==========================================
# Configuration
# ==========================================

BASE_DIR = "/autodl-fs/data/RAG_ML"
MODEL_DIR = os.path.join(BASE_DIR, "model")
INDEX_DIR = os.path.join(BASE_DIR, "faiss_index")
OUTPUT_DIR = os.path.join(BASE_DIR, "seed_topics_v2")

os.makedirs(OUTPUT_DIR, exist_ok=True)

FAISS_INDEX_PATH = os.path.join(INDEX_DIR, "papers_faiss.index")
METADATA_PATH = os.path.join(INDEX_DIR, "papers_metadata.pkl")
BM25_INDEX_PATH = os.path.join(INDEX_DIR, "papers_bm25.pkl")

API_KEY = "sk-JIyqCKChYEdL4DBa8CzJ9RZTjnEqVezazqPDERZOfGEX7SyF"
BASE_URL = "https://api.qingyuntop.top/v1"

SEED_TOPICS = [
    "transformer attention mechanism optimization",
    "large language model training and inference",
    "convolutional neural network architectures",
    "recurrent neural networks and sequence modeling",
    "neural network optimization algorithms",
    "diffusion models for image generation",
    "generative adversarial networks",
    "variational autoencoders and latent representations",
    "autoregressive models for generation",
    "reinforcement learning policy gradient methods",
    "deep q-learning and value-based methods",
    "multi-agent reinforcement learning",
    "offline reinforcement learning",
    "neural network model compression and quantization",
    "knowledge distillation techniques",
    "efficient neural architecture design",
    "pruning and sparsity in neural networks",
    "few-shot learning and meta-learning",
    "transfer learning and domain adaptation",
    "zero-shot learning methods",
    "computer vision object detection and segmentation",
    "image classification and recognition",
    "video understanding and action recognition",
    "graph neural networks for relational data",
    "neural networks for point clouds",
    "self-supervised learning and contrastive learning",
    "contrastive representation learning",
    "adversarial robustness and defense",
    "explainable ai and model interpretability",
    "continual learning and lifelong learning",
    "multi-modal learning vision and language",
    "neural architecture search and automl",
    "bayesian deep learning and uncertainty quantification",
    "federated learning and privacy preserving machine learning",
    "time series forecasting with deep learning"
]

# ==========================================
# Load Resources
# ==========================================

print("=" * 80)
print("LOADING RESOURCES")
print("=" * 80)

print("\n1. Loading embedding model...")
local_model_base = os.path.join(
    MODEL_DIR, 
    "models--sentence-transformers--paraphrase-MiniLM-L6-v2", 
    "snapshots"
)
snapshot_dirs = glob.glob(os.path.join(local_model_base, "*"))

if snapshot_dirs:
    local_model_path = snapshot_dirs[0]
    embedding_model = SentenceTransformer(local_model_path)
    print(f"   Embedding model loaded from {local_model_path}")
else:
    print(f"   ERROR: Model not found in {local_model_base}")
    exit(1)

print("\n2. Loading FAISS index...")
faiss_index = faiss.read_index(FAISS_INDEX_PATH)
print(f"   FAISS index loaded: {faiss_index.ntotal} papers")

print("\n3. Loading papers metadata...")
with open(METADATA_PATH, 'rb') as f:
    papers_metadata = pickle.load(f)
print(f"   Metadata loaded: {len(papers_metadata)} papers")

# ==========================================
# Build Retrievers
# ==========================================

print("\n" + "=" * 80)
print("BUILDING RETRIEVERS")
print("=" * 80)

print("\n1. Initializing Dense retriever...")
dense_retriever = DenseRetriever(embedding_model, faiss_index, papers_metadata)

print("\n2. Building BM25 retriever...")
if os.path.exists(BM25_INDEX_PATH):
    print("   Loading existing BM25 index...")
    bm25_retriever = BM25Retriever.load(BM25_INDEX_PATH)
else:
    print("   Building new BM25 index...")
    bm25_retriever = BM25Retriever(papers_metadata)
    bm25_retriever.save(BM25_INDEX_PATH)

print("\n3. Initializing Query expander...")
query_expander = QueryExpander(API_KEY, BASE_URL)

print("\n4. Initializing Hybrid retriever...")
hybrid_retriever = HybridRetriever(dense_retriever, bm25_retriever, query_expander)

print("\n" + "=" * 80)
print("ALL RETRIEVERS READY")
print("=" * 80)

# ==========================================
# Retrieve Papers
# ==========================================

print("\n" + "=" * 80)
print("RETRIEVING PAPERS FOR SEED TOPICS")
print("=" * 80)
print(f"Retrieving top-100 papers for {len(SEED_TOPICS)} topics")
print(f"Methods: Dense, BM25, Hybrid, Hybrid+Expansion")
print("=" * 80)

all_topic_results = {}

for topic_idx, topic in enumerate(tqdm(SEED_TOPICS, desc="Processing topics")):
    
    results = hybrid_retriever.retrieve_all_methods(topic, top_k=100)
    
    all_topic_results[topic] = {
        'topic_index': topic_idx,
        'topic': topic,
        'dense': results['dense'],
        'bm25': results['bm25'],
        'hybrid': results['hybrid'],
        'hybrid_expansion': results['hybrid_expansion'],
        'expanded_query': results['expanded_query']
    }
    
    if topic_idx == 0:
        print(f"\n\nExample: Topic '{topic}'")
        print(f"  Expanded to: '{results['expanded_query']}'")
        print(f"  Dense top-3:")
        for i, p in enumerate(results['dense'][:3]):
            print(f"    {i+1}. {p['title'][:70]}...")
            print(f"       Similarity: {p['similarity']:.4f}")

# ==========================================
# Save Results
# ==========================================

print("\n" + "=" * 80)
print("SAVING RESULTS")
print("=" * 80)

os.makedirs(os.path.join(OUTPUT_DIR, "dense"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "bm25"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "hybrid"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "hybrid_expansion"), exist_ok=True)

for topic, results in tqdm(all_topic_results.items(), desc="Saving files"):
    topic_idx = results['topic_index']
    topic_name = topic.replace(" ", "_")[:50]
    filename = f"topic_{topic_idx:02d}_{topic_name}.json"
    
    for method in ['dense', 'bm25', 'hybrid', 'hybrid_expansion']:
        filepath = os.path.join(OUTPUT_DIR, method, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump({
                'topic': topic,
                'method': method,
                'papers': results[method]
            }, f, indent=2, ensure_ascii=False)

complete_output = os.path.join(OUTPUT_DIR, "all_topics_all_methods.json")
with open(complete_output, 'w', encoding='utf-8') as f:
    json.dump(all_topic_results, f, indent=2, ensure_ascii=False)
print(f"\nComplete results saved to: {complete_output}")

summary = {
    'total_topics': len(SEED_TOPICS),
    'papers_per_topic': 100,
    'retrieval_methods': ['dense', 'bm25', 'hybrid', 'hybrid_expansion'],
    'topics': SEED_TOPICS
}

summary_path = os.path.join(OUTPUT_DIR, "summary.json")
with open(summary_path, 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print(f"Summary saved to: {summary_path}")

print("\n" + "=" * 80)
print("RETRIEVAL COMPLETE")
print("=" * 80)
print(f"Total topics: {len(SEED_TOPICS)}")
print(f"Next step: Run 03multi-agent_generate_sft_v2.py")
print("=" * 80)