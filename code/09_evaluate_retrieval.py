# ==========================================
# File: evaluate_all_methods_fast.py
# Description: Super fast evaluation with Top-100 reranking
# ==========================================

import os
import json
import pickle
import numpy as np
import faiss
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi

BASE_DIR = "/autodl-fs/data/RAG_ML"
DATA_DIR = os.path.join(BASE_DIR, "sft_data_v3")
INDEX_DIR = os.path.join(BASE_DIR, "faiss_index")

print("="*80)
print("SUPER FAST EVALUATION - ALL METHODS")
print("="*80)

# ==========================================
# Load Data
# ==========================================

print("\nLoading test data and papers...")

with open(f"{DATA_DIR}/test_retrieval.json", 'r') as f:
    test_data = json.load(f)['samples']

with open(os.path.join(INDEX_DIR, "papers_metadata.pkl"), 'rb') as f:
    papers = pickle.load(f)

print(f"[OK] Test samples: {len(test_data)}")
print(f"[OK] Papers in corpus: {len(papers)}")

# ==========================================
# Load Models
# ==========================================

print("\n" + "="*80)
print("Loading models...")
print("="*80)

import glob

original_model_path = glob.glob(
    '/autodl-fs/data/RAG_ML/model/models--sentence-transformers--paraphrase-MiniLM-L6-v2/snapshots/*'
)[0]
original_embedding = SentenceTransformer(original_model_path)
original_index = faiss.read_index(os.path.join(INDEX_DIR, "papers_faiss.index"))
print("1. [OK] Original Embedding")

finetuned_embedding = SentenceTransformer('/autodl-fs/data/RAG_ML/models/miniLM-finetuned')
finetuned_index = faiss.read_index(os.path.join(INDEX_DIR, "papers_faiss_miniLM_finetuned.index"))
print("2. [OK] Fine-tuned Embedding")

cross_encoder = CrossEncoder('/autodl-fs/data/RAG_ML/models/cross-encoder-reranker')
print("3. [OK] Cross-Encoder")

with open(os.path.join(INDEX_DIR, "papers_bm25.pkl"), 'rb') as f:
    bm25_data = pickle.load(f)

print("4. Building BM25 index...")
bm25 = BM25Okapi(bm25_data['tokenized_docs'])
print("   [OK] BM25 ready")

# ==========================================
# Fast BM25 Search
# ==========================================

def bm25_search_fast(queries, top_k=20):
    all_results = []
    for query in tqdm(queries, desc="BM25 search"):
        query_tokens = query.lower().split()
        scores = bm25.get_scores(query_tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        all_results.append(top_indices)
    return all_results

# ==========================================
# RRF Fusion
# ==========================================

def reciprocal_rank_fusion(results_list, k=60):
    scores = {}
    for results in results_list:
        for rank, paper_id in enumerate(results):
            if paper_id not in scores:
                scores[paper_id] = 0
            scores[paper_id] += 1.0 / (k + rank + 1)
    sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [paper_id for paper_id, score in sorted_results]

# ==========================================
# STAGE 1: Dense + BM25 Retrieval
# ==========================================

print("\n" + "="*80)
print("STAGE 1: Dense + BM25 Retrieval")
print("="*80)

questions = [s['input']['question'] for s in test_data]
gt_ids_list = [set(s['ground_truth']['ground_truth_paper_ids']) for s in test_data]

print("Encoding questions with Original Embedding...")
queries_emb_orig = original_embedding.encode(questions, show_progress_bar=True, batch_size=32)

print("Encoding questions with Fine-tuned Embedding...")
queries_emb_ft = finetuned_embedding.encode(questions, show_progress_bar=True, batch_size=32)

print("Searching with Original Dense...")
_, indices_orig = original_index.search(queries_emb_orig.astype('float32'), 20)

print("Searching with Fine-tuned Dense...")
_, indices_ft = finetuned_index.search(queries_emb_ft.astype('float32'), 20)

print("Searching with BM25...")
bm25_results = bm25_search_fast(questions, top_k=20)

dense_ids = [[papers[i]['id'] for i in indices_orig[q]] for q in range(len(questions))]
dense_ft_ids = [[papers[i]['id'] for i in indices_ft[q]] for q in range(len(questions))]
bm25_ids = [[papers[i]['id'] for i in bm25_results[q]] for q in range(len(questions))]

print("Computing Hybrid with RRF...")
hybrid_ids = []
hybrid_ft_ids = []

for i in tqdm(range(len(questions)), desc="RRF"):
    hybrid_ids.append(reciprocal_rank_fusion([dense_ids[i][:50], bm25_ids[i][:50]]))
    hybrid_ft_ids.append(reciprocal_rank_fusion([dense_ft_ids[i][:50], bm25_ids[i][:50]]))

print("Computing Recall metrics...")

results = {f'{m}_r{k}': [] for m in ['dense', 'dense_ft', 'bm25', 'hybrid', 'hybrid_ft'] for k in [5, 10, 20]}

for i in tqdm(range(len(questions)), desc="Stage 1 Recall"):
    gt = gt_ids_list[i]
    if not gt:
        continue
    
    for k in [5, 10, 20]:
        results[f'dense_r{k}'].append(len(set(dense_ids[i][:k]) & gt) / len(gt))
        results[f'dense_ft_r{k}'].append(len(set(dense_ft_ids[i][:k]) & gt) / len(gt))
        results[f'bm25_r{k}'].append(len(set(bm25_ids[i][:k]) & gt) / len(gt))
        results[f'hybrid_r{k}'].append(len(set(hybrid_ids[i][:k]) & gt) / len(gt))
        results[f'hybrid_ft_r{k}'].append(len(set(hybrid_ft_ids[i][:k]) & gt) / len(gt))

# ==========================================
# STAGE 2: Cross-Encoder Reranking
# ==========================================

print("\n" + "="*80)
print("STAGE 2: Cross-Encoder Reranking (Top-100)")
print("="*80)

print("Preparing Top-100 candidates...")

dense_top100 = []
dense_ft_top100 = []
hybrid_top100 = []
hybrid_ft_top100 = []

for i in tqdm(range(len(questions)), desc="Preparing"):
    _, idx = original_index.search(queries_emb_orig[i:i+1].astype('float32'), 100)
    dense_top100.append([papers[j] for j in idx[0]])
    
    _, idx = finetuned_index.search(queries_emb_ft[i:i+1].astype('float32'), 100)
    dense_ft_top100.append([papers[j] for j in idx[0]])
    
    h = []
    for pid in hybrid_ids[i][:100]:
        for p in papers:
            if p['id'] == pid:
                h.append(p)
                break
    hybrid_top100.append(h)
    
    h = []
    for pid in hybrid_ft_ids[i][:100]:
        for p in papers:
            if p['id'] == pid:
                h.append(p)
                break
    hybrid_ft_top100.append(h)

def rerank(questions, papers_list):
    all_ranked = []
    for i in tqdm(range(len(questions)), desc="Reranking"):
        pairs = [[questions[i], f"{p['title']} {p['abstract']}"] for p in papers_list[i]]
        scores = cross_encoder.predict(pairs, batch_size=64, show_progress_bar=False)
        ranked = sorted(zip(papers_list[i], scores), key=lambda x: x[1], reverse=True)
        all_ranked.append(ranked)
    return all_ranked

print("Reranking Dense...")
dense_reranked = rerank(questions, dense_top100)

print("Reranking Dense FT...")
dense_ft_reranked = rerank(questions, dense_ft_top100)

print("Reranking Hybrid...")
hybrid_reranked = rerank(questions, hybrid_top100)

print("Reranking Hybrid FT...")
hybrid_ft_reranked = rerank(questions, hybrid_ft_top100)

print("Computing reranked Recall...")

for m in ['dense_rerank', 'dense_ft_rerank', 'hybrid_rerank', 'hybrid_ft_rerank']:
    for k in [5, 10, 20]:
        results[f'{m}_r{k}'] = []

for i in tqdm(range(len(questions)), desc="Stage 2 Recall"):
    gt = gt_ids_list[i]
    if not gt:
        continue
    
    for k in [5, 10, 20]:
        topk = [p for p, s in dense_reranked[i][:k]]
        results[f'dense_rerank_r{k}'].append(len(set([p['id'] for p in topk]) & gt) / len(gt))
        
        topk = [p for p, s in dense_ft_reranked[i][:k]]
        results[f'dense_ft_rerank_r{k}'].append(len(set([p['id'] for p in topk]) & gt) / len(gt))
        
        topk = [p for p, s in hybrid_reranked[i][:k]]
        results[f'hybrid_rerank_r{k}'].append(len(set([p['id'] for p in topk]) & gt) / len(gt))
        
        topk = [p for p, s in hybrid_ft_reranked[i][:k]]
        results[f'hybrid_ft_rerank_r{k}'].append(len(set([p['id'] for p in topk]) & gt) / len(gt))

# ==========================================
# Print Results
# ==========================================

print("\n" + "="*80)
print("FINAL RESULTS")
print("="*80)

stats = {k: np.mean(v) if v else 0 for k, v in results.items()}

methods = [
    ('Dense (Original)', 'dense'),
    ('Dense (Fine-tuned)', 'dense_ft'),
    ('BM25', 'bm25'),
    ('Hybrid (Dense+BM25)', 'hybrid'),
    ('Hybrid FT (Dense FT+BM25)', 'hybrid_ft'),
    ('Dense + Reranker', 'dense_rerank'),
    ('Dense FT + Reranker', 'dense_ft_rerank'),
    ('Hybrid + Reranker', 'hybrid_rerank'),
    ('Hybrid FT + Reranker', 'hybrid_ft_rerank')
]

print(f"\n{'Method':<35} {'R@5':<10} {'R@10':<10} {'R@20':<10}")
print("-"*65)

for name, method in methods:
    r5 = stats.get(f'{method}_r5', 0)
    r10 = stats.get(f'{method}_r10', 0)
    r20 = stats.get(f'{method}_r20', 0)
    print(f"{name:<35} {r5:<10.3f} {r10:<10.3f} {r20:<10.3f}")

print("-"*65)

output_path = os.path.join(BASE_DIR, "models/all_methods_evaluation.json")
with open(output_path, 'w') as f:
    json.dump({
        'test_size': len(test_data),
        'methods': {m: {'name': n, 'recall@5': float(stats.get(f'{m}_r5', 0)),
                        'recall@10': float(stats.get(f'{m}_r10', 0)),
                        'recall@20': float(stats.get(f'{m}_r20', 0))}
                   for n, m in methods}
    }, f, indent=2)

print(f"\n[OK] Saved to: {output_path}")
print("="*80)