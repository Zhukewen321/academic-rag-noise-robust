# ==========================================
# File: finetune_miniLM_detailed.py
# Description: Fine-tune MiniLM with detailed progress (FIXED)
# ==========================================

import os
import json
import pickle
import numpy as np
import faiss
import glob
import torch
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

# ==========================================
# Configuration
# ==========================================

BASE_DIR = "/autodl-fs/data/RAG_ML"
DATA_DIR = os.path.join(BASE_DIR, "sft_data_v3")
INDEX_DIR = os.path.join(BASE_DIR, "faiss_index")
MODEL_DIR = os.path.join(BASE_DIR, "model")
OUTPUT_DIR = os.path.join(BASE_DIR, "models/miniLM-finetuned")

os.makedirs(OUTPUT_DIR, exist_ok=True)

BATCH_SIZE = 32
EPOCHS = 3
WARMUP_STEPS = 500

# ==========================================
# Load Local Model
# ==========================================

print("="*80)
print("FINE-TUNING MiniLM WITH DETAILED PROGRESS")
print("="*80)

print("\nStep 1: Loading local embedding model...")

local_model_base = os.path.join(
    MODEL_DIR,
    "models--sentence-transformers--paraphrase-MiniLM-L6-v2",
    "snapshots"
)

snapshot_dirs = glob.glob(os.path.join(local_model_base, "*"))
if not snapshot_dirs:
    raise FileNotFoundError(f"No model found in {local_model_base}")

local_model_path = snapshot_dirs[0]
print(f"Local model path: {local_model_path}")

model = SentenceTransformer(local_model_path)
print(f"[OK] Model loaded")
print(f"     Dimension: {model.get_sentence_embedding_dimension()}")
print(f"     Max length: {model.max_seq_length}")

# ==========================================
# Load Data
# ==========================================

print("\n" + "="*80)
print("Step 2: Loading train/test datasets...")
print("="*80)

with open(f"{DATA_DIR}/train_retrieval.json", 'r') as f:
    train_split = json.load(f)
    train_data = train_split['samples']

with open(f"{DATA_DIR}/test_retrieval.json", 'r') as f:
    test_split = json.load(f)
    test_data = test_split['samples']

print(f"[OK] Train: {len(train_data)} samples from {train_split['num_topics']} topics")
print(f"[OK] Test:  {len(test_data)} samples from {test_split['num_topics']} topics")

# ==========================================
# Build Training Examples
# ==========================================

print("\n" + "="*80)
print("Step 3: Building training examples with hard negatives...")
print("="*80)

train_examples = []

for sample in tqdm(train_data, desc="Mining hard negatives"):
    question = sample['input']['question']
    gt_ids = set(sample['ground_truth']['ground_truth_paper_ids'])
    rag_results = sample['input']['rag_results']
    
    positives = [p for p in rag_results if p['id'] in gt_ids]
    hard_negatives = [p for p in rag_results[:20] if p['id'] not in gt_ids]
    random_negatives = [p for p in rag_results[50:70] if p['id'] not in gt_ids]
    
    for positive in positives:
        pos_text = f"{positive['title']} {positive['abstract']}"
        
        for hard_neg in hard_negatives[:3]:
            hn_text = f"{hard_neg['title']} {hard_neg['abstract']}"
            train_examples.append(InputExample(
                texts=[question, pos_text, hn_text]
            ))
        
        if random_negatives:
            rn_text = f"{random_negatives[0]['title']} {random_negatives[0]['abstract']}"
            train_examples.append(InputExample(
                texts=[question, pos_text, rn_text]
            ))

print(f"[OK] Total training examples: {len(train_examples)}")

# ==========================================
# Fine-tune Model (Use Built-in fit with callbacks)
# ==========================================

print("\n" + "="*80)
print("Step 4: Fine-tuning model...")
print("="*80)

from sentence_transformers.evaluation import SequentialEvaluator

train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=BATCH_SIZE)
train_loss = losses.MultipleNegativesRankingLoss(model)

steps_per_epoch = len(train_dataloader)
total_steps = steps_per_epoch * EPOCHS

print(f"""
Training Configuration:
  Model: paraphrase-MiniLM-L6-v2
  Examples: {len(train_examples)}
  Batch Size: {BATCH_SIZE}
  Epochs: {EPOCHS}
  Steps per Epoch: {steps_per_epoch}
  Total Steps: {total_steps}
  Warmup Steps: {WARMUP_STEPS}
  
Expected time: 30-40 minutes
""")

print("Training started (using built-in trainer with progress bars)...")
print("-"*80)

# Use the built-in fit method which handles everything correctly
model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    epochs=EPOCHS,
    warmup_steps=WARMUP_STEPS,
    output_path=OUTPUT_DIR,
    show_progress_bar=True,
    save_best_model=True
)

print("\n" + "="*80)
print("[OK] Training completed")
print(f"[OK] Model saved to: {OUTPUT_DIR}")
print("="*80)

# ==========================================
# Rebuild FAISS Index
# ==========================================

print("\n" + "="*80)
print("Step 5: Rebuilding FAISS index with fine-tuned model...")
print("="*80)

with open(os.path.join(INDEX_DIR, "papers_metadata.pkl"), 'rb') as f:
    papers = pickle.load(f)

print(f"Total papers: {len(papers)}")

finetuned_model = SentenceTransformer(OUTPUT_DIR)

print("Re-encoding all papers...")
embeddings = []

for paper in tqdm(papers, desc="Encoding papers"):
    text = f"{paper['title']} {paper['abstract']}"
    embedding = finetuned_model.encode(text, show_progress_bar=False)
    embeddings.append(embedding)

embeddings_array = np.array(embeddings).astype('float32')

print("Building FAISS index...")
index = faiss.IndexFlatIP(384)
index.add(embeddings_array)

new_index_path = os.path.join(INDEX_DIR, "papers_faiss_miniLM_finetuned.index")
faiss.write_index(index, new_index_path)

print(f"[OK] FAISS index saved to: {new_index_path}")

# ==========================================
# Evaluate on Test Set
# ==========================================

print("\n" + "="*80)
print("Step 6: Evaluating on test set...")
print("="*80)

original_model = SentenceTransformer(local_model_path)
original_index = faiss.read_index(os.path.join(INDEX_DIR, "papers_faiss.index"))

def evaluate_recall(model, index, samples, desc="Evaluating"):
    recalls_at_5 = []
    recalls_at_10 = []
    recalls_at_20 = []
    
    for sample in tqdm(samples, desc=desc):
        question = sample['input']['question']
        gt_ids = set(sample['ground_truth']['ground_truth_paper_ids'])
        
        if not gt_ids:
            continue
        
        query_emb = model.encode([question])
        _, indices = index.search(query_emb, 20)
        
        retrieved_ids = [papers[i]['id'] for i in indices[0]]
        
        recall_5 = len(set(retrieved_ids[:5]) & gt_ids) / len(gt_ids)
        recall_10 = len(set(retrieved_ids[:10]) & gt_ids) / len(gt_ids)
        recall_20 = len(set(retrieved_ids[:20]) & gt_ids) / len(gt_ids)
        
        recalls_at_5.append(recall_5)
        recalls_at_10.append(recall_10)
        recalls_at_20.append(recall_20)
    
    return {
        'recall@5': np.mean(recalls_at_5),
        'recall@10': np.mean(recalls_at_10),
        'recall@20': np.mean(recalls_at_20)
    }

print("\nEvaluating original model...")
original_results = evaluate_recall(original_model, original_index, test_data, "Original model")

print("\nEvaluating fine-tuned model...")
finetuned_results = evaluate_recall(finetuned_model, index, test_data, "Fine-tuned model")

# ==========================================
# Print Results
# ==========================================

print("\n" + "="*80)
print("FINAL TEST SET RESULTS")
print("="*80)

print(f"\nTest Set: {len(test_data)} samples from {test_split['num_topics']} unseen topics\n")

print(f"{'Metric':<15} {'Original':<12} {'Fine-tuned':<12} {'Improvement'}")
print("-"*60)

for k in [5, 10, 20]:
    metric = f'recall@{k}'
    orig = original_results[metric]
    ft = finetuned_results[metric]
    imp = (ft - orig) / orig * 100
    
    print(f"{metric:<15} {orig:<12.3f} {ft:<12.3f} +{imp:>6.1f}%")

print("-"*60)

results_summary = {
    'test_size': len(test_data),
    'test_topics': test_split['num_topics'],
    'training_examples': len(train_examples),
    'epochs': EPOCHS,
    'original': original_results,
    'finetuned': finetuned_results,
    'improvement': {
        f'recall@{k}': float((finetuned_results[f'recall@{k}'] - original_results[f'recall@{k}']) / original_results[f'recall@{k}'] * 100)
        for k in [5, 10, 20]
    }
}

with open(f"{OUTPUT_DIR}/test_results.json", 'w') as f:
    json.dump(results_summary, f, indent=2)

print(f"\n[OK] Results saved to: {OUTPUT_DIR}/test_results.json")
print("="*80)
print("\nNext step: python train_cross_encoder_simple.py")