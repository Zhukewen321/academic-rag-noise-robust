# ==========================================
# File: train_cross_encoder_quick.py
# Description: Quick retrain with proper saving
# ==========================================

import os
import json
import numpy as np
from tqdm import tqdm
from sentence_transformers import CrossEncoder, InputExample
from torch.utils.data import DataLoader

os.environ['WANDB_DISABLED'] = 'true'
os.environ['WANDB_MODE'] = 'disabled'

BASE_DIR = "/autodl-fs/data/RAG_ML"
DATA_DIR = os.path.join(BASE_DIR, "sft_data_v3")
MODEL_DIR = os.path.join(BASE_DIR, "model")
OUTPUT_DIR = os.path.join(BASE_DIR, "models/cross-encoder-reranker")

os.makedirs(OUTPUT_DIR, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 2

print("="*80)
print("RETRAINING CROSS-ENCODER (QUICK VERSION)")
print("="*80)

# Load model
local_model_path = os.path.join(MODEL_DIR, "cross-encoder-ms-marco-MiniLM-L-6-v2")
model = CrossEncoder(local_model_path, num_labels=1, max_length=512)
print(f"[OK] Model loaded from: {local_model_path}")

# Load data
with open(f"{DATA_DIR}/train_retrieval.json", 'r') as f:
    train_data = json.load(f)['samples']

with open(f"{DATA_DIR}/test_retrieval.json", 'r') as f:
    test_data = json.load(f)['samples']

print(f"[OK] Train: {len(train_data)}, Test: {len(test_data)}")

# Build training examples
train_examples = []
for sample in tqdm(train_data, desc="Building examples"):
    question = sample['input']['question']
    gt_ids = set(sample['ground_truth']['ground_truth_paper_ids'])
    rag_results = sample['input']['rag_results'][:50]
    
    for paper in rag_results:
        paper_text = f"{paper['title']} {paper['abstract']}"
        label = 1.0 if paper['id'] in gt_ids else 0.0
        train_examples.append(InputExample(texts=[question, paper_text], label=label))

print(f"[OK] {len(train_examples)} training examples")

# Train
train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=BATCH_SIZE)

print("\nTraining for 2 epochs...")
model.fit(
    train_dataloader=train_dataloader,
    epochs=EPOCHS,
    warmup_steps=1000,
    show_progress_bar=True
    # NO save_best_model parameter!
)

print("\n[*] Training complete, saving model manually...")
model.save(OUTPUT_DIR)
print(f"[OK] Model saved to: {OUTPUT_DIR}")

# Verify saved files
import os
files = os.listdir(OUTPUT_DIR)
print(f"\nSaved files ({len(files)}):")
for f in sorted(files):
    size = os.path.getsize(os.path.join(OUTPUT_DIR, f))
    print(f"  {f:<30} {size:>12,} bytes")

# Quick test - reload model
print("\n[*] Verifying model can be reloaded...")
test_model = CrossEncoder(OUTPUT_DIR)
print("[OK] Model reloaded successfully!")

# Evaluate
print("\nEvaluating on test set...")
recalls_without, recalls_with = [], []

for sample in tqdm(test_data, desc="Testing"):
    question = sample['input']['question']
    gt_ids = set(sample['ground_truth']['ground_truth_paper_ids'])
    rag_results = sample['input']['rag_results'][:50]
    
    if not gt_ids:
        continue
    
    # Without reranking
    top10_without = rag_results[:10]
    recall_without = len(set([p['id'] for p in top10_without]) & gt_ids) / len(gt_ids)
    recalls_without.append(recall_without)
    
    # With reranking
    pairs = [[question, f"{p['title']} {p['abstract']}"] for p in rag_results]
    scores = test_model.predict(pairs, show_progress_bar=False)
    ranked = sorted(zip(rag_results, scores), key=lambda x: x[1], reverse=True)
    top10_with = [p for p, s in ranked[:10]]
    recall_with = len(set([p['id'] for p in top10_with]) & gt_ids) / len(gt_ids)
    recalls_with.append(recall_with)

# Results
recall_without = np.mean(recalls_without)
recall_with = np.mean(recalls_with)

print("\n" + "="*80)
print("RESULTS")
print("="*80)
print(f"""
Bi-Encoder only:       {recall_without:.3f}
+ Cross-Encoder:       {recall_with:.3f}
Improvement:           +{(recall_with-recall_without)/recall_without*100:.1f}%

vs Baseline (0.398):
  Bi-Encoder:          +{(recall_without-0.398)/0.398*100:.1f}%
  + Cross-Encoder:     +{(recall_with-0.398)/0.398*100:.1f}%
""")

# Save results
results = {
    'bi_encoder_only': float(recall_without),
    'bi_encoder_plus_reranker': float(recall_with),
    'improvement_percent': float((recall_with-recall_without)/recall_without*100),
    'total_improvement_percent': float((recall_with-0.398)/0.398*100)
}

with open(f"{OUTPUT_DIR}/test_results.json", 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n[OK] Results saved to: {OUTPUT_DIR}/test_results.json")
print("="*80)