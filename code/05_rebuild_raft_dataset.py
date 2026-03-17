# ==========================================
# File: 04_rebuild_raft_with_more_noise_v2.py
# Description: Build RAFT datasets with controlled noise based on Ground Truth
# ==========================================

import os
import json
import random
import numpy as np
from tqdm import tqdm
from collections import defaultdict

# ==========================================
# Configuration
# ==========================================

BASE_DIR = "/autodl-fs/data/RAG_ML"
SFT_DATA_DIR = os.path.join(BASE_DIR, "sft_data_v3")
OUTPUT_DIR = os.path.join(BASE_DIR, "sft_data_v3", "RAFT_data")

os.makedirs(OUTPUT_DIR, exist_ok=True)

CLEAN_NUM_PAPERS = 5
LIGHT_NUM_DISTRACTORS = 10
HEAVY_SEMANTIC_DISTRACTORS = 10
HEAVY_RANDOM_DISTRACTORS = 10

random.seed(42)
np.random.seed(42)

# ==========================================
# Load SFT Data
# ==========================================

print("=" * 80)
print("LOADING SFT DATA")
print("=" * 80)

sft_data_path = os.path.join(SFT_DATA_DIR, "sft_data_final.json")
with open(sft_data_path, 'r', encoding='utf-8') as f:
    sft_samples = json.load(f)

print(f"Loaded {len(sft_samples)} samples")

# ==========================================
# Helper Functions
# ==========================================

def extract_ground_truth_ids(sample):
    """Extract ground truth paper IDs from sample"""
    return sample['ground_truth']['relevant_paper_ids']

def get_all_rag_papers(sample):
    """Get all RAG papers from sample"""
    return sample['input']['rag_results']

def select_semantic_hard_negatives(question, all_papers, ground_truth_ids, num_select):
    """
    Select semantically similar but non-ground-truth papers
    
    Strategy: Papers ranked 11-30 are likely semantically similar but not GT
    """
    
    non_gt_papers = [p for p in all_papers if p['id'] not in ground_truth_ids]
    
    # Sort by similarity/rank
    sorted_papers = sorted(
        non_gt_papers, 
        key=lambda x: x.get('similarity', x.get('rank', 999)),
        reverse=True
    )
    
    # Select from rank 11-30 (semantic hard negatives)
    candidates = sorted_papers[10:30]
    
    if len(candidates) >= num_select:
        return random.sample(candidates, num_select)
    else:
        # If not enough, add more from further ranks
        additional = sorted_papers[30:50]
        return candidates + random.sample(
            additional, 
            min(num_select - len(candidates), len(additional))
        )

def select_random_negatives(all_papers, exclude_ids, num_select):
    """Select random papers (not in exclude list)"""
    
    candidates = [p for p in all_papers if p['id'] not in exclude_ids]
    
    if len(candidates) >= num_select:
        return random.sample(candidates, num_select)
    else:
        return candidates

def compute_noise_metadata(paper, ground_truth_ids, noise_type):
    """Add noise metadata to paper"""
    
    return {
        'id': paper['id'],
        'title': paper['title'],
        'abstract': paper['abstract'],
        'similarity': paper.get('similarity', 0),
        'rank': paper.get('rank', 999),
        'is_ground_truth': paper['id'] in ground_truth_ids,
        'noise_metadata': {
            'noise_type': noise_type if paper['id'] not in ground_truth_ids else None,
            'original_rank': paper.get('rank', 999)
        }
    }

# ==========================================
# Build RAFT Datasets
# ==========================================

def create_augmented_sample(original_sample, noise_level):
    """
    Create augmented sample with specified noise level
    
    Args:
        original_sample: Original SFT sample
        noise_level: 'clean', 'light', or 'heavy'
        
    Returns:
        Augmented sample
    """
    
    # Extract data
    question = original_sample['input']['question']
    ground_truth_ids = extract_ground_truth_ids(original_sample)
    all_rag_papers = get_all_rag_papers(original_sample)
    
    # Get ground truth papers
    gt_papers = [p for p in all_rag_papers if p['id'] in ground_truth_ids]
    
    # Limit to top 5 GT papers
    gt_papers = gt_papers[:CLEAN_NUM_PAPERS]
    
    # Build RAG results based on noise level
    if noise_level == 'clean':
        # Only ground truth papers
        rag_results = [
            compute_noise_metadata(p, ground_truth_ids, None)
            for p in gt_papers
        ]
        num_semantic = 0
        num_random = 0
    
    elif noise_level == 'light':
        # GT + semantic hard negatives
        semantic_negatives = select_semantic_hard_negatives(
            question, all_rag_papers, ground_truth_ids, LIGHT_NUM_DISTRACTORS
        )
        
        rag_results = [
            compute_noise_metadata(p, ground_truth_ids, None)
            for p in gt_papers
        ] + [
            compute_noise_metadata(p, ground_truth_ids, 'semantic_hard_negative')
            for p in semantic_negatives
        ]
        
        num_semantic = len(semantic_negatives)
        num_random = 0
    
    elif noise_level == 'heavy':
        # GT + semantic negatives + random negatives
        semantic_negatives = select_semantic_hard_negatives(
            question, all_rag_papers, ground_truth_ids, HEAVY_SEMANTIC_DISTRACTORS
        )
        
        exclude_ids = set(ground_truth_ids + [p['id'] for p in semantic_negatives])
        random_negatives = select_random_negatives(
            all_rag_papers, exclude_ids, HEAVY_RANDOM_DISTRACTORS
        )
        
        rag_results = [
            compute_noise_metadata(p, ground_truth_ids, None)
            for p in gt_papers
        ] + [
            compute_noise_metadata(p, ground_truth_ids, 'semantic_hard_negative')
            for p in semantic_negatives
        ] + [
            compute_noise_metadata(p, ground_truth_ids, 'random')
            for p in random_negatives
        ]
        
        num_semantic = len(semantic_negatives)
        num_random = len(random_negatives)
    
    else:
        raise ValueError(f"Unknown noise level: {noise_level}")
    
    # Shuffle results
    random.shuffle(rag_results)
    
    # Create augmented sample
    augmented = {
        'input': {
            'question': question,
            'rag_results': rag_results
        },
        'output': original_sample['output'].copy(),
        'metadata': original_sample['metadata'].copy(),
        'ground_truth': original_sample['ground_truth'].copy()
    }
    
    # Update metadata
    augmented['metadata']['noise_level'] = noise_level
    augmented['metadata']['num_ground_truth'] = len(gt_papers)
    augmented['metadata']['num_semantic_noise'] = num_semantic
    augmented['metadata']['num_random_noise'] = num_random
    augmented['metadata']['total_papers'] = len(rag_results)
    
    # Update ground truth labels
    augmented['ground_truth']['relevance_labels'] = {
        p['id']: p['is_ground_truth']
        for p in rag_results
    }
    
    return augmented

# ==========================================
# Main Processing
# ==========================================

print("\n" + "=" * 80)
print("BUILDING RAFT DATASETS")
print("=" * 80)

print("\nConfiguration:")
print(f"  Clean: {CLEAN_NUM_PAPERS} papers (0% noise)")
print(f"  Light: {CLEAN_NUM_PAPERS} GT + {LIGHT_NUM_DISTRACTORS} semantic = {CLEAN_NUM_PAPERS + LIGHT_NUM_DISTRACTORS} papers")
print(f"  Heavy: {CLEAN_NUM_PAPERS} GT + {HEAVY_SEMANTIC_DISTRACTORS} semantic + {HEAVY_RANDOM_DISTRACTORS} random = {CLEAN_NUM_PAPERS + HEAVY_SEMANTIC_DISTRACTORS + HEAVY_RANDOM_DISTRACTORS} papers")

# Split data
random.shuffle(sft_samples)

train_ratio = 0.8
val_ratio = 0.1
test_ratio = 0.1

n_train = int(len(sft_samples) * train_ratio)
n_val = int(len(sft_samples) * val_ratio)

train_samples = sft_samples[:n_train]
val_samples = sft_samples[n_train:n_train + n_val]
test_samples = sft_samples[n_train + n_val:]

print(f"\nDataset split:")
print(f"  Train: {len(train_samples)} samples")
print(f"  Val: {len(val_samples)} samples")
print(f"  Test: {len(test_samples)} samples")

# ==========================================
# Create Baseline Training Set (Clean only)
# ==========================================

print("\n[1/5] Creating baseline training set...")
baseline_train = []

for sample in tqdm(train_samples, desc="Baseline train"):
    augmented = create_augmented_sample(sample, 'clean')
    baseline_train.append(augmented)

baseline_output = os.path.join(OUTPUT_DIR, "train_baseline_clean.json")
with open(baseline_output, 'w', encoding='utf-8') as f:
    json.dump(baseline_train, f, indent=2, ensure_ascii=False)

print(f"   Saved {len(baseline_train)} samples to {baseline_output}")

# ==========================================
# Create RAFT Training Set (3x augmentation)
# ==========================================

print("\n[2/5] Creating RAFT training set...")
raft_train = []

for sample in tqdm(train_samples, desc="RAFT train"):
    # Create 3 versions: clean, light, heavy
    for noise_level in ['clean', 'light', 'heavy']:
        augmented = create_augmented_sample(sample, noise_level)
        raft_train.append(augmented)

# Shuffle
random.shuffle(raft_train)

raft_output = os.path.join(OUTPUT_DIR, "train_raft_augmented.json")
with open(raft_output, 'w', encoding='utf-8') as f:
    json.dump(raft_train, f, indent=2, ensure_ascii=False)

print(f"   Saved {len(raft_train)} samples to {raft_output}")

# ==========================================
# Create Validation Set (Clean only)
# ==========================================

print("\n[3/5] Creating validation set...")
val_clean = []

for sample in tqdm(val_samples, desc="Validation"):
    augmented = create_augmented_sample(sample, 'clean')
    val_clean.append(augmented)

val_output = os.path.join(OUTPUT_DIR, "val_clean.json")
with open(val_output, 'w', encoding='utf-8') as f:
    json.dump(val_clean, f, indent=2, ensure_ascii=False)

print(f"   Saved {len(val_clean)} samples to {val_output}")

# ==========================================
# Create Test Sets (3 versions)
# ==========================================

print("\n[4/5] Creating test sets...")

test_clean = []
test_light = []
test_heavy = []

for sample in tqdm(test_samples, desc="Test sets"):
    test_clean.append(create_augmented_sample(sample, 'clean'))
    test_light.append(create_augmented_sample(sample, 'light'))
    test_heavy.append(create_augmented_sample(sample, 'heavy'))

# Save test sets
test_clean_output = os.path.join(OUTPUT_DIR, "test_clean.json")
test_light_output = os.path.join(OUTPUT_DIR, "test_light_noise.json")
test_heavy_output = os.path.join(OUTPUT_DIR, "test_heavy_noise.json")

with open(test_clean_output, 'w', encoding='utf-8') as f:
    json.dump(test_clean, f, indent=2, ensure_ascii=False)

with open(test_light_output, 'w', encoding='utf-8') as f:
    json.dump(test_light, f, indent=2, ensure_ascii=False)

with open(test_heavy_output, 'w', encoding='utf-8') as f:
    json.dump(test_heavy, f, indent=2, ensure_ascii=False)

print(f"   Test clean: {len(test_clean)} samples -> {test_clean_output}")
print(f"   Test light: {len(test_light)} samples -> {test_light_output}")
print(f"   Test heavy: {len(test_heavy)} samples -> {test_heavy_output}")

# ==========================================
# Compute Statistics
# ==========================================

print("\n[5/5] Computing statistics...")

def compute_noise_stats(dataset):
    """Compute noise statistics for a dataset"""
    
    stats = {
        'total_samples': len(dataset),
        'avg_total_papers': 0,
        'avg_gt_papers': 0,
        'avg_semantic_noise': 0,
        'avg_random_noise': 0,
        'noise_ratio': 0
    }
    
    if len(dataset) == 0:
        return stats
    
    total_papers = []
    gt_papers = []
    semantic_noise = []
    random_noise = []
    
    for sample in dataset:
        total_papers.append(sample['metadata']['total_papers'])
        gt_papers.append(sample['metadata']['num_ground_truth'])
        semantic_noise.append(sample['metadata']['num_semantic_noise'])
        random_noise.append(sample['metadata']['num_random_noise'])
    
    stats['avg_total_papers'] = np.mean(total_papers)
    stats['avg_gt_papers'] = np.mean(gt_papers)
    stats['avg_semantic_noise'] = np.mean(semantic_noise)
    stats['avg_random_noise'] = np.mean(random_noise)
    
    total_noise = np.array(semantic_noise) + np.array(random_noise)
    noise_ratio = total_noise / np.array(total_papers)
    stats['noise_ratio'] = np.mean(noise_ratio)
    
    return stats

statistics = {
    'baseline_train': compute_noise_stats(baseline_train),
    'raft_train_by_noise': {
        'clean': compute_noise_stats([s for s in raft_train if s['metadata']['noise_level'] == 'clean']),
        'light': compute_noise_stats([s for s in raft_train if s['metadata']['noise_level'] == 'light']),
        'heavy': compute_noise_stats([s for s in raft_train if s['metadata']['noise_level'] == 'heavy'])
    },
    'val_clean': compute_noise_stats(val_clean),
    'test_clean': compute_noise_stats(test_clean),
    'test_light': compute_noise_stats(test_light),
    'test_heavy': compute_noise_stats(test_heavy)
}

stats_output = os.path.join(OUTPUT_DIR, "dataset_statistics.json")
with open(stats_output, 'w', encoding='utf-8') as f:
    json.dump(statistics, f, indent=2, ensure_ascii=False)

print(f"   Statistics saved to {stats_output}")

# ==========================================
# Summary
# ==========================================

print("\n" + "=" * 80)
print("RAFT DATA CONSTRUCTION COMPLETE")
print("=" * 80)

print("\nDatasets created:")
print(f"  1. Baseline train (clean):     {len(baseline_train)} samples")
print(f"  2. RAFT train (augmented):     {len(raft_train)} samples")
print(f"  3. Validation (clean):         {len(val_clean)} samples")
print(f"  4. Test clean:                 {len(test_clean)} samples")
print(f"  5. Test light noise:           {len(test_light)} samples")
print(f"  6. Test heavy noise:           {len(test_heavy)} samples")

print("\nNoise statistics:")
for dataset_name, stats in statistics.items():
    if dataset_name != 'raft_train_by_noise':
        print(f"\n  {dataset_name}:")
        print(f"    Avg papers: {stats['avg_total_papers']:.1f}")
        print(f"    Avg GT: {stats['avg_gt_papers']:.1f}")
        print(f"    Noise ratio: {stats['noise_ratio']:.1%}")

print("\n" + "=" * 80)
print("Next step: Train models")
print("  - Baseline: python 05_train_baseline_sft.py")
print("  - RAFT: python 06_train_raft_adaptive.py")
print("=" * 80)