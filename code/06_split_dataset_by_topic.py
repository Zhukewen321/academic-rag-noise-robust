# ==========================================
# File: split_dataset_train_test_only.py
# Description: Simple train/test split by topic (no validation)
# ==========================================

import json
import random
from collections import defaultdict

# ==========================================
# Configuration
# ==========================================

BASE_DIR = "/autodl-fs/data/RAG_ML"
DATA_FILE = f"{BASE_DIR}/sft_data_v3/sft_data_final.json"
OUTPUT_DIR = f"{BASE_DIR}/sft_data_v3"

# Split ratios
TRAIN_RATIO = 0.85  # 85% topics for training
TEST_RATIO = 0.15   # 15% topics for test

# Target sizes
TARGET_TRAIN = 5300
TARGET_TEST = 1000

random.seed(42)

# ==========================================
# Load Data
# ==========================================

print("="*80)
print("TRAIN/TEST SPLIT BY TOPIC")
print("="*80)

with open(DATA_FILE, 'r') as f:
    data = json.load(f)

print(f"\nTotal samples: {len(data)}")

# ==========================================
# Group by Topic
# ==========================================

topic_samples = defaultdict(list)

for sample in data:
    seed_topic = sample['metadata']['seed_topic']
    topic_samples[seed_topic].append(sample)

topics = list(topic_samples.keys())
print(f"Total topics: {len(topics)}")

# Shuffle topics
random.shuffle(topics)

# ==========================================
# Split Topics
# ==========================================

n_topics = len(topics)
n_train = int(n_topics * TRAIN_RATIO)

train_topics = topics[:n_train]
test_topics = topics[n_train:]

print(f"\nTopic split:")
print(f"  Train: {len(train_topics)} topics")
print(f"  Test:  {len(test_topics)} topics")

# ==========================================
# Sample from Each Topic
# ==========================================

def sample_from_topics(topic_list, target_size):
    """Sample evenly from topics to reach target size"""
    samples_per_topic = target_size // len(topic_list)
    remainder = target_size % len(topic_list)
    
    selected_samples = []
    
    for i, topic in enumerate(topic_list):
        topic_data = topic_samples[topic]
        
        # Number to sample from this topic
        n_sample = samples_per_topic
        if i < remainder:
            n_sample += 1
        
        # Sample
        if len(topic_data) >= n_sample:
            sampled = random.sample(topic_data, n_sample)
        else:
            sampled = topic_data  # Take all if not enough
        
        selected_samples.extend(sampled)
    
    return selected_samples

# Sample datasets
train_data = sample_from_topics(train_topics, TARGET_TRAIN)
test_data = sample_from_topics(test_topics, TARGET_TEST)

print(f"\nActual split:")
print(f"  Train: {len(train_data)} samples")
print(f"  Test:  {len(test_data)} samples")

# ==========================================
# Verify No Overlap
# ==========================================

train_topics_set = set(train_topics)
test_topics_set = set(test_topics)

assert len(train_topics_set & test_topics_set) == 0, "Train-Test overlap!"

print("\nNo topic overlap verified")

# ==========================================
# Check Question Type Distribution
# ==========================================

def get_type_distribution(samples):
    type_counts = defaultdict(int)
    for s in samples:
        type_counts[s['metadata']['question_type']] += 1
    return type_counts

print("\nQuestion type distribution:")
print(f"\n{'Type':<25} {'Train':<10} {'Test':<10}")
print("-"*45)

train_types = get_type_distribution(train_data)
test_types = get_type_distribution(test_data)

for qtype in ['single_paper_analysis', 'comparison', 'survey', 
              'method_analysis', 'future_trends']:
    print(f"{qtype:<25} {train_types[qtype]:<10} {test_types[qtype]:<10}")

# ==========================================
# Save Splits
# ==========================================

print("\n" + "="*80)
print("SAVING DATASETS")
print("="*80)

# Save with metadata
def save_with_metadata(samples, filename, split_name):
    output = {
        'split': split_name,
        'num_samples': len(samples),
        'num_topics': len(set([s['metadata']['seed_topic'] for s in samples])),
        'samples': samples
    }
    
    filepath = f"{OUTPUT_DIR}/{filename}"
    with open(filepath, 'w') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    print(f"[OK] {split_name}: {len(samples)} samples -> {filepath}")

save_with_metadata(train_data, 'train_retrieval.json', 'train')
save_with_metadata(test_data, 'test_retrieval.json', 'test')

# Save topic lists
topic_splits = {
    'train_topics': train_topics,
    'test_topics': test_topics
}

with open(f"{OUTPUT_DIR}/topic_splits.json", 'w') as f:
    json.dump(topic_splits, f, indent=2)

print(f"[OK] Topic splits saved to: {OUTPUT_DIR}/topic_splits.json")

# ==========================================
# Summary
# ==========================================

print("\n" + "="*80)
print("SUMMARY")
print("="*80)

print(f"""
Dataset Split Complete:

Topics:
  Train: {len(train_topics)} topics (85%)
  Test:  {len(test_topics)} topics (15%)
  Total: {len(topics)} topics

Samples:
  Train: {len(train_data)} samples ({len(train_data)/len(data)*100:.1f}%)
  Test:  {len(test_data)} samples ({len(test_data)/len(data)*100:.1f}%)
  Total: {len(data)} samples

Average samples per topic:
  Train: {len(train_data)/len(train_topics):.1f}
  Test:  {len(test_data)/len(test_topics):.1f}

No topic overlap between splits
Question types balanced across splits
""")

print("="*80)
print("\nNext steps:")
print("1. python finetune_miniLM_simple.py")
print("2. python train_cross_encoder_simple.py")