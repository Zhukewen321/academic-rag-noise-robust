# ==========================================
# File: analyze_data_distribution.py
# ==========================================

import json
from collections import defaultdict

# Load data
with open('/autodl-fs/data/RAG_ML/sft_data_v3/sft_data_final.json', 'r') as f:
    data = json.load(f)

# Group by seed topic
topic_samples = defaultdict(list)

for idx, sample in enumerate(data):
    seed_topic = sample['metadata']['seed_topic']
    topic_samples[seed_topic].append(idx)

# Statistics
print("="*80)
print("DATA DISTRIBUTION BY TOPIC")
print("="*80)

total_topics = len(topic_samples)
total_samples = len(data)

print(f"\nTotal topics: {total_topics}")
print(f"Total samples: {total_samples}")
print(f"Average samples per topic: {total_samples/total_topics:.1f}")

print(f"\n{'Topic':<50} {'Samples'}")
print("-"*80)

sorted_topics = sorted(topic_samples.items(), key=lambda x: len(x[1]), reverse=True)

for topic, indices in sorted_topics:
    print(f"{topic[:48]:<50} {len(indices)}")

print("-"*80)