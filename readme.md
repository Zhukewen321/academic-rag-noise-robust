# RAG Retrieval System Optimization with RAFT Noise Robustness

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

End-to-end optimization of RAG retrieval systems on academic paper corpus (ML-Arxiv 118K papers), achieving **+52.5% Recall@10** improvement and **95%+ noise robustness**.

---

## 📊 Project Overview

### Core Achievements

| Component                 | Baseline | Optimized | Improvement |
| ------------------------- | -------- | --------- | ----------- |
| **Retrieval (Recall@10)** | 39.8%    | 60.7%     | **+52.5%**  |
| **Heavy Noise (80%) F1**  | 69.7%    | 93.0%     | **+23.3%**  |
| **False Positive Rate**   | 35.6%    | 8.2%      | **-77%**    |

### Two-Stage Pipeline

1. **Retrieval Optimization**: Multi-stage retrieval (Bi-Encoder + Cross-Encoder + Hybrid fusion)
2. **Noise Robustness**: RAFT training with adaptive loss weighting

---

## 🚀 Quick Start

### Prerequisites
```bash
# Required libraries
pip install torch transformers trl sentence-transformers faiss-cpu rank-bm25 langchain-openai
```

### Data Preparation
```
data/
├── raw_data/
│   ├── ML-Arxiv-Papers.csv      # 118K papers metadata
│   └── Abstract-Embeds.csv      # Pre-computed embeddings
└── outputs/                      # Generated data
```

### Run Pipeline
```bash
# Stage 1: Build FAISS index
python 01_download.py

# Stage 2: Seed topic retrieval
python 02_seed_topics_retrieval.py

# Stage 3: Multi-agent data generation (6 stages)
python 03_topic_expansion_and_questions.py

# Stage 4: Add relevance scores
python 04_add_relevance_scores.py

# Stage 5: Build RAFT dataset
python 05_rebuild_raft_dataset.py

# Stage 6: Split by topic
python 06_split_dataset_by_topic.py

# Stage 7: Fine-tune Bi-Encoder
python 07_finetune_biencoder.py

# Stage 8: Train Cross-Encoder
python 08_train_cross_encoder.py

# Stage 9: Evaluate retrieval
python 09_evaluate_retrieval.py

# Stage 10: Train RAFT model
python 10_train_raft_adaptive.py

# Stage 11: Evaluate RAFT
python 11_evaluate_raft_models.py
```

---

## 📁 Project Structure
```
code/
├── 01_download.py                          # Download models & build FAISS
├── 02_seed_topics_retrieval.py             # Multi-channel retrieval (Dense/BM25/Hybrid)
├── 03_topic_expansion_and_questions.py     # 6-stage data generation (35→210 topics, 6.3K questions)
├── 04_add_relevance_scores.py              # GPT-4o-mini relevance scoring
├── 05_rebuild_raft_dataset.py              # RAFT data (Clean/Light/Heavy noise)
├── 06_split_dataset_by_topic.py            # Train/test split (zero topic overlap)
├── 07_finetune_biencoder.py                # Bi-Encoder fine-tuning (45K triplets)
├── 08_train_cross_encoder.py               # Cross-Encoder training (260K pairs)
├── 09_evaluate_retrieval.py                # 9-method comparison
├── 10_train_raft_adaptive.py               # RAFT with adaptive loss
├── 11_evaluate_raft_models.py              # Comprehensive evaluation
└── utils/
    ├── dense_retriever.py
    ├── bm25_retriever.py
    ├── hybrid_retriever.py
    └── query_expander.py
```

---

## 🔬 Technical Details

### 1. Multi-Agent Data Generation

**6-Stage Pipeline** (35 seed topics → 6,298 samples):
```
Stage 1: Topic Expansion        (35 → 210 sub-topics)
Stage 2: Sub-topic Retrieval    (210 × Top-120 candidates)
Stage 3: Question Generation    (6,300 questions, 5 types)
Stage 4: Ground Truth Labeling  (GPT-4o, 6,298 valid)
Stage 5: Retrieval Evaluation   (Dense/BM25/Hybrid)
Stage 6: RAG Construction       (Top-100 per question)
Stage 7: SFT Sample Generation  (ReAct format)
```

**Parallelization**: 50 concurrent GPT-4o workers, 13min completion time

---

### 2. Retrieval Optimization

**Bi-Encoder Fine-tuning**:
- Model: `paraphrase-MiniLM-L6-v2` (6 layers, 384-dim)
- Data: 45,564 triplets (query, positive, hard_negative)
- Loss: MultipleNegativesRankingLoss (in-batch negatives)
- Result: Recall@10 **39.8% → 50.1%** (+25.9%)

**Cross-Encoder Training**:
- Model: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Data: 260,900 pairs (query, passage, label)
- Loss: Binary Cross-Entropy
- Result: Recall@10 **50.1% → 60.7%** (+21.2%)

**9-Method Comparison**:

| Method                  | Recall@10 | Improvement  |
| ----------------------- | --------- | ------------ |
| Dense (Original)        | 39.8%     | Baseline     |
| Dense (Fine-tuned)      | 50.1%     | +25.9%       |
| BM25                    | 42.1%     | +5.8%        |
| Hybrid FT               | 53.1%     | +33.4%       |
| **Dense FT + Reranker** | **60.7%** | **+52.5%** ✓ |

---

### 3. RAFT Noise Robustness

**Dataset Construction** (18,900 samples):
- **Clean** (0% noise): 5 GT papers
- **Light** (67% noise): 5 GT + 10 semantic distractors
- **Heavy** (80% noise): 5 GT + 10 semantic + 10 random

**Adaptive Loss Weighting**:
```python
weight = base_weight × (1 + α × sim) × (1 + β × noise_ratio)

# Parameters
base_weight: Clean=1.0, Light=1.5, Heavy=2.0
α = 0.5  # Similarity penalty
β = 0.3  # Count penalty
```

**Results**:

| Test Set    | Baseline F1 | RAFT F1   | FPR ↓    |
| ----------- | ----------- | --------- | -------- |
| Clean (0%)  | 98.2%       | 98.7%     | -28%     |
| Light (67%) | 84.3%       | 91.5%     | -50%     |
| Heavy (80%) | **69.7%**   | **93.0%** | **-77%** |

---

## 📈 Key Innovations

1. **Two-Stage Retrieval**
   - Bi-Encoder (fast): 118K → 100 papers (~50ms)
   - Cross-Encoder (accurate): 100 → 10 papers (~200ms)
   - Total latency: <300ms

2. **Zero Topic Overlap**
   - Train: 29 topics (5,218 samples)
   - Test: 6 unseen topics (1,000 samples)
   - Validates generalization, not memorization

3. **Dynamic Loss Weighting**
   - Noise-level base weights
   - Semantic similarity penalty (high-sim noise = harder)
   - Distractor count penalty

4. **Noise Mining Strategy**
   - Semantic distractors: Rank 11-30 (confusing but not GT)
   - Random distractors: Rank 50-150 (irrelevant)

---

## 📊 Data Statistics

### Dataset Overview

| Dataset               | Samples | Topics | Papers/Sample | Purpose          |
| --------------------- | ------- | ------ | ------------- | ---------------- |
| **SFT Final**         | 6,298   | 35     | 50            | Complete dataset |
| **Train (Retrieval)** | 5,218   | 29     | 50            | Bi/Cross-Encoder |
| **Test (Retrieval)**  | 1,000   | 6      | 50            | Evaluation       |
| **RAFT Train**        | 15,114  | -      | 5-25          | Noise robustness |

### Question Types
```
single_paper_analysis:  1,260 (20%)
comparison:             1,260 (20%)
survey:                 1,260 (20%)
method_analysis:        1,260 (20%)
future_trends:          1,258 (20%)
```

---

## 🛠️ Models & Resources

### Pre-trained Models

- **Bi-Encoder**: `sentence-transformers/paraphrase-MiniLM-L6-v2` (22.7M params)
- **Cross-Encoder**: `cross-encoder/ms-marco-MiniLM-L-6-v2` (22.7M params)
- **LLM**: `Qwen2.5-7B` (7.6B params)

### Hardware Requirements

- **Retrieval Training**: 1× RTX 6000 Ada (48GB)
- **RAFT Training**: 2× RTX 6000 Ada (96GB total)
- **DeepSpeed**: Zero-3 optimization

### API Keys Required

- OpenAI API (for data generation): GPT-4o, GPT-4o-mini



---

## 🙏 Acknowledgments

- **ML-Arxiv Dataset**: 118K machine learning papers
- **Sentence-Transformers**: Bi-Encoder & Cross-Encoder models
- **Anthropic Claude**: Multi-agent data generation
- **Qwen Team**: Base LLM for RAFT training

---

## 📧 Contact

For questions or collaborations, please open an issue or contact [your-email@example.com]

---

**⭐ Star this repo if you find it helpful!**