# ==========================================
# File: 01_setup_rag_system.py
# Description: Download embedding model and build FAISS index (Batch Loading)
# ==========================================

import os
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import pickle
from tqdm import tqdm
import subprocess
import gc

# ==========================================
# Configuration
# ==========================================

BASE_DIR = "/autodl-fs/data/RAG_ML"
MODEL_DIR = os.path.join(BASE_DIR, "model")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
INDEX_DIR = os.path.join(BASE_DIR, "faiss_index")

PAPERS_CSV = os.path.join(DATASET_DIR, "ML-Arxiv-Papers.csv")
EMBEDDINGS_CSV = os.path.join(DATASET_DIR, "Abstract-Embeds.csv")

EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-MiniLM-L6-v2"

BATCH_SIZE = 10000

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(INDEX_DIR, exist_ok=True)

# ==========================================
# Enable AutoDL Network Acceleration
# ==========================================

print("=" * 60)
print("Enabling AutoDL network acceleration...")
print("=" * 60)

result = subprocess.run(
    'bash -c "source /etc/network_turbo && env | grep proxy"',
    shell=True,
    capture_output=True,
    text=True
)

for line in result.stdout.splitlines():
    if '=' in line:
        var, value = line.split('=', 1)
        os.environ[var] = value
        print(f"Set {var}")

print("Network acceleration enabled")

# ==========================================
# Step 1: Download Embedding Model
# ==========================================

print("\n" + "=" * 60)
print("Step 1: Downloading embedding model...")
print("=" * 60)

model = SentenceTransformer(EMBEDDING_MODEL_NAME, cache_folder=MODEL_DIR)
print(f"Model downloaded to: {MODEL_DIR}")
print(f"Model dimension: {model.get_sentence_embedding_dimension()}")

# Disable network acceleration after download
os.environ.pop('http_proxy', None)
os.environ.pop('https_proxy', None)
print("Network acceleration disabled")

# ==========================================
# Step 2: Load Papers Data in Batches
# ==========================================

print("\n" + "=" * 60)
print("Step 2: Loading papers data in batches...")
print("=" * 60)

papers_chunks = []
for chunk in pd.read_csv(PAPERS_CSV, chunksize=BATCH_SIZE):
    papers_chunks.append(chunk)
    print(f"Loaded {len(papers_chunks) * BATCH_SIZE} papers...")

papers_df = pd.concat(papers_chunks, ignore_index=True)
del papers_chunks
gc.collect()

print(f"Total papers: {len(papers_df)}")
print(f"Columns: {papers_df.columns.tolist()}")

# ==========================================
# Step 3: Load Embeddings in Batches
# ==========================================

print("\n" + "=" * 60)
print("Step 3: Loading embeddings in batches...")
print("=" * 60)

embeddings_chunks = []
first_chunk = True

for chunk in pd.read_csv(EMBEDDINGS_CSV, chunksize=BATCH_SIZE):
    if first_chunk:
        embedding_cols = [col for col in chunk.columns if col.startswith('x')]
        print(f"Embedding columns: {len(embedding_cols)} dimensions")
        first_chunk = False
    
    chunk_embeddings = chunk[embedding_cols].values
    embeddings_chunks.append(chunk_embeddings)
    print(f"Loaded {len(embeddings_chunks) * BATCH_SIZE} embeddings...")

embeddings_matrix = np.vstack(embeddings_chunks)
del embeddings_chunks
gc.collect()

print(f"Embeddings matrix shape: {embeddings_matrix.shape}")

# ==========================================
# Step 4: Clean Data (Keep Alignment!)
# ==========================================

print("\n" + "=" * 60)
print("Step 4: Cleaning data while maintaining alignment...")
print("=" * 60)

valid_indices = []
min_length = min(len(papers_df), len(embeddings_matrix))

for idx in tqdm(range(min_length), desc="Finding valid papers"):
    paper = papers_df.iloc[idx]
    if pd.notna(paper['title']) and pd.notna(paper['abstract']):
        if len(str(paper['abstract'])) > 100:
            valid_indices.append(idx)

print(f"Valid indices found: {len(valid_indices)} out of {min_length}")

# Filter both datasets using the same valid indices
papers_df_clean = papers_df.iloc[valid_indices].reset_index(drop=True)
embeddings_matrix_clean = embeddings_matrix[valid_indices]

del papers_df
del embeddings_matrix
gc.collect()

print(f"After cleaning: {len(papers_df_clean)} papers with aligned embeddings")

# ==========================================
# Step 5: Build FAISS Index (CPU - Fast and Reliable)
# ==========================================

print("\n" + "=" * 60)
print("Step 5: Building FAISS index...")
print("=" * 60)

dimension = embeddings_matrix_clean.shape[1]
print(f"Dimension: {dimension}")

index = faiss.IndexFlatL2(dimension)
embeddings_float32 = embeddings_matrix_clean.astype('float32')

print(f"Adding {len(embeddings_float32)} vectors to index...")
index.add(embeddings_float32)

print(f"FAISS index built with {index.ntotal} vectors")

faiss_index_path = os.path.join(INDEX_DIR, "papers_faiss.index")
faiss.write_index(index, faiss_index_path)
print(f"FAISS index saved to: {faiss_index_path}")
# ==========================================
# Step 6: Save Papers Metadata
# ==========================================

print("\n" + "=" * 60)
print("Step 6: Saving papers metadata...")
print("=" * 60)

papers_metadata = []
for idx, row in tqdm(papers_df_clean.iterrows(), total=len(papers_df_clean), desc="Creating metadata"):
    papers_metadata.append({
        'id': f"arxiv_{idx}",
        'index': idx,
        'title': row['title'],
        'abstract': row['abstract']
    })

metadata_path = os.path.join(INDEX_DIR, "papers_metadata.pkl")
with open(metadata_path, 'wb') as f:
    pickle.dump(papers_metadata, f)

print(f"Metadata saved to: {metadata_path}")
print(f"Total papers in metadata: {len(papers_metadata)}")

print("\n" + "=" * 60)
print("Setup Complete!")
print("=" * 60)
print(f"FAISS index: {faiss_index_path}")
print(f"Metadata: {metadata_path}")
print(f"Embedding model: {MODEL_DIR}")
print(f"Total papers indexed: {len(papers_metadata)}")