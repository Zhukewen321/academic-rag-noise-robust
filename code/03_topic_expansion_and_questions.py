# ==========================================
# File: 03multi-agent_generate_sft_v2.py
# Description: Multi-agent SFT - PARALLEL + CHECKPOINT
# Version: v4.0 - Full parallelization with checkpoints
# ==========================================

import os
import sys
import json
import random
from tqdm import tqdm
from langchain_openai import ChatOpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

sys.path.append('/autodl-fs/data/RAG_ML/code2/utils')

from dense_retriever import DenseRetriever
from bm25_retriever import BM25Retriever
from query_expander import QueryExpander
from hybrid_retriever import HybridRetriever

import faiss
import pickle
import glob
from sentence_transformers import SentenceTransformer

# ==========================================
# Configuration
# ==========================================

BASE_DIR = "/autodl-fs/data/RAG_ML"
MODEL_DIR = os.path.join(BASE_DIR, "model")
INDEX_DIR = os.path.join(BASE_DIR, "faiss_index")
SEED_TOPICS_DIR = os.path.join(BASE_DIR, "seed_topics_v2")
OUTPUT_DIR = os.path.join(BASE_DIR, "sft_data_v3")
STAGES_DIR = os.path.join(OUTPUT_DIR, "stages")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(STAGES_DIR, exist_ok=True)

OPENAI_API_KEY = "sk-JIyqCKChYEdL4DBa8CzJ9RZTjnEqVezazqPDERZOfGEX7SyF"
OPENAI_BASE_URL = "https://api.qingyuntop.top/v1"

os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

QUESTION_TYPES = [
    'single_paper_analysis',
    'comparison',
    'survey',
    'method_analysis',
    'future_trends'
]

QUESTIONS_PER_TYPE = {
    'single_paper_analysis': 6,
    'comparison': 6,
    'survey': 6,
    'method_analysis': 6,
    'future_trends': 6
}

# Parallel workers
MAX_WORKERS_GPT4O = 50
MAX_WORKERS_GPT4O_MINI = 50
MAX_WORKERS_CLAUDE = 20

random.seed(42)

# Stage checkpoint files
STAGE1_FILE = os.path.join(STAGES_DIR, "stage1_topic_expansion.json")
STAGE2_FILE = os.path.join(STAGES_DIR, "stage2_retrieval.json")
STAGE3_FILE = os.path.join(STAGES_DIR, "stage3_questions.json")
STAGE4_FILE = os.path.join(STAGES_DIR, "stage4_ground_truth.json")
STAGE5_FILE = os.path.join(STAGES_DIR, "stage5_retrieval_eval.json")
STAGE6_FILE = os.path.join(STAGES_DIR, "stage6_rag_construction.json")
STAGE7_FILE = os.path.join(STAGES_DIR, "stage7_sft_samples.json")
FINAL_FILE = os.path.join(OUTPUT_DIR, "sft_data_final.json")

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
embedding_model = SentenceTransformer(snapshot_dirs[0])

print("\n2. Loading FAISS index...")
faiss_index = faiss.read_index(os.path.join(INDEX_DIR, "papers_faiss.index"))

print("\n3. Loading papers metadata...")
with open(os.path.join(INDEX_DIR, "papers_metadata.pkl"), 'rb') as f:
    papers_metadata = pickle.load(f)

print("\n4. Loading seed topics retrieval results...")
with open(os.path.join(SEED_TOPICS_DIR, "all_topics_all_methods.json"), 'r') as f:
    seed_topics_results = json.load(f)

seed_topics_list = list(seed_topics_results.keys())
print(f"   Loaded {len(seed_topics_list)} seed topics")

print("\n5. Building retrievers...")
dense_retriever = DenseRetriever(embedding_model, faiss_index, papers_metadata)
bm25_retriever = BM25Retriever.load(os.path.join(INDEX_DIR, "papers_bm25.pkl"))
query_expander = QueryExpander(OPENAI_API_KEY, OPENAI_BASE_URL)
hybrid_retriever = HybridRetriever(dense_retriever, bm25_retriever, query_expander)

print("\n" + "=" * 80)
print("RESOURCES LOADED")
print("=" * 80)

# ==========================================
# LLM Initialization
# ==========================================

print("\n6. Initializing LLMs...")

llm_gpt4o = ChatOpenAI(
    model="gpt-4o",
    temperature=0.7,
    base_url=OPENAI_BASE_URL,
    api_key=OPENAI_API_KEY,
    timeout=120
)

llm_gpt4o_mini = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.3,
    base_url=OPENAI_BASE_URL,
    api_key=OPENAI_API_KEY,
    timeout=60
)

print("   GPT-4o initialized")
print("   GPT-4o-mini initialized")


# ==========================================
# JSON Helper
# ==========================================

def clean_json_with_llm(dirty_text):
    """Use GPT-4o-mini to extract JSON"""
    prompt = f"Extract valid JSON from this text. Return ONLY JSON:\n\n{dirty_text}\n\nJSON:"
    try:
        response = llm_gpt4o_mini.invoke([{"role": "user", "content": prompt}])
        content = response.content.strip()
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        return content
    except:
        return dirty_text


def parse_json_safe(text):
    """Safely parse JSON with fallback"""
    try:
        return json.loads(text)
    except:
        pass

    cleaned = text.strip()
    if "```json" in cleaned:
        cleaned = cleaned.split("```json")[1].split("```")[0].strip()
    elif "```" in cleaned:
        cleaned = cleaned.split("```")[1].split("```")[0].strip()

    try:
        return json.loads(cleaned)
    except:
        pass

    try:
        fixed = clean_json_with_llm(text)
        return json.loads(fixed)
    except:
        return None


# ==========================================
# STAGE 1: TOPIC EXPANSION (PARALLEL)
# ==========================================

def expand_topic_single(seed_topic, candidate_papers):
    """Expand single seed topic"""

    paper_titles = [p['title'] for p in candidate_papers[:50]]
    paper_titles_text = "\n".join([f"{i + 1}. {t}" for i, t in enumerate(paper_titles)])

    system_msg = """Generate 6 specific sub-topics based on seed topic and papers.
CRITICAL: Respond ONLY with JSON: {"sub_topics": ["t1", "t2", "t3", "t4", "t5", "t6"]}"""

    user_msg = f"Seed Topic: {seed_topic}\n\nPapers:\n{paper_titles_text}\n\nGenerate 6 sub-topics:"

    for attempt in range(3):
        try:
            response = llm_gpt4o.invoke([
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg}
            ])

            result = parse_json_safe(response.content)

            if result and 'sub_topics' in result and len(result['sub_topics']) >= 6:
                return {
                    'seed_topic': seed_topic,
                    'sub_topics': result['sub_topics'][:6]
                }
        except:
            if attempt < 2:
                time.sleep(2 ** attempt)

    return None


def run_stage1_topic_expansion():
    """Stage 1: Parallel topic expansion"""

    # Check checkpoint
    if os.path.exists(STAGE1_FILE):
        print("\n[SKIP] Stage 1 already completed, loading from checkpoint...")
        with open(STAGE1_FILE, 'r') as f:
            return json.load(f)

    print("\n" + "=" * 80)
    print("STAGE 1: TOPIC EXPANSION (PARALLEL)")
    print("=" * 80)
    print(f"Processing {len(seed_topics_list)} seed topics")
    print(f"Workers: {MAX_WORKERS_GPT4O}")
    print("=" * 80)

    tasks = []
    for seed_topic in seed_topics_list:
        topic_data = seed_topics_results[seed_topic]
        candidate_papers = topic_data['hybrid'][:120]
        tasks.append((seed_topic, candidate_papers))

    results = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS_GPT4O) as executor:
        future_to_topic = {
            executor.submit(expand_topic_single, seed, papers): seed
            for seed, papers in tasks
        }

        for future in tqdm(as_completed(future_to_topic), total=len(tasks), desc="Stage 1"):
            try:
                result = future.result()
                if result:
                    results.append(result)
            except Exception as e:
                print(f"\nError: {e}")

    # Save checkpoint
    with open(STAGE1_FILE, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    total_sub_topics = sum(len(r['sub_topics']) for r in results)
    print(f"\nStage 1 Complete: {len(results)} seed topics → {total_sub_topics} sub-topics")
    print(f"Saved to: {STAGE1_FILE}")

    return results


# ==========================================
# STAGE 2: SUB-TOPIC RETRIEVAL (PARALLEL)
# ==========================================

def retrieve_subtopic_single(seed_topic, sub_topic):
    """Retrieve for single sub-topic"""

    try:
        results = hybrid_retriever.retrieve_all_methods(sub_topic, top_k=100)

        all_paper_ids = set()
        final_candidates = []

        for method in ['dense', 'bm25', 'hybrid', 'hybrid_expansion']:
            for paper in results[method]:
                if paper['id'] not in all_paper_ids:
                    all_paper_ids.add(paper['id'])
                    final_candidates.append(paper)

        return {
            'seed_topic': seed_topic,
            'sub_topic': sub_topic,
            'retrieval_results': results,
            'final_candidates': final_candidates[:120]
        }
    except:
        return None


def run_stage2_subtopic_retrieval(stage1_results):
    """Stage 2: Parallel retrieval"""

    # Check checkpoint
    if os.path.exists(STAGE2_FILE):
        print("\n[SKIP] Stage 2 already completed, loading from checkpoint...")
        with open(STAGE2_FILE, 'r') as f:
            return json.load(f)

    print("\n" + "=" * 80)
    print("STAGE 2: SUB-TOPIC RETRIEVAL (PARALLEL)")
    print("=" * 80)

    tasks = []
    for expansion in stage1_results:
        for sub_topic in expansion['sub_topics']:
            tasks.append((expansion['seed_topic'], sub_topic))

    print(f"Processing {len(tasks)} sub-topics")
    print(f"Workers: {MAX_WORKERS_GPT4O_MINI}")
    print("=" * 80)

    results = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS_GPT4O_MINI) as executor:
        future_to_task = {
            executor.submit(retrieve_subtopic_single, seed, sub): (seed, sub)
            for seed, sub in tasks
        }

        for future in tqdm(as_completed(future_to_task), total=len(tasks), desc="Stage 2"):
            try:
                result = future.result()
                if result:
                    results.append(result)
            except Exception as e:
                print(f"\nError: {e}")

    # Save checkpoint
    with open(STAGE2_FILE, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nStage 2 Complete: {len(results)} sub-topics processed")
    print(f"Saved to: {STAGE2_FILE}")

    return results


# ==========================================
# STAGE 3: QUESTION GENERATION (PARALLEL, 5 CALLS PER SUB-TOPIC)
# ==========================================

def generate_questions_for_type(sub_topic_data, question_type, num_questions):
    """Generate questions for ONE question type"""

    sub_topic = sub_topic_data['sub_topic']
    candidate_papers = sub_topic_data['final_candidates']

    papers_text = "\n\n".join([
        f"Paper {i + 1}:\nTitle: {p['title']}\nAbstract: {p['abstract'][:300]}..."
        for i, p in enumerate(candidate_papers[:30])
    ])

    type_desc = {
        'single_paper_analysis': 'Analyze 1 paper in depth',
        'comparison': 'Compare 2-3 papers',
        'survey': 'Synthesize 3-5 papers',
        'method_analysis': 'Analyze methods across 3-5 papers',
        'future_trends': 'Discuss future directions from 3-5 papers'
    }

    system_msg = f"""Generate {num_questions} {question_type} questions ({type_desc[question_type]}).
CRITICAL: Respond ONLY with JSON: {{"questions": ["q1", "q2", ...]}}"""

    user_msg = f"Sub-topic: {sub_topic}\n\nPapers:\n{papers_text}\n\nGenerate {num_questions} questions:"

    for attempt in range(3):
        try:
            response = llm_gpt4o.invoke([
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg}
            ])

            result = parse_json_safe(response.content)

            if result and 'questions' in result:
                questions = []
                for q in result['questions'][:num_questions]:
                    questions.append({
                        'seed_topic': sub_topic_data['seed_topic'],
                        'sub_topic': sub_topic,
                        'question': q,
                        'question_type': question_type,
                        'candidate_papers': candidate_papers,
                        'retrieval_results': sub_topic_data['retrieval_results']
                    })
                return questions
        except:
            if attempt < 2:
                time.sleep(2 ** attempt)

    return []


def run_stage3_question_generation(stage2_results):
    """Stage 3: Parallel question generation (5 calls per sub-topic)"""

    # Check checkpoint
    if os.path.exists(STAGE3_FILE):
        print("\n[SKIP] Stage 3 already completed, loading from checkpoint...")
        with open(STAGE3_FILE, 'r') as f:
            stage3_saved = json.load(f)

        # Reconstruct with full data
        questions_with_data = []
        for saved_q in stage3_saved:
            # Find corresponding stage2 data
            for s2_data in stage2_results:
                if s2_data['sub_topic'] == saved_q['sub_topic']:
                    questions_with_data.append({
                        **saved_q,
                        'candidate_papers': s2_data['final_candidates'],
                        'retrieval_results': s2_data['retrieval_results']
                    })
                    break

        return questions_with_data

    print("\n" + "=" * 80)
    print("STAGE 3: QUESTION GENERATION (PARALLEL)")
    print("=" * 80)

    # Create tasks: 210 sub-topics × 5 question types = 1050 tasks
    tasks = []
    for sub_topic_data in stage2_results:
        for qtype in QUESTION_TYPES:
            tasks.append((sub_topic_data, qtype, QUESTIONS_PER_TYPE[qtype]))

    print(f"Processing {len(stage2_results)} sub-topics")
    print(f"Total API calls: {len(tasks)} (5 types × {len(stage2_results)} sub-topics)")
    print(f"Workers: {MAX_WORKERS_GPT4O}")
    print("=" * 80)

    all_questions = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS_GPT4O) as executor:
        future_to_task = {
            executor.submit(generate_questions_for_type, data, qtype, num): (data, qtype)
            for data, qtype, num in tasks
        }

        for future in tqdm(as_completed(future_to_task), total=len(tasks), desc="Stage 3"):
            try:
                questions = future.result()
                all_questions.extend(questions)
            except Exception as e:
                print(f"\nError: {e}")

    # Save checkpoint (without large data)
    questions_to_save = [{
        'seed_topic': q['seed_topic'],
        'sub_topic': q['sub_topic'],
        'question': q['question'],
        'question_type': q['question_type']
    } for q in all_questions]

    with open(STAGE3_FILE, 'w') as f:
        json.dump(questions_to_save, f, indent=2, ensure_ascii=False)

    print(f"\nStage 3 Complete: {len(all_questions)} questions generated")
    print(f"Saved to: {STAGE3_FILE}")

    return all_questions


# ==========================================
# STAGE 4: GROUND TRUTH LABELING (PARALLEL)
# ==========================================

def label_ground_truth_single(question_data):
    """Label GT for single question"""

    question = question_data['question']
    question_type = question_data['question_type']
    candidate_papers = question_data['candidate_papers']

    papers_text = "\n\n".join([
        f"ID: {p['id']}\nTitle: {p['title']}\nAbstract: {p['abstract'][:350]}..."
        for p in candidate_papers
    ])

    constraints = {
        'single_paper_analysis': 'exactly 1',
        'comparison': '2-3',
        'survey': '3-5',
        'method_analysis': '3-5',
        'future_trends': '3-5'
    }

    system_msg = f"""Select {constraints[question_type]} most relevant papers from {len(candidate_papers)} candidates.
CRITICAL: Respond ONLY with JSON: {{"ground_truth_paper_ids": ["arxiv_123"], "reasoning": "why"}}"""

    user_msg = f"Question: {question}\n\nCandidates:\n{papers_text}\n\nSelect papers:"

    for attempt in range(3):
        try:
            response = llm_gpt4o.invoke([
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg}
            ])

            result = parse_json_safe(response.content)

            if result and 'ground_truth_paper_ids' in result:
                valid_ids = set([p['id'] for p in candidate_papers])
                filtered = [pid for pid in result['ground_truth_paper_ids'] if pid in valid_ids]

                if len(filtered) > 0:
                    return {
                        'ground_truth_paper_ids': filtered,
                        'reasoning': result.get('reasoning', ''),
                        'relevance_scores': result.get('relevance_scores', {})
                    }
        except:
            if attempt < 2:
                time.sleep(2 ** attempt)

    return {
        'ground_truth_paper_ids': [],
        'reasoning': '',
        'relevance_scores': {}
    }


def run_stage4_ground_truth_labeling(stage3_results):
    """Stage 4: Parallel GT labeling"""

    # Check checkpoint
    if os.path.exists(STAGE4_FILE):
        print("\n[SKIP] Stage 4 already completed, loading from checkpoint...")
        with open(STAGE4_FILE, 'r') as f:
            stage4_saved = json.load(f)

        # Reconstruct with full data
        questions_with_gt = []
        for saved_q in stage4_saved:
            for s3_q in stage3_results:
                if s3_q['question'] == saved_q['question']:
                    questions_with_gt.append({
                        **s3_q,
                        'ground_truth': saved_q['ground_truth']
                    })
                    break

        return questions_with_gt

    print("\n" + "=" * 80)
    print("STAGE 4: GROUND TRUTH LABELING (PARALLEL)")
    print("=" * 80)
    print(f"Processing {len(stage3_results)} questions")
    print(f"Workers: {MAX_WORKERS_GPT4O}")
    print("=" * 80)

    results = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS_GPT4O) as executor:
        future_to_idx = {
            executor.submit(label_ground_truth_single, q): idx
            for idx, q in enumerate(stage3_results)
        }

        for future in tqdm(as_completed(future_to_idx), total=len(stage3_results), desc="Stage 4"):
            idx = future_to_idx[future]
            try:
                gt_result = future.result()
                results.append((idx, gt_result))
            except:
                results.append((idx, {
                    'ground_truth_paper_ids': [],
                    'reasoning': '',
                    'relevance_scores': {}
                }))

    results.sort(key=lambda x: x[0])

    # Merge
    questions_with_gt = []
    for q, (_, gt) in zip(stage3_results, results):
        if len(gt['ground_truth_paper_ids']) > 0:
            questions_with_gt.append({
                **q,
                'ground_truth': gt
            })

    # Save checkpoint
    stage4_to_save = [{
        'seed_topic': q['seed_topic'],
        'sub_topic': q['sub_topic'],
        'question': q['question'],
        'question_type': q['question_type'],
        'ground_truth': q['ground_truth']
    } for q in questions_with_gt]

    with open(STAGE4_FILE, 'w') as f:
        json.dump(stage4_to_save, f, indent=2, ensure_ascii=False)

    print(f"\nStage 4 Complete: {len(questions_with_gt)} / {len(stage3_results)} with valid GT")
    print(f"Saved to: {STAGE4_FILE}")

    return questions_with_gt
























# ==========================================
# STAGE 5: RETRIEVAL EVALUATION
# ==========================================

def run_stage5_retrieval_evaluation(stage4_results):
    """Stage 5: Evaluate retrieval methods against GT"""
    
    # Check checkpoint
    if os.path.exists(STAGE5_FILE):
        print("\n[SKIP] Stage 5 already completed, loading from checkpoint...")
        with open(STAGE5_FILE, 'r') as f:
            return json.load(f)
    
    print("\n" + "=" * 80)
    print("STAGE 5: RETRIEVAL EVALUATION")
    print("=" * 80)
    print(f"Processing {len(stage4_results)} questions")
    print("=" * 80)
    
    all_evaluations = []
    
    for question_data in tqdm(stage4_results, desc="Stage 5"):
        
        question = question_data['question']
        gt_ids = question_data['ground_truth']['ground_truth_paper_ids']
        retrieval_results = question_data['retrieval_results']
        
        evaluation = {}
        
        for method in ['dense', 'bm25', 'hybrid', 'hybrid_expansion']:
            retrieved_papers = retrieval_results[method]
            retrieved_ids = [p['id'] for p in retrieved_papers]
            
            recalls = {}
            ranks = []
            
            for k in [5, 10, 20, 50]:
                top_k_ids = set(retrieved_ids[:k])
                gt_set = set(gt_ids)
                
                recall = len(top_k_ids & gt_set) / len(gt_set) if len(gt_set) > 0 else 0.0
                recalls[f'recall@{k}'] = recall
            
            for gt_id in gt_ids:
                rank = retrieved_ids.index(gt_id) + 1 if gt_id in retrieved_ids else 999
                ranks.append(rank)
            
            evaluation[method] = {
                'recalls': recalls,
                'ground_truth_ranks': ranks,
                'mean_rank': sum(ranks) / len(ranks) if ranks else 999
            }
        
        all_evaluations.append({
            'seed_topic': question_data['seed_topic'],
            'sub_topic': question_data['sub_topic'],
            'question': question,
            'question_type': question_data['question_type'],
            'retrieval_evaluation': evaluation
        })
    
    # Save checkpoint
    with open(STAGE5_FILE, 'w') as f:
        json.dump(all_evaluations, f, indent=2, ensure_ascii=False)
    
    print(f"\nStage 5 Complete: {len(all_evaluations)} evaluations")
    print(f"Saved to: {STAGE5_FILE}")
    
    return all_evaluations

# ==========================================
# STAGE 6: RAG RESULT CONSTRUCTION
# ==========================================

def run_stage6_rag_construction(stage4_results):
    """Stage 6: Construct RAG results for training"""
    
    # Check checkpoint
    if os.path.exists(STAGE6_FILE):
        print("\n[SKIP] Stage 6 already completed, loading from checkpoint...")
        with open(STAGE6_FILE, 'r') as f:
            return json.load(f)
    
    print("\n" + "=" * 80)
    print("STAGE 6: RAG RESULT CONSTRUCTION")
    print("=" * 80)
    print(f"Processing {len(stage4_results)} questions")
    print("=" * 80)
    
    all_rag_constructions = []
    
    for question_data in tqdm(stage4_results, desc="Stage 6"):
        
        question = question_data['question']
        gt_ids = set(question_data['ground_truth']['ground_truth_paper_ids'])
        retrieval_results = question_data['retrieval_results']
        
        # Use hybrid method results
        hybrid_papers = retrieval_results['hybrid'][:100]
        
        rag_results = []
        
        for paper in hybrid_papers:
            rag_results.append({
                'id': paper['id'],
                'title': paper['title'],
                'abstract': paper['abstract'],
                'similarity': paper.get('similarity', paper.get('hybrid_score', 0)),
                'is_ground_truth': paper['id'] in gt_ids,
                'rank': paper['rank']
            })
        
        # Ensure all GT papers are included
        included_ids = set([p['id'] for p in rag_results])
        for gt_id in gt_ids:
            if gt_id not in included_ids:
                # Find paper in candidate_papers
                for p in question_data['candidate_papers']:
                    if p['id'] == gt_id:
                        rag_results.insert(0, {
                            'id': p['id'],
                            'title': p['title'],
                            'abstract': p['abstract'],
                            'similarity': 1.0,
                            'is_ground_truth': True,
                            'rank': 0
                        })
                        break
        
        all_rag_constructions.append({
            'seed_topic': question_data['seed_topic'],
            'sub_topic': question_data['sub_topic'],
            'question': question,
            'question_type': question_data['question_type'],
            'rag_results': rag_results[:100]
        })
    
    # Save checkpoint
    with open(STAGE6_FILE, 'w') as f:
        json.dump(all_rag_constructions, f, indent=2, ensure_ascii=False)
    
    print(f"\nStage 6 Complete: {len(all_rag_constructions)} RAG results constructed")
    print(f"Saved to: {STAGE6_FILE}")
    
    return all_rag_constructions

# ==========================================
# STAGE 7: SFT SAMPLE GENERATION (PARALLEL)
# ==========================================

def generate_sft_sample_single(question_data, rag_results):
    """Generate SFT sample for one question"""
    
    question = question_data['question']
    question_type = question_data['question_type']
    
    rag_text = "\n\n".join([
        f"Paper {i+1}:\nID: {p['id']}\nTitle: {p['title']}\n"
        f"Abstract: {p['abstract'][:300]}..."
        for i, p in enumerate(rag_results[:20])
    ])
    
    system_msg = """Generate a structured analysis plan using these tools:
- get_paper_detail, extract_metrics, rag_search, compare_methods, gpt4_analyze

Respond ONLY with JSON:
{"thought": "reasoning", "tool_calls": [{"step": 1, "tool": "name", "params": {}, "reason": "why"}], "integration": "how to combine"}"""

    user_msg = f"""Question: {question}

Papers:
{rag_text}

Generate plan:"""

    for attempt in range(3):
        try:
            response = llm_gpt4o.invoke([
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg}
            ])
            
            result = parse_json_safe(response.content)
            
            if result:
                return {
                    'thought': result.get('thought', ''),
                    'tool_calls': result.get('tool_calls', []),
                    'integration': result.get('integration', '')
                }
        except:
            if attempt < 2:
                time.sleep(2 ** attempt)
    
    return {'thought': '', 'tool_calls': [], 'integration': ''}

def run_stage7_sft_generation(stage4_results, stage6_results):
    """Stage 7: Parallel SFT sample generation"""
    
    # Check checkpoint
    if os.path.exists(STAGE7_FILE):
        print("\n[SKIP] Stage 7 already completed, loading from checkpoint...")
        with open(STAGE7_FILE, 'r') as f:
            return json.load(f)
    
    print("\n" + "=" * 80)
    print("STAGE 7: SFT SAMPLE GENERATION (PARALLEL)")
    print("=" * 80)
    print(f"Processing {len(stage6_results)} questions")
    print(f"Workers: {MAX_WORKERS_GPT4O}")
    print("=" * 80)
    
    # Create tasks
    tasks = []
    for s4_data, s6_data in zip(stage4_results, stage6_results):
        tasks.append((s4_data, s6_data['rag_results']))
    
    results = []
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS_GPT4O) as executor:
        future_to_idx = {
            executor.submit(generate_sft_sample_single, q_data, rag): idx
            for idx, (q_data, rag) in enumerate(tasks)
        }
        
        for future in tqdm(as_completed(future_to_idx), total=len(tasks), desc="Stage 7"):
            idx = future_to_idx[future]
            try:
                sft_output = future.result()
                results.append((idx, sft_output))
            except:
                results.append((idx, {'thought': '', 'tool_calls': [], 'integration': ''}))
    
    results.sort(key=lambda x: x[0])
    
    # Save checkpoint
    sft_samples_minimal = []
    for (s4_data, s6_data), (_, sft_output) in zip(zip(stage4_results, stage6_results), results):
        sft_samples_minimal.append({
            'seed_topic': s4_data['seed_topic'],
            'sub_topic': s4_data['sub_topic'],
            'question': s4_data['question'],
            'question_type': s4_data['question_type'],
            'sft_output': sft_output
        })
    
    with open(STAGE7_FILE, 'w') as f:
        json.dump(sft_samples_minimal, f, indent=2, ensure_ascii=False)
    
    valid_count = sum(1 for _, sft in results if len(sft['tool_calls']) > 0)
    
    print(f"\nStage 7 Complete: {valid_count} / {len(results)} with valid tool calls")
    print(f"Saved to: {STAGE7_FILE}")
    
    return sft_samples_minimal

# ==========================================
# ASSEMBLE FINAL SFT DATA
# ==========================================

def assemble_final_sft_data(stage4_results, stage5_results, stage6_results, stage7_results):
    """Assemble complete SFT data"""
    
    print("\n" + "=" * 80)
    print("ASSEMBLING FINAL SFT DATA")
    print("=" * 80)
    
    final_samples = []
    
    for s4, s5, s6, s7 in zip(stage4_results, stage5_results, stage6_results, stage7_results):
        
        # Skip if no tool calls
        if len(s7['sft_output']['tool_calls']) == 0:
            continue
        
        sample = {
            'input': {
                'question': s4['question'],
                'rag_results': s6['rag_results'][:50]
            },
            'output': s7['sft_output'],
            'metadata': {
                'seed_topic': s4['seed_topic'],
                'sub_topic': s4['sub_topic'],
                'question_type': s4['question_type']
            },
            'ground_truth': s4['ground_truth'],
            'retrieval_evaluation': s5['retrieval_evaluation']
        }
        
        final_samples.append(sample)
    
    # Save final data
    with open(FINAL_FILE, 'w') as f:
        json.dump(final_samples, f, indent=2, ensure_ascii=False)
    
    print(f"\nFinal samples: {len(final_samples)}")
    print(f"Saved to: {FINAL_FILE}")
    
    return final_samples

# ==========================================
# UPDATE MAIN PIPELINE
# ==========================================

def run_full_pipeline():
    """Run complete pipeline with checkpoints"""
    
    print("\n" + "=" * 80)
    print("STAGE-BY-STAGE PIPELINE (WITH CHECKPOINTS)")
    print("=" * 80)
    print(f"Seed topics: {len(seed_topics_list)}")
    print(f"Parallel workers: GPT-4o={MAX_WORKERS_GPT4O}, GPT-4o-mini={MAX_WORKERS_GPT4O_MINI}")
    print("=" * 80)
    
    # Stage 1
    stage1_results = run_stage1_topic_expansion()
    
    # Stage 2
    stage2_results = run_stage2_subtopic_retrieval(stage1_results)
    
    # Stage 3
    stage3_results = run_stage3_question_generation(stage2_results)
    
    # Stage 4
    stage4_results = run_stage4_ground_truth_labeling(stage3_results)
    
    # Stage 5
    stage5_results = run_stage5_retrieval_evaluation(stage4_results)
    
    # Stage 6
    stage6_results = run_stage6_rag_construction(stage4_results)
    
    # Stage 7
    stage7_results = run_stage7_sft_generation(stage4_results, stage6_results)
    
    # Assemble final data
    final_samples = assemble_final_sft_data(
        stage4_results, stage5_results, stage6_results, stage7_results
    )
    
    # Print retrieval statistics
    print("\n" + "=" * 80)
    print("RETRIEVAL STATISTICS")
    print("=" * 80)
    
    method_stats = {
        'dense': {'recall@10': []},
        'bm25': {'recall@10': []},
        'hybrid': {'recall@10': []},
        'hybrid_expansion': {'recall@10': []}
    }
    
    for sample in final_samples:
        for method in method_stats.keys():
            method_stats[method]['recall@10'].append(
                sample['retrieval_evaluation'][method]['recalls']['recall@10']
            )
    
    for method, stats in method_stats.items():
        avg = sum(stats['recall@10']) / len(stats['recall@10']) if stats['recall@10'] else 0
        print(f"{method:<20} Recall@10: {avg:.3f}")
    
    print("\n" + "=" * 80)
    print("PIPELINE COMPLETE")
    print("=" * 80)
    print(f"\nNext step: python add_relevance_scores.py")
    print(f"Then: python 04_rebuild_raft_with_more_noise_v2.py")
    

if __name__ == "__main__":
    run_full_pipeline()
