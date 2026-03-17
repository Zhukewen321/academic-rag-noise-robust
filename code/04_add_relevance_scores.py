# ==========================================
# File: add_relevance_scores.py
# Description: Add relevance scores using GPT-4o-mini
# Version: v3 - Individual scoring with high parallelism
# ==========================================

import os
import sys
import json
from tqdm import tqdm
from langchain_openai import ChatOpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

sys.path.append('/autodl-fs/data/RAG_ML/code2/utils')

# ==========================================
# Configuration
# ==========================================

BASE_DIR = "/autodl-fs/data/RAG_ML"
STAGES_DIR = os.path.join(BASE_DIR, "sft_data_v3", "stages")
STAGE2_FILE = os.path.join(STAGES_DIR, "stage2_retrieval.json")
STAGE4_FILE = os.path.join(STAGES_DIR, "stage4_ground_truth.json")
STAGE4_SCORED_FILE = os.path.join(STAGES_DIR, "stage4_ground_truth_scored.json")

OPENAI_API_KEY = "sk-JIyqCKChYEdL4DBa8CzJ9RZTjnEqVezazqPDERZOfGEX7SyF"
OPENAI_BASE_URL = "https://api.qingyuntop.top/v1"

os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

MAX_WORKERS = 100  # High parallelism for GPT-4o-mini

# ==========================================
# Load Data
# ==========================================

print("=" * 80)
print("LOADING DATA")
print("=" * 80)

print("\nLoading Stage 2 retrieval results...")
with open(STAGE2_FILE, 'r') as f:
    stage2_data = json.load(f)

# Build mapping: sub_topic -> candidate_papers
subtopic_to_papers = {}
for item in stage2_data:
    subtopic_to_papers[item['sub_topic']] = item['final_candidates']

print(f"Loaded {len(subtopic_to_papers)} sub-topics")

print("\nLoading Stage 4 GT results...")
with open(STAGE4_FILE, 'r') as f:
    stage4_data = json.load(f)

print(f"Loaded {len(stage4_data)} questions with GT")

# ==========================================
# LLM Initialization
# ==========================================

print("\nInitializing GPT-4o-mini...")

llm_gpt4o_mini = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.3,
    base_url=OPENAI_BASE_URL,
    api_key=OPENAI_API_KEY,
    timeout=60
)

print("GPT-4o-mini initialized")

# ==========================================
# Helper Functions
# ==========================================

def parse_json_safe(text):
    """Safely parse JSON"""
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
        return None

# ==========================================
# Scoring Function (Individual Paper)
# ==========================================

def score_single_paper(question, paper_id, paper_title, paper_abstract):
    """
    Score a single paper's relevance to a question
    
    Args:
        question: Research question
        paper_id: Paper ID
        paper_title: Paper title
        paper_abstract: Paper abstract
        
    Returns:
        Float score (0.0-1.0) or 0.7 (default) if failed
    """
    
    system_msg = """You are evaluating paper relevance to a research question.

Score the paper from 0.0 to 1.0:
- 1.0: Directly answers the question with specific methods/results
- 0.8-0.9: Addresses the question with relevant approaches
- 0.6-0.7: Related but not directly answering
- 0.4-0.5: Tangentially related
- 0.0-0.3: Minimally or not relevant

Respond ONLY with JSON: {"score": 0.85}"""

    user_msg = f"""Question: {question}

Paper:
Title: {paper_title}
Abstract: {paper_abstract}

Score:"""

    for attempt in range(3):
        try:
            response = llm_gpt4o_mini.invoke([
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg}
            ])
            
            result = parse_json_safe(response.content)
            
            if result and 'score' in result:
                score = float(result['score'])
                if 0.0 <= score <= 1.0:
                    return score
        
        except:
            if attempt < 2:
                time.sleep(1)  # Shorter retry delay
    
    return 0.7  # Default score if failed

# ==========================================
# Prepare Scoring Tasks
# ==========================================

def prepare_scoring_tasks():
    """
    Prepare all scoring tasks
    
    Returns:
        List of tuples: (question_idx, paper_idx, question, paper_id, title, abstract)
    """
    
    print("\n" + "=" * 80)
    print("PREPARING SCORING TASKS")
    print("=" * 80)
    
    tasks = []
    
    for q_idx, question_data in enumerate(stage4_data):
        sub_topic = question_data['sub_topic']
        question = question_data['question']
        gt_paper_ids = question_data['ground_truth']['ground_truth_paper_ids']
        
        # Get candidate papers for this sub-topic
        if sub_topic not in subtopic_to_papers:
            continue
        
        candidate_papers = subtopic_to_papers[sub_topic]
        paper_info = {p['id']: p for p in candidate_papers}
        
        # Create task for each GT paper
        for p_idx, paper_id in enumerate(gt_paper_ids):
            if paper_id in paper_info:
                paper = paper_info[paper_id]
                tasks.append((
                    q_idx,
                    p_idx,
                    question,
                    paper_id,
                    paper['title'],
                    paper['abstract']
                ))
    
    print(f"Total scoring tasks: {len(tasks)}")
    
    # Estimate API calls and cost
    total_tokens_estimate = len(tasks) * 600  # ~600 tokens per call (input + output)
    cost_estimate = total_tokens_estimate / 1_000_000 * 0.15  # $0.15 per 1M tokens
    
    print(f"Estimated API calls: {len(tasks)}")
    print(f"Estimated tokens: {total_tokens_estimate:,}")
    print(f"Estimated cost: ${cost_estimate:.2f}")
    
    return tasks

# ==========================================
# Parallel Scoring
# ==========================================

def score_task_wrapper(task):
    """Wrapper for parallel scoring"""
    
    q_idx, p_idx, question, paper_id, title, abstract = task
    
    score = score_single_paper(question, paper_id, title, abstract)
    
    return (q_idx, paper_id, score)

def run_parallel_scoring(tasks):
    """
    Run parallel scoring for all tasks
    
    Args:
        tasks: List of scoring tasks
        
    Returns:
        Dict mapping question_idx -> {paper_id: score}
    """
    
    print("\n" + "=" * 80)
    print("RUNNING PARALLEL SCORING")
    print("=" * 80)
    print(f"Workers: {MAX_WORKERS}")
    print("=" * 80)
    
    # Initialize results storage
    results_map = {}
    for q_idx in range(len(stage4_data)):
        results_map[q_idx] = {}
    
    # Run parallel scoring
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_task = {
            executor.submit(score_task_wrapper, task): task
            for task in tasks
        }
        
        for future in tqdm(as_completed(future_to_task), total=len(tasks), desc="Scoring"):
            try:
                q_idx, paper_id, score = future.result()
                results_map[q_idx][paper_id] = score
            except Exception as e:
                # Get task info for error reporting
                task = future_to_task[future]
                q_idx, p_idx, _, paper_id, _, _ = task
                results_map[q_idx][paper_id] = 0.7  # Default score on error
    
    return results_map

# ==========================================
# Merge Results
# ==========================================

def merge_scores_into_stage4(scores_map):
    """
    Merge scores into stage4 data
    
    Args:
        scores_map: Dict of question_idx -> {paper_id: score}
        
    Returns:
        Updated stage4 data with scores
    """
    
    print("\n" + "=" * 80)
    print("MERGING SCORES")
    print("=" * 80)
    
    scored_data = []
    
    for q_idx, question_data in enumerate(stage4_data):
        new_data = question_data.copy()
        
        # Get scores for this question
        if q_idx in scores_map:
            new_data['ground_truth']['relevance_scores'] = scores_map[q_idx]
        else:
            # No scores found, use default
            gt_ids = question_data['ground_truth']['ground_truth_paper_ids']
            new_data['ground_truth']['relevance_scores'] = {
                paper_id: 0.7 for paper_id in gt_ids
            }
        
        scored_data.append(new_data)
    
    return scored_data

# ==========================================
# Save and Statistics
# ==========================================

def save_results(scored_data):
    """Save results and compute statistics"""
    
    print("\n" + "=" * 80)
    print("SAVING RESULTS")
    print("=" * 80)
    
    with open(STAGE4_SCORED_FILE, 'w') as f:
        json.dump(scored_data, f, indent=2, ensure_ascii=False)
    
    print(f"Saved to: {STAGE4_SCORED_FILE}")
    
    # Compute statistics
    print("\n" + "=" * 80)
    print("STATISTICS")
    print("=" * 80)
    
    all_scores = []
    for q_data in scored_data:
        scores = q_data['ground_truth']['relevance_scores'].values()
        all_scores.extend(scores)
    
    if all_scores:
        print(f"\nTotal papers scored: {len(all_scores)}")
        print(f"Average score: {sum(all_scores) / len(all_scores):.3f}")
        print(f"Min score: {min(all_scores):.3f}")
        print(f"Max score: {max(all_scores):.3f}")
        print(f"Median score: {sorted(all_scores)[len(all_scores)//2]:.3f}")
        
        # Score distribution
        bins = {
            "0.9-1.0 (Highly relevant)": 0,
            "0.7-0.9 (Relevant)": 0,
            "0.5-0.7 (Moderately relevant)": 0,
            "0.0-0.5 (Low relevance)": 0
        }
        
        for score in all_scores:
            if score >= 0.9:
                bins["0.9-1.0 (Highly relevant)"] += 1
            elif score >= 0.7:
                bins["0.7-0.9 (Relevant)"] += 1
            elif score >= 0.5:
                bins["0.5-0.7 (Moderately relevant)"] += 1
            else:
                bins["0.0-0.5 (Low relevance)"] += 1
        
        print("\nScore distribution:")
        for bin_name, count in bins.items():
            percentage = count / len(all_scores) * 100
            print(f"  {bin_name}: {count} ({percentage:.1f}%)")
    
    # Sample output
    print("\n" + "=" * 80)
    print("SAMPLE OUTPUT")
    print("=" * 80)
    
    sample = scored_data[0]
    print(f"\nQuestion: {sample['question'][:100]}...")
    print(f"Question Type: {sample['question_type']}")
    print(f"\nGround Truth Papers with Scores:")
    for paper_id in sample['ground_truth']['ground_truth_paper_ids']:
        score = sample['ground_truth']['relevance_scores'].get(paper_id, 'N/A')
        print(f"  {paper_id}: {score:.3f}")

# ==========================================
# Main
# ==========================================

def main():
    """Main execution"""
    
    # Prepare tasks
    tasks = prepare_scoring_tasks()
    
    if len(tasks) == 0:
        print("No tasks to process!")
        return
    
    # Run parallel scoring
    scores_map = run_parallel_scoring(tasks)
    
    # Merge scores
    scored_data = merge_scores_into_stage4(scores_map)
    
    # Save results
    save_results(scored_data)
    
    print("\n" + "=" * 80)
    print("SCORING COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    main()
