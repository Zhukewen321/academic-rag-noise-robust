# ==========================================
# File: 07_evaluate_models_comprehensive.py
# Description: Comprehensive evaluation of retrieval methods and models
# ==========================================

import os
import sys
import json
import numpy as np
from tqdm import tqdm
from typing import List, Dict
import torch
from vllm import LLM, SamplingParams
from sentence_transformers import CrossEncoder
import re

sys.path.append('/autodl-fs/data/RAG_ML/code2/utils')

# ==========================================
# Configuration
# ==========================================

BASE_DIR = "/autodl-fs/data/RAG_ML"
SFT_DATA_DIR = os.path.join(BASE_DIR, "sft_data_v3")
RAFT_DATA_DIR = os.path.join(SFT_DATA_DIR, "RAFT_data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "evaluation_results")

os.makedirs(OUTPUT_DIR, exist_ok=True)

BASELINE_MODEL = os.path.join(MODELS_DIR, "qwen2.5-7b-baseline-sft")
RAFT_MODEL = os.path.join(MODELS_DIR, "qwen2.5-7b-raft-adaptive")
RERANKER_MODEL = os.path.join(MODELS_DIR, "cross_encoder_reranker")

USE_RERANKER = True  # Set to False if reranker not trained yet

# ==========================================
# Load Test Data
# ==========================================

print("=" * 80)
print("LOADING TEST DATA")
print("=" * 80)

test_clean_path = os.path.join(RAFT_DATA_DIR, "test_clean.json")
test_light_path = os.path.join(RAFT_DATA_DIR, "test_light_noise.json")
test_heavy_path = os.path.join(RAFT_DATA_DIR, "test_heavy_noise.json")

with open(test_clean_path, 'r') as f:
    test_clean = json.load(f)

with open(test_light_path, 'r') as f:
    test_light = json.load(f)

with open(test_heavy_path, 'r') as f:
    test_heavy = json.load(f)

print(f"Test clean: {len(test_clean)} samples")
print(f"Test light: {len(test_light)} samples")
print(f"Test heavy: {len(test_heavy)} samples")

# Load SFT data for retrieval evaluation
sft_data_path = os.path.join(SFT_DATA_DIR, "sft_data_final.json")
with open(sft_data_path, 'r') as f:
    sft_samples = json.load(f)

print(f"SFT samples (for retrieval eval): {len(sft_samples)}")

# ==========================================
# PART 1: RETRIEVAL METHOD COMPARISON
# ==========================================

def evaluate_retrieval_methods():
    """Evaluate Dense, BM25, Hybrid, Hybrid+Expansion"""
    
    print("\n" + "=" * 80)
    print("PART 1: RETRIEVAL METHOD COMPARISON")
    print("=" * 80)
    
    method_stats = {
        'dense': {
            'recall@5': [], 'recall@10': [], 'recall@20': [], 'recall@50': [],
            'mrr': [], 'mean_rank': []
        },
        'bm25': {
            'recall@5': [], 'recall@10': [], 'recall@20': [], 'recall@50': [],
            'mrr': [], 'mean_rank': []
        },
        'hybrid': {
            'recall@5': [], 'recall@10': [], 'recall@20': [], 'recall@50': [],
            'mrr': [], 'mean_rank': []
        },
        'hybrid_expansion': {
            'recall@5': [], 'recall@10': [], 'recall@20': [], 'recall@50': [],
            'mrr': [], 'mean_rank': []
        }
    }
    
    print("\nEvaluating retrieval methods on all samples...")
    
    for sample in tqdm(sft_samples, desc="Retrieval evaluation"):
        
        if 'retrieval_evaluation' not in sample:
            continue
        
        ground_truth_ids = sample['ground_truth']['relevant_paper_ids']
        retrieval_eval = sample['retrieval_evaluation']
        
        for method in ['dense', 'bm25', 'hybrid', 'hybrid_expansion']:
            
            if method not in retrieval_eval:
                continue
            
            method_data = retrieval_eval[method]
            
            # Recall metrics
            for k in [5, 10, 20, 50]:
                recall = method_data['recalls'].get(f'recall@{k}', 0)
                method_stats[method][f'recall@{k}'].append(recall)
            
            # MRR (Mean Reciprocal Rank)
            ranks = method_data.get('ground_truth_ranks', [])
            if ranks:
                # Find first relevant paper rank
                first_rank = min(ranks)
                if first_rank < 999:
                    mrr = 1.0 / first_rank
                else:
                    mrr = 0.0
                method_stats[method]['mrr'].append(mrr)
                method_stats[method]['mean_rank'].append(first_rank)
    
    # Compute averages
    results = {}
    
    for method, stats in method_stats.items():
        results[method] = {}
        for metric, values in stats.items():
            if len(values) > 0:
                results[method][metric] = sum(values) / len(values)
            else:
                results[method][metric] = 0.0
    
    # Print table
    print("\n" + "=" * 80)
    print("RETRIEVAL METHOD COMPARISON RESULTS")
    print("=" * 80)
    
    print("\n{:<20} {:<10} {:<10} {:<10} {:<10} {:<10} {:<10}".format(
        "Method", "R@5", "R@10", "R@20", "R@50", "MRR", "Mean Rank"
    ))
    print("-" * 90)
    
    for method in ['dense', 'bm25', 'hybrid', 'hybrid_expansion']:
        r = results[method]
        print("{:<20} {:<10.3f} {:<10.3f} {:<10.3f} {:<10.3f} {:<10.3f} {:<10.1f}".format(
            method,
            r['recall@5'],
            r['recall@10'],
            r['recall@20'],
            r['recall@50'],
            r['mrr'],
            r['mean_rank']
        ))
    
    # Save results
    output_path = os.path.join(OUTPUT_DIR, "retrieval_method_comparison.json")
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {output_path}")
    
    return results

# ==========================================
# PART 2: RERANKER EVALUATION
# ==========================================

def evaluate_reranker():
    """Evaluate Cross-Encoder reranker effect"""
    
    if not USE_RERANKER:
        print("\n[SKIP] Reranker evaluation (USE_RERANKER=False)")
        return None
    
    print("\n" + "=" * 80)
    print("PART 2: RERANKER EVALUATION")
    print("=" * 80)
    
    print("\nLoading reranker model...")
    try:
        reranker = CrossEncoder(RERANKER_MODEL)
        print(f"Loaded: {RERANKER_MODEL}")
    except Exception as e:
        print(f"Error loading reranker: {e}")
        print("Using pretrained model instead...")
        reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    
    results = {
        'before_rerank': {'recall@5': [], 'recall@10': [], 'recall@20': []},
        'after_rerank': {'recall@5': [], 'recall@10': [], 'recall@20': []}
    }
    
    print("\nEvaluating reranker on test samples...")
    
    # Use a subset of SFT samples
    eval_samples = sft_samples[:100]  # Adjust size as needed
    
    for sample in tqdm(eval_samples, desc="Reranker evaluation"):
        
        question = sample['input']['question']
        ground_truth_ids = set(sample['ground_truth']['relevant_paper_ids'])
        
        # Get candidate papers (from hybrid retrieval)
        if 'retrieval_evaluation' not in sample:
            continue
        
        # We need the actual paper list, not just evaluation
        # For simplicity, use RAG results
        candidates = sample['input']['rag_results'][:100]
        
        if len(candidates) == 0:
            continue
        
        # Before reranking
        for k in [5, 10, 20]:
            top_k_ids = set([p['id'] for p in candidates[:k]])
            recall = len(top_k_ids & ground_truth_ids) / len(ground_truth_ids) if len(ground_truth_ids) > 0 else 0
            results['before_rerank'][f'recall@{k}'].append(recall)
        
        # Rerank
        pairs = [(question, p['abstract']) for p in candidates]
        scores = reranker.predict(pairs)
        
        # Sort by score
        reranked = sorted(
            zip(candidates, scores),
            key=lambda x: x[1],
            reverse=True
        )
        
        # After reranking
        for k in [5, 10, 20]:
            top_k_ids = set([p['id'] for p, _ in reranked[:k]])
            recall = len(top_k_ids & ground_truth_ids) / len(ground_truth_ids) if len(ground_truth_ids) > 0 else 0
            results['after_rerank'][f'recall@{k}'].append(recall)
    
    # Compute averages
    summary = {}
    
    for stage in ['before_rerank', 'after_rerank']:
        summary[stage] = {}
        for metric, values in results[stage].items():
            if len(values) > 0:
                summary[stage][metric] = sum(values) / len(values)
            else:
                summary[stage][metric] = 0.0
    
    # Compute improvements
    summary['improvement'] = {}
    for k in [5, 10, 20]:
        metric = f'recall@{k}'
        before = summary['before_rerank'][metric]
        after = summary['after_rerank'][metric]
        improvement = after - before
        summary['improvement'][metric] = improvement
    
    # Print results
    print("\n" + "=" * 80)
    print("RERANKER EVALUATION RESULTS")
    print("=" * 80)
    
    print("\n{:<20} {:<12} {:<12} {:<12}".format(
        "Stage", "Recall@5", "Recall@10", "Recall@20"
    ))
    print("-" * 60)
    
    for stage in ['before_rerank', 'after_rerank']:
        print("{:<20} {:<12.3f} {:<12.3f} {:<12.3f}".format(
            stage,
            summary[stage]['recall@5'],
            summary[stage]['recall@10'],
            summary[stage]['recall@20']
        ))
    
    print("\nImprovement:")
    print("{:<20} {:<12.3f} {:<12.3f} {:<12.3f}".format(
        "Absolute",
        summary['improvement']['recall@5'],
        summary['improvement']['recall@10'],
        summary['improvement']['recall@20']
    ))
    
    # Save results
    output_path = os.path.join(OUTPUT_DIR, "reranker_evaluation.json")
    with open(output_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nResults saved to: {output_path}")
    
    return summary

# ==========================================
# PART 3: MODEL EVALUATION
# ==========================================

def load_model(model_path):
    """Load model with vLLM"""
    
    print(f"\nLoading model: {model_path}")
    
    # Find checkpoint directory
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        return None
    
    # Look for checkpoint subdirectory
    checkpoint_dirs = [d for d in os.listdir(model_path) if d.startswith('checkpoint-')]
    
    if checkpoint_dirs:
        model_path = os.path.join(model_path, checkpoint_dirs[0])
        print(f"Using checkpoint: {model_path}")
    
    try:
        llm = LLM(
            model=model_path,
            trust_remote_code=True,
            gpu_memory_utilization=0.4,
            max_model_len=2560
        )
        print("Model loaded successfully")
        return llm
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

def generate_prediction(llm, sample):
    """Generate prediction for a sample"""
    
    question = sample['input']['question']
    rag_results = sample['input']['rag_results']
    
    rag_text = "\n\n".join([
        f"Paper {i+1}:\n"
        f"ID: {r['id']}\n"
        f"Title: {r['title']}\n"
        f"Abstract: {r['abstract'][:300]}...\n"
        f"Similarity: {r.get('similarity', 0):.3f}"
        for i, r in enumerate(rag_results[:20])
    ])
    
    prompt = f"""### System
You are an AI assistant specialized in analyzing machine learning research papers.
Given a research question and retrieved papers, plan a sequence of tool calls to answer the question comprehensively.
Available tools: get_paper_detail, extract_metrics, rag_search, compare_methods, gpt4_analyze.

### User
Question: {question}

Retrieved Papers:
{rag_text}

### Assistant
Thought: """
    
    sampling_params = SamplingParams(
        temperature=0.7,
        max_tokens=1024,
        stop=["</s>", "<|im_end|>"]
    )
    
    outputs = llm.generate([prompt], sampling_params)
    prediction = outputs[0].outputs[0].text
    
    return prediction

def parse_tool_calls(text):
    """Parse tool calls from model output"""
    
    tool_calls = []
    
    # Try to find JSON array
    json_match = re.search(r'\[.*?\]', text, re.DOTALL)
    if json_match:
        try:
            tool_calls = json.loads(json_match.group(0))
            return tool_calls
        except:
            pass
    
    # Fallback: look for individual tool call patterns
    # This is simplified - adjust based on actual output format
    
    return tool_calls

def extract_paper_ids(prediction):
    """Extract paper IDs from prediction"""
    
    paper_ids = set()
    
    # Look for arxiv_XXXXX patterns
    matches = re.findall(r'arxiv_\d+', prediction)
    paper_ids.update(matches)
    
    return list(paper_ids)

def evaluate_model_on_testset(llm, test_data, model_name, test_name):
    """Evaluate model on a test set"""
    
    print(f"\nEvaluating {model_name} on {test_name}...")
    
    metrics = {
        'total': len(test_data),
        'tool_call_generated': 0,
        'ground_truth_referenced': 0,
        'avg_num_tool_calls': 0,
        'avg_num_papers_referenced': 0
    }
    
    num_tool_calls_list = []
    num_papers_list = []
    
    for sample in tqdm(test_data[:50], desc=f"{model_name} on {test_name}"):  # Limit for speed
        
        prediction = generate_prediction(llm, sample)
        
        # Parse tool calls
        tool_calls = parse_tool_calls(prediction)
        
        if len(tool_calls) > 0:
            metrics['tool_call_generated'] += 1
        
        num_tool_calls_list.append(len(tool_calls))
        
        # Extract referenced papers
        referenced_paper_ids = extract_paper_ids(prediction)
        num_papers_list.append(len(referenced_paper_ids))
        
        # Check if ground truth is referenced
        ground_truth_ids = set(sample['ground_truth']['relevant_paper_ids'])
        
        if len(set(referenced_paper_ids) & ground_truth_ids) > 0:
            metrics['ground_truth_referenced'] += 1
    
    # Compute averages
    metrics['tool_call_generated'] = metrics['tool_call_generated'] / metrics['total']
    metrics['ground_truth_referenced'] = metrics['ground_truth_referenced'] / metrics['total']
    
    if num_tool_calls_list:
        metrics['avg_num_tool_calls'] = sum(num_tool_calls_list) / len(num_tool_calls_list)
    
    if num_papers_list:
        metrics['avg_num_papers_referenced'] = sum(num_papers_list) / len(num_papers_list)
    
    return metrics

def evaluate_models():
    """Evaluate Baseline vs RAFT models"""
    
    print("\n" + "=" * 80)
    print("PART 3: MODEL EVALUATION")
    print("=" * 80)
    
    # Load models
    print("\nLoading Baseline model...")
    baseline_llm = load_model(BASELINE_MODEL)
    
    print("\nLoading RAFT model...")
    raft_llm = load_model(RAFT_MODEL)
    
    if baseline_llm is None or raft_llm is None:
        print("\nError: Could not load models. Skipping model evaluation.")
        return None
    
    # Evaluate on test sets
    results = {}
    
    test_sets = {
        'clean': test_clean,
        'light': test_light,
        'heavy': test_heavy
    }
    
    for test_name, test_data in test_sets.items():
        
        print(f"\n{'='*80}")
        print(f"Evaluating on {test_name} test set")
        print(f"{'='*80}")
        
        results[test_name] = {}
        
        # Baseline
        results[test_name]['baseline'] = evaluate_model_on_testset(
            baseline_llm, test_data, 'Baseline', test_name
        )
        
        # RAFT
        results[test_name]['raft'] = evaluate_model_on_testset(
            raft_llm, test_data, 'RAFT', test_name
        )
        
        # Compute improvement
        results[test_name]['improvement'] = {
            'tool_call_generated': results[test_name]['raft']['tool_call_generated'] - 
                                   results[test_name]['baseline']['tool_call_generated'],
            'ground_truth_referenced': results[test_name]['raft']['ground_truth_referenced'] - 
                                       results[test_name]['baseline']['ground_truth_referenced']
        }
    
    # Print summary table
    print("\n" + "=" * 80)
    print("MODEL EVALUATION RESULTS")
    print("=" * 80)
    
    print("\n{:<15} {:<10} {:<25} {:<25}".format(
        "Test Set", "Model", "Tool Call Gen (%)", "GT Referenced (%)"
    ))
    print("-" * 80)
    
    for test_name in ['clean', 'light', 'heavy']:
        for model_name in ['baseline', 'raft']:
            r = results[test_name][model_name]
            print("{:<15} {:<10} {:<25.1%} {:<25.1%}".format(
                test_name,
                model_name,
                r['tool_call_generated'],
                r['ground_truth_referenced']
            ))
        
        # Print improvement
        imp = results[test_name]['improvement']
        print("{:<15} {:<10} {:<25.3f} {:<25.3f}".format(
            "",
            "improvement",
            imp['tool_call_generated'],
            imp['ground_truth_referenced']
        ))
        print("-" * 80)
    
    # Save results
    output_path = os.path.join(OUTPUT_DIR, "model_evaluation.json")
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {output_path}")
    
    return results

# ==========================================
# PART 4: QUESTION TYPE ANALYSIS
# ==========================================

def analyze_by_question_type():
    """Analyze performance by question type"""
    
    print("\n" + "=" * 80)
    print("PART 4: QUESTION TYPE ANALYSIS")
    print("=" * 80)
    
    question_types = [
        'single_paper_analysis',
        'comparison',
        'survey',
        'method_analysis',
        'future_trends'
    ]
    
    # Group test samples by question type
    samples_by_type = {qtype: [] for qtype in question_types}
    
    for sample in test_heavy:  # Use heavy noise as it's most challenging
        qtype = sample['metadata'].get('question_type', 'unknown')
        if qtype in samples_by_type:
            samples_by_type[qtype].append(sample)
    
    print("\nSamples per question type (heavy noise test set):")
    for qtype, samples in samples_by_type.items():
        print(f"  {qtype}: {len(samples)} samples")
    
    # For full analysis, would need to load models and evaluate
    # Here we provide the structure
    
    results = {}
    
    for qtype in question_types:
        results[qtype] = {
            'num_samples': len(samples_by_type[qtype]),
            'note': 'Full evaluation requires model inference'
        }
    
    # Save structure
    output_path = os.path.join(OUTPUT_DIR, "question_type_analysis.json")
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nAnalysis structure saved to: {output_path}")
    print("Note: Full evaluation requires running model inference on each question type")
    
    return results

# ==========================================
# PART 5: ADAPTIVE LOSS ABLATION
# ==========================================

def adaptive_loss_ablation():
    """Ablation study for adaptive loss components"""
    
    print("\n" + "=" * 80)
    print("PART 5: ADAPTIVE LOSS ABLATION STUDY")
    print("=" * 80)
    
    print("\nNote: This requires training multiple model variants:")
    print("  1. Fixed weight (baseline)")
    print("  2. + Noise factor")
    print("  3. + Noise + Similarity factor")
    print("  4. + Noise + Similarity + Perplexity (full)")
    
    print("\nTo perform this study:")
    print("  1. Modify 06_train_raft_adaptive.py to create each variant")
    print("  2. Train each variant")
    print("  3. Evaluate each on test sets")
    print("  4. Compare results")
    
    # Placeholder results structure
    ablation_configs = [
        'fixed_weight',
        'noise_only',
        'noise_similarity',
        'full_adaptive'
    ]
    
    results = {
        config: {
            'test_clean': {'accuracy': 'TBD'},
            'test_light': {'accuracy': 'TBD'},
            'test_heavy': {'accuracy': 'TBD'}
        }
        for config in ablation_configs
    }
    
    output_path = os.path.join(OUTPUT_DIR, "adaptive_loss_ablation.json")
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nAblation structure saved to: {output_path}")
    
    return results

# ==========================================
# Main Evaluation Pipeline
# ==========================================

def run_comprehensive_evaluation():
    """Run all evaluation components"""
    
    print("\n" + "=" * 80)
    print("COMPREHENSIVE EVALUATION PIPELINE")
    print("=" * 80)
    
    all_results = {}
    
    # Part 1: Retrieval Method Comparison
    print("\n[1/5] Running retrieval method comparison...")
    retrieval_results = evaluate_retrieval_methods()
    all_results['retrieval_comparison'] = retrieval_results
    
    # Part 2: Reranker Evaluation
    print("\n[2/5] Running reranker evaluation...")
    reranker_results = evaluate_reranker()
    all_results['reranker_evaluation'] = reranker_results
    
    # Part 3: Model Evaluation
    print("\n[3/5] Running model evaluation...")
    model_results = evaluate_models()
    all_results['model_evaluation'] = model_results
    
    # Part 4: Question Type Analysis
    print("\n[4/5] Running question type analysis...")
    qtype_results = analyze_by_question_type()
    all_results['question_type_analysis'] = qtype_results
    
    # Part 5: Adaptive Loss Ablation
    print("\n[5/5] Adaptive loss ablation study...")
    ablation_results = adaptive_loss_ablation()
    all_results['adaptive_loss_ablation'] = ablation_results
    
    # Save complete results
    complete_output = os.path.join(OUTPUT_DIR, "comprehensive_evaluation.json")
    with open(complete_output, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE")
    print("=" * 80)
    print(f"\nAll results saved to: {OUTPUT_DIR}")
    print(f"Complete results: {complete_output}")
    
    # Print summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    if retrieval_results:
        print("\nBest retrieval method:")
        best_method = max(
            retrieval_results.items(),
            key=lambda x: x[1]['recall@10']
        )
        print(f"  {best_method[0]}: Recall@10 = {best_method[1]['recall@10']:.3f}")
    
    if reranker_results and reranker_results.get('improvement'):
        print("\nReranker improvement:")
        print(f"  Recall@10: +{reranker_results['improvement']['recall@10']:.3f}")
    
    if model_results:
        print("\nRAFT vs Baseline (heavy noise):")
        heavy_imp = model_results.get('heavy', {}).get('improvement', {})
        print(f"  GT Referenced: +{heavy_imp.get('ground_truth_referenced', 0):.3f}")
    
    print("\n" + "=" * 80)

if __name__ == "__main__":
    run_comprehensive_evaluation()