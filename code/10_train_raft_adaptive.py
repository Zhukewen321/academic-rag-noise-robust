# ==========================================
# File: 06_train_raft_adaptive.py
# Description: Train RAFT model with Adaptive Loss
# ==========================================

import os
import json
import torch
import shutil
import glob
import numpy as np
from datasets import Dataset
from transformers import AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer

# ==========================================
# Configuration
# ==========================================

BASE_DIR = "/autodl-fs/data/RAG_ML"
CODE_DIR = os.path.join(BASE_DIR, "code2")
DATA_DIR = os.path.join(BASE_DIR, "sft_data_v3", "RAFT_data")
MODEL_DIR = "/autodl-fs/data/models"

MODEL_PATH = os.path.join(MODEL_DIR, "Qwen2.5-7B")
TRAIN_DATA_PATH = os.path.join(DATA_DIR, "train_raft_augmented.json")
VAL_DATA_PATH = os.path.join(DATA_DIR, "val_clean.json")
OUTPUT_DIR = os.path.join(BASE_DIR, "models", "qwen2.5-7b-raft-adaptive")
DEEPSPEED_CONFIG = os.path.join(CODE_DIR, "ds_config_zero3.json")

INSTRUCTION = (
    "You are an AI assistant specialized in analyzing machine learning research papers. "
    "Given a research question and retrieved papers (which may include irrelevant ones), "
    "identify relevant papers and plan a sequence of tool calls to answer the question comprehensively. "
    "Available tools: get_paper_detail, extract_metrics, rag_search, compare_methods, gpt4_analyze."
)

NUM_EPOCHS = 2

# ==========================================
# Adaptive Loss Scheduler
# ==========================================

class AdaptiveLossScheduler:
    """Scheduler for adaptive loss weighting"""
    
    def __init__(self, total_epochs=2):
        self.total_epochs = total_epochs
        self.current_epoch = 0
        self.sample_loss_history = {}
        
    def get_weight(self, sample_metadata, epoch):
        """
        Compute adaptive weight for a sample
        
        Args:
            sample_metadata: Sample metadata dict
            epoch: Current epoch number
            
        Returns:
            Adaptive weight (float)
        """
        
        # Compute static weight (noise + similarity)
        base_weight = self._compute_static_weight(sample_metadata)
        
        # Epoch 1: Only use static weight
        if epoch == 1:
            return base_weight
        
        # Epoch 2+: Add perplexity factor
        sample_id = sample_metadata.get('sample_id', None)
        if sample_id:
            perplexity_factor = self._compute_perplexity_factor(sample_id)
            return base_weight * perplexity_factor
        else:
            return base_weight
    
    def _compute_static_weight(self, metadata):
        """Compute static weight based on noise characteristics"""
        
        # Factor 1: Number of distractors
        num_semantic = metadata.get('num_semantic_noise', 0)
        num_random = metadata.get('num_random_noise', 0)
        total_distractors = num_semantic + num_random
        
        noise_factor = 1.0 + (total_distractors / 20.0) * 0.5
        
        # Factor 2: Semantic similarity of noise
        # Higher similarity = harder to distinguish = higher weight
        # We approximate this based on noise type
        if metadata.get('noise_level') == 'heavy':
            # Heavy has mix of semantic and random
            avg_similarity = 0.6  # Estimated
        elif metadata.get('noise_level') == 'light':
            # Light has only semantic (harder)
            avg_similarity = 0.7
        else:
            # Clean has no noise
            avg_similarity = 0.0
        
        similarity_factor = 1.0 + avg_similarity * 0.3
        
        return noise_factor * similarity_factor
    
    def _compute_perplexity_factor(self, sample_id):
        """Compute perplexity-based weight adjustment"""
        
        if sample_id not in self.sample_loss_history:
            return 1.0
        
        sample_loss = self.sample_loss_history[sample_id].get('avg_loss', 0)
        global_mean = self.sample_loss_history.get('global_mean', sample_loss)
        
        if global_mean == 0:
            return 1.0
        
        # If loss is extremely high, might be a bad sample
        if sample_loss > 3 * global_mean:
            return 0.5
        
        # If loss is moderately high, it's a hard sample
        if sample_loss > global_mean:
            relative_difficulty = (sample_loss - global_mean) / global_mean
            return 1.0 + min(relative_difficulty * 0.2, 0.3)
        
        return 1.0
    
    def update_loss_history(self, sample_id, loss_value):
        """Update loss history for a sample"""
        
        if sample_id not in self.sample_loss_history:
            self.sample_loss_history[sample_id] = {
                'losses': [],
                'avg_loss': 0
            }
        
        self.sample_loss_history[sample_id]['losses'].append(loss_value)
    
    def on_epoch_end(self):
        """Called at end of epoch to update statistics"""
        
        all_losses = []
        
        for sample_id, history in self.sample_loss_history.items():
            if sample_id != 'global_mean' and len(history['losses']) > 0:
                avg = sum(history['losses']) / len(history['losses'])
                history['avg_loss'] = avg
                all_losses.append(avg)
                history['losses'] = []  # Clear for next epoch
        
        if all_losses:
            self.sample_loss_history['global_mean'] = sum(all_losses) / len(all_losses)
        
        self.current_epoch += 1

# ==========================================
# Smooth Weight Update
# ==========================================

class SmoothWeightUpdate:
    """Smooth weight updates using exponential moving average"""
    
    def __init__(self, momentum=0.8):
        self.momentum = momentum
        self.cached_weights = {}
    
    def update(self, sample_id, new_weight):
        """Update weight with smoothing"""
        
        if sample_id not in self.cached_weights:
            self.cached_weights[sample_id] = new_weight
        else:
            old_weight = self.cached_weights[sample_id]
            self.cached_weights[sample_id] = (
                self.momentum * old_weight + 
                (1 - self.momentum) * new_weight
            )
        
        return self.cached_weights[sample_id]

# ==========================================
# Custom RAFT Trainer
# ==========================================

class RAFTTrainerWithAdaptiveLoss(SFTTrainer):
    """Custom trainer with adaptive loss weighting"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_scheduler = AdaptiveLossScheduler(total_epochs=NUM_EPOCHS)
        self.weight_smoother = SmoothWeightUpdate()
        self.current_epoch = 1
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Compute loss with adaptive weighting"""
        
        # Extract metadata
        sample_ids = inputs.pop('sample_ids', None)
        sample_metadata_list = inputs.pop('sample_metadata', None)
        
        # Forward pass
        outputs = model(**inputs)
        logits = outputs.logits
        labels = inputs['labels']
        
        # Compute per-sample loss
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        
        loss_fct = torch.nn.CrossEntropyLoss(reduction='none')
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1)
        )
        
        loss = loss.view(shift_labels.size()).mean(dim=-1)  # [batch_size]
        
        # Apply adaptive weights
        if sample_ids is not None and sample_metadata_list is not None:
            weights = []
            
            for i, (sample_id, metadata) in enumerate(zip(sample_ids, sample_metadata_list)):
                # Compute weight
                raw_weight = self.loss_scheduler.get_weight(metadata, self.current_epoch)
                
                # Smooth update
                smooth_weight = self.weight_smoother.update(sample_id, raw_weight)
                weights.append(smooth_weight)
                
                # Record loss
                self.loss_scheduler.update_loss_history(sample_id, loss[i].item())
            
            weights = torch.tensor(weights, device=loss.device, dtype=loss.dtype)
            weighted_loss = (loss * weights).mean()
        else:
            weighted_loss = loss.mean()
        
        return (weighted_loss, outputs) if return_outputs else weighted_loss

# ==========================================
# Callback for Epoch Management
# ==========================================

class AdaptiveLossCallback(TrainerCallback):
    """Callback to manage adaptive loss scheduler"""
    
    def __init__(self, trainer_instance):
        self.trainer_instance = trainer_instance
    
    def on_epoch_end(self, args, state, control, **kwargs):
        """Called at end of each epoch"""
        
        print("\n" + "=" * 80)
        print(f"EPOCH {self.trainer_instance.current_epoch} STATISTICS")
        print("=" * 80)
        
        # Update scheduler
        self.trainer_instance.loss_scheduler.on_epoch_end()
        
        # Print weight statistics
        weights = list(self.trainer_instance.weight_smoother.cached_weights.values())
        
        if weights:
            print(f"Weight statistics:")
            print(f"  Mean: {np.mean(weights):.3f}")
            print(f"  Std: {np.std(weights):.3f}")
            print(f"  Min: {np.min(weights):.3f}")
            print(f"  Max: {np.max(weights):.3f}")
        
        # Update epoch counter
        self.trainer_instance.current_epoch += 1
        
        print("=" * 80 + "\n")
        
        return control

# ==========================================
# Checkpoint Cleanup Callback
# ==========================================

class CheckpointCleanupCallback(TrainerCallback):
    """Clean up intermediate checkpoints"""
    
    def __init__(self, output_dir, total_epochs):
        self.output_dir = output_dir
        self.total_epochs = total_epochs
    
    def on_epoch_end(self, args, state, control, **kwargs):
        """Clean checkpoints after each epoch"""
        
        current_epoch = int(state.epoch)
        
        print(f"\n[Checkpoint Cleanup] Epoch {current_epoch}")
        
        if current_epoch < self.total_epochs:
            # Delete all checkpoints (not final epoch)
            checkpoint_dirs = glob.glob(os.path.join(self.output_dir, "checkpoint-*"))
            
            for ckpt_dir in checkpoint_dirs:
                try:
                    shutil.rmtree(ckpt_dir)
                    print(f"  Deleted: {ckpt_dir}")
                except Exception as e:
                    print(f"  Warning: {e}")
        else:
            # Final epoch: keep checkpoint, clean global_step folders
            checkpoint_dirs = glob.glob(os.path.join(self.output_dir, "checkpoint-*"))
            
            for ckpt_dir in checkpoint_dirs:
                global_step_dirs = glob.glob(os.path.join(ckpt_dir, "global_step*"))
                
                for gs_dir in global_step_dirs:
                    try:
                        shutil.rmtree(gs_dir)
                        print(f"  Cleaned: {gs_dir}")
                    except Exception as e:
                        print(f"  Warning: {e}")
        
        return control

# ==========================================
# Dataset Preparation
# ==========================================

def load_json_dataset(filepath):
    """Load JSON dataset"""
    print(f"Loading dataset from: {filepath}")
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"Loaded {len(data)} samples")
    return data

def prepare_dataset(data_list):
    """Prepare dataset with metadata for adaptive loss"""
    
    formatted_list = []
    
    for idx, sample in enumerate(data_list):
        rag_results_text = "\n\n".join([
            f"Paper {i+1}:\n"
            f"ID: {r['id']}\n"
            f"Title: {r['title']}\n"
            f"Abstract: {r['abstract'][:300]}...\n"
            f"Similarity: {r.get('similarity', 0):.3f}"
            for i, r in enumerate(sample['input']['rag_results'])
        ])
        
        tool_calls_text = json.dumps(
            sample['output']['tool_calls'], 
            indent=2, 
            ensure_ascii=False
        )
        
        # Create metadata with sample ID
        metadata = sample['metadata'].copy()
        metadata['sample_id'] = f"sample_{idx}"
        
        formatted_list.append({
            "question": sample['input']['question'],
            "rag_results": rag_results_text,
            "thought": sample['output']['thought'],
            "tool_calls": tool_calls_text,
            "integration": sample['output']['integration'],
            "sample_id": metadata['sample_id'],
            "metadata": metadata
        })
    
    return Dataset.from_list(formatted_list)

def formatting_prompts_func(example):
    """Format prompts with noise hints"""
    
    noise_level = example['metadata'].get('noise_level', 'clean')
    
    noise_hint = ""
    if noise_level == 'light':
        noise_hint = " (Note: Some papers may not be directly relevant)"
    elif noise_level == 'heavy':
        noise_hint = " (Note: Multiple papers may not be directly relevant)"
    
    text = (
        f"### System\n"
        f"{INSTRUCTION}\n\n"
        f"### User\n"
        f"Question: {example['question']}\n\n"
        f"Retrieved Papers{noise_hint}:\n{example['rag_results']}\n\n"
        f"### Assistant\n"
        f"Thought: {example['thought']}\n\n"
        f"Tool Calls:\n{example['tool_calls']}\n\n"
        f"Integration Strategy: {example['integration']}"
    )
    
    return text

# ==========================================
# Main Training Function
# ==========================================

def train():
    """Main training function"""
    
    print("=" * 80)
    print("RAFT TRAINING WITH ADAPTIVE LOSS")
    print("=" * 80)
    
    print("\nStep 1: Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH, 
        trust_remote_code=True, 
        local_files_only=True
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    print("Tokenizer loaded")
    
    print("\nStep 2: Loading datasets...")
    train_data = load_json_dataset(TRAIN_DATA_PATH)
    val_data = load_json_dataset(VAL_DATA_PATH)
    
    # Count by noise level
    noise_counts = {'clean': 0, 'light': 0, 'heavy': 0}
    for sample in train_data:
        noise_level = sample['metadata'].get('noise_level', 'clean')
        noise_counts[noise_level] += 1
    
    print(f"\nTraining data distribution:")
    print(f"  Clean: {noise_counts['clean']} samples")
    print(f"  Light: {noise_counts['light']} samples")
    print(f"  Heavy: {noise_counts['heavy']} samples")
    print(f"  Total: {len(train_data)} samples")
    
    train_dataset = prepare_dataset(train_data)
    val_dataset = prepare_dataset(val_data)
    
    print(f"\nValidation samples: {len(val_dataset)}")
    
    print("\nStep 3: Setting up training configuration...")
    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        
        max_length=2560,
        packing=False,
        
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=2,
        gradient_checkpointing=True,
        
        learning_rate=2e-5,
        num_train_epochs=NUM_EPOCHS,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        weight_decay=0.01,
        
        bf16=True,
        deepspeed=DEEPSPEED_CONFIG,
        
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=1,
        
        eval_strategy="epoch",
        
        report_to="none",
        overwrite_output_dir=True,
        remove_unused_columns=False,
        
        seed=42,
        data_seed=42
    )
    
    print("\nStep 4: Initializing RAFT Trainer with Adaptive Loss...")
    
    trainer = RAFTTrainerWithAdaptiveLoss(
        model=MODEL_PATH,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        formatting_func=formatting_prompts_func,
        args=training_args
    )
    
    # Add callbacks
    adaptive_callback = AdaptiveLossCallback(trainer)
    cleanup_callback = CheckpointCleanupCallback(OUTPUT_DIR, NUM_EPOCHS)
    
    trainer.add_callback(adaptive_callback)
    trainer.add_callback(cleanup_callback)
    
    print("\n" + "=" * 80)
    print("TRAINING CONFIGURATION")
    print("=" * 80)
    print(f"Model: Qwen2.5-7B")
    print(f"Epochs: {NUM_EPOCHS}")
    print(f"Batch size: 2 x 2 GPUs x 2 grad_accum = 8")
    print(f"Learning rate: 2e-5 (cosine)")
    print(f"Loss: Adaptive (noise + similarity + perplexity)")
    print("=" * 80 + "\n")
    
    print("STARTING TRAINING")
    print("=" * 80)
    
    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\nTRAINING INTERRUPTED")
        return
    
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
    
    checkpoint_dirs = glob.glob(os.path.join(OUTPUT_DIR, "checkpoint-*"))
    if checkpoint_dirs:
        print(f"\nFinal checkpoint: {checkpoint_dirs[0]}")
    
    print("=" * 80)

if __name__ == "__main__":
    train()