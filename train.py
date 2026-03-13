import torch
import torch.nn as nn
import os
import math
import wandb
from pathlib import Path

from model import Transformer, ModelArgs
from config import TrainingConfig
from data_generator import create_dataloaders, get_batch
from evaluate import evaluate_model


def get_lr(it, config):
    """
    Learning rate schedule (NanoGPT style)
    1) Linear warmup for warmup_iters steps
    2) Cosine decay down to min_lr
    """
    # Linear warmup
    if it < config.warmup_iters:
        return config.learning_rate * it / config.warmup_iters
    
    # Cosine decay
    if it < config.lr_decay_iters:
        decay_ratio = (it - config.warmup_iters) / (config.lr_decay_iters - config.warmup_iters)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return config.min_lr + coeff * (config.learning_rate - config.min_lr)
    
    # After decay
    return config.min_lr


def train(
    config: TrainingConfig, 
    experiment_name: str = "arithmetic_training",
    train_data: torch.Tensor = None,
    val_data: torch.Tensor = None,
    tokenizer = None,
    checkpoint_path: str = None
):
    """
    Main training function - FIXED to match NanoGPT style
    - Iteration-based instead of epoch-based
    - Custom LR schedule
    - Exact-match accuracy as primary metric
    """
    
    # Initialize wandb
    wandb.init(
        project=config.wandb_project if config.wandb_log else None,
        name=experiment_name,
        config=vars(config),
        mode="online" if config.wandb_log else "disabled"
    )
    
    # Create output directories
    Path(config.model_dir).mkdir(parents=True, exist_ok=True)
    
    # Create data IF not provided
    if train_data is None or val_data is None or tokenizer is None:
        print("Creating data...")
        train_data, val_data, _, tokenizer = create_dataloaders(config)
    else:
        print("Using provided data...")
    
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Training data size: {len(train_data)} tokens")
    print(f"Validation data size: {len(val_data)} tokens")
    
    # Create model
    model_args = ModelArgs(
        vocab_size=tokenizer.vocab_size,
        dim=384,
        n_layers=6,
        n_heads=6,
        max_seq_len=256,  # Use block_size from config or default
        dropout=config.dropout
    )
    model = Transformer(model_args).to(config.device)
    # --- START: ADD THIS BLOCK FOR FINE-TUNING ---
    if hasattr(config, 'init_from_model') and config.init_from_model is not None:
        print(f"Initializing model weights from provided model object for fine-tuning.")
        model.load_state_dict(config.init_from_model.state_dict())
    # --- END: ADD THIS BLOCK FOR FINE-TUNING ---
    # Load from checkpoint if provided
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"Loading model from checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=config.device)
        model.load_state_dict(checkpoint['model_state_dict'])
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {num_params:,}")
    wandb.log({"model/trainable_parameters": num_params})
    
    # Create optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        betas=(config.beta1, config.beta2),
        weight_decay=config.weight_decay
    )
    
    # Training loop (FIXED: iteration-based like NanoGPT)
    model.train()
    best_val_acc = 0.0
    iter_num = 0
    
    print(f"\nStarting training for {config.max_iters} iterations...")
    
    while iter_num < config.max_iters:
        
        # Get learning rate for this iteration
        lr = get_lr(iter_num, config)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        # Get batch (use block_size from config, default 256)
        block_size = getattr(config, 'block_size', 256)
        x, y = get_batch(train_data, config.batch_size, block_size, config.device)
        
        # Forward pass
        logits = model(x, y)
        loss = model.last_loss
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        
        # Optimizer step
        optimizer.step()
        
        # Logging
        if iter_num % config.log_interval == 0:
            print(f"iter {iter_num}: loss {loss.item():.4f}, lr {lr:.6f}")
            if config.wandb_log:
                wandb.log({
                    'iter': iter_num,
                    'train/loss': loss.item(),
                    'train/lr': lr
                })
        
        # Evaluation
        if iter_num % config.eval_interval == 0 and iter_num > 0:
            print(f"\nEvaluating at iteration {iter_num}...")
            val_loss, val_acc = evaluate_model(
                model, val_data, config, tokenizer, num_batches=config.eval_iters
            )
            
            print(f"Validation - Loss: {val_loss:.4f}, Exact Match Acc: {val_acc:.4f}")
            
            if config.wandb_log:
                wandb.log({
                    'iter': iter_num,
                    'val/loss': val_loss,
                    'val/exact_match_acc': val_acc
                })
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                save_path = os.path.join(config.model_dir, f"{experiment_name}_best.pt")
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'iter_num': iter_num,
                    'val_acc': val_acc,
                    'val_loss': val_loss,
                    'config': vars(config)
                }, save_path)
                print(f"✓ Saved best model (acc={val_acc:.4f}) to {save_path}")
            
            # EARLY STOPPING: Stop if accuracy >= 0.9
            if val_acc >= 0.9:
                print(f"\n🎉 Reached target accuracy {val_acc:.4f} >= 0.9!")
                print(f"Stopping training early at iteration {iter_num}")
                break
            
            model.train()  # Back to training mode
        
        # Save checkpoint periodically
        if iter_num % config.save_interval == 0 and iter_num > 0:
            if config.always_save_checkpoint:
                save_path = os.path.join(config.model_dir, f"{experiment_name}_iter{iter_num}.pt")
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'iter_num': iter_num,
                    'config': vars(config)
                }, save_path)
                print(f"Saved checkpoint to {save_path}")
        
        iter_num += 1
    
    print(f"\nTraining complete! Best validation accuracy: {best_val_acc:.4f}")
    wandb.finish()
    
    return model, best_val_acc


def train_with_custom_dataset(
    config: TrainingConfig,
    train_dataset,
    val_dataset,
    experiment_name: str = "custom_training"
):
    """
    Train with custom datasets (for experiments)
    Converts ArithmeticDataset to token sequences
    """
    from tokenizer import CharTokenizer
    
    # Convert datasets to text
    train_text = train_dataset.to_text()
    val_text = val_dataset.to_text()
    
    # Create tokenizer
    tokenizer = CharTokenizer.from_data(train_text)
    
    # Tokenize
    train_ids = tokenizer.encode(train_text)
    val_ids = tokenizer.encode(val_text)
    
    # Convert to tensors
    train_data = torch.tensor(train_ids, dtype=torch.long)
    val_data = torch.tensor(val_ids, dtype=torch.long)
    
    # Train
    return train(
        config,
        experiment_name=experiment_name,
        train_data=train_data,
        val_data=val_data,
        tokenizer=tokenizer
    )