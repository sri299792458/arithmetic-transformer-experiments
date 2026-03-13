"""
Training function for Abacus Embeddings model
Matches the baseline training setup exactly for fair comparison
"""
import torch
import os
import wandb
from pathlib import Path

from config import TrainingConfig
from data_generator import create_dataloaders, get_batch
from train import get_lr
from tokenizer import CharTokenizer # Import CharTokenizer
import random
# Import abacus model
try:
    from abacus_embeddings import AbacusTransformer
except ImportError:
    print("Warning: abacus_embeddings.py not found. Abacus training will not work.")
    AbacusTransformer = None


def train_abacus(
    config: TrainingConfig, 
    experiment_name: str = "abacus_training",
    train_data: torch.Tensor = None,
    val_data: torch.Tensor = None,
    tokenizer = None,
    checkpoint_path: str = None
):
    """
    Train with Abacus Embeddings.
    Uses SAME architecture as baseline: 384 dim, 6 layers, 6 heads.
    """
    
    # Check if AbacusTransformer is available
    if AbacusTransformer is None:
        print("\nERROR: AbacusTransformer not available!")
        print("Make sure abacus_embeddings.py is in your project directory.")
        print("Cannot train abacus model without it.")
        return None, 0.0
    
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
    
    # Identify digit tokens (0-9 in character tokenizer)
    digit_chars = '0123456789'
    digit_tokens = [tokenizer.stoi[c] for c in digit_chars if c in tokenizer.stoi]
    print(f"Digit tokens: {digit_tokens}")
    
    # Create Abacus model with SAME parameters as baseline
    model = AbacusTransformer(
        vocab_size=tokenizer.vocab_size,
        digit_tokens=digit_tokens,
        embedding_dim=384,      # SAME as baseline
        num_layers=6,           # SAME as baseline
        num_heads=6,            # SAME as baseline
        ff_dim=1536,            # SAME as baseline (4 * 384)
        max_seq_length=256,     # SAME as baseline
        dropout=config.dropout, # SAME as baseline (0.2)
        max_k=99,               # Random offset for length generalization
        use_abacus=True
    ).to(config.device)
    
    # --- START: FINE-TUNING LOGIC ---
    if hasattr(config, 'init_from_model') and config.init_from_model is not None:
        print(f"Initializing model weights from provided model object.")
        model.load_state_dict(config.init_from_model.state_dict())
    # --- END: FINE-TUNING LOGIC ---
    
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
    
    # Training loop
    model.train()
    best_val_acc = 0.0
    iter_num = 0
    
    print(f"\nStarting training for {config.max_iters} iterations...")
    
    while iter_num < config.max_iters:
        
        # Get learning rate for this iteration
        lr = get_lr(iter_num, config)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        # Get batch
        block_size = getattr(config, 'block_size', 256)
        x, y = get_batch(train_data, config.batch_size, block_size, config.device)
        
        # Forward pass (AbacusTransformer returns logits, loss)
        logits, loss = model(x, labels=y)
        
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
                wandb.log({'iter': iter_num, 'train/loss': loss.item(), 'train/lr': lr})
        
        # Evaluation
        if iter_num % config.eval_interval == 0 and iter_num > 0:
            print(f"\nEvaluating at iteration {iter_num}...")
            val_loss, val_acc = evaluate_abacus_model(
                model, val_data, config, tokenizer, num_batches=config.eval_iters
            )
            
            print(f"Validation - Loss: {val_loss:.4f}, Exact Match Acc: {val_acc:.4f}")
            
            if config.wandb_log:
                wandb.log({'iter': iter_num, 'val/loss': val_loss, 'val/exact_match_acc': val_acc})
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                save_path = os.path.join(config.model_dir, f"{experiment_name}_best.pt")
                torch.save({'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
                            'iter_num': iter_num, 'val_acc': val_acc, 'val_loss': val_loss, 'config': vars(config)},
                           save_path)
                print(f"✓ Saved best model (acc={val_acc:.4f}) to {save_path}")
            
            # EARLY STOPPING
            if val_acc >= 0.92:
                print(f"\n🎉 Reached target accuracy {val_acc:.4f} >= 0.92! Stopping early.")
                break
            
            model.train()
        
        iter_num += 1
    
    print(f"\nTraining complete! Best validation accuracy: {best_val_acc:.4f}")
    wandb.finish()
    
    return model, best_val_acc


def evaluate_abacus_model(model, data: torch.Tensor, config, tokenizer, num_batches: int = 100):
    """Evaluate abacus model, calculating both loss and exact match accuracy."""
    model.eval()
    total_loss = 0
    
    block_size = getattr(config, 'block_size', 256)
    
    with torch.no_grad():
        for _ in range(num_batches):
            x, y = get_batch(data, config.batch_size, block_size, config.device)
            logits, loss = model(x, labels=y)
            total_loss += loss.item()
    
    avg_loss = total_loss / num_batches
    exact_match_acc = evaluate_abacus_exact_match(model, data, tokenizer, config)
    
    model.train()
    return avg_loss, exact_match_acc


def evaluate_abacus_exact_match(model, data: torch.Tensor, tokenizer, config, num_problems: int = 100):
    """Evaluate exact match accuracy for the abacus model by generating sequences."""
    model.eval()
    
    data_text = tokenizer.decode(data.tolist())
    problems = [p.strip() for p in data_text.split('\n') if p.strip()]
    
    if len(problems) > num_problems:
        problems = random.sample(problems, num_problems)
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for problem in problems:
            if '=' not in problem: continue
            
            parts = problem.split('=')
            if len(parts) != 2: continue
            
            input_part, expected_output = parts[0] + '=', parts[1]
            
            try:
                input_ids = tokenizer.encode(input_part)
                input_tensor = torch.tensor([input_ids], dtype=torch.long, device=config.device)
                
                max_len = len(expected_output) + 5
                output = model.generate(input_tensor, max_len, temperature=0.0, top_k=1)
                
                generated_ids = output[0, len(input_ids):].tolist()
                generated_text = tokenizer.decode(generated_ids)
                
                generated_clean = generated_text
                for stop_char in ['$', '\n']:
                    if stop_char in generated_clean:
                        generated_clean = generated_clean.split(stop_char)[0]
                        break
                generated_clean = generated_clean.strip()
                
                expected_clean = expected_output.replace('$', '').strip()
                
                if generated_clean == expected_clean:
                    correct += 1
                total += 1
            except Exception:
                pass
    
    model.train()
    return correct / total if total > 0 else 0.0


def train_with_custom_dataset_abacus(
    config: TrainingConfig,
    train_dataset,
    val_dataset,
    experiment_name: str = "custom_abacus_training"
):
    """Wrapper to train abacus model with custom ArithmeticDataset objects."""
    
    train_text = train_dataset.to_text()
    val_text = val_dataset.to_text()
    
    tokenizer = CharTokenizer.from_data(train_text)
    
    train_ids = tokenizer.encode(train_text)
    val_ids = tokenizer.encode(val_text)
    
    train_data = torch.tensor(train_ids, dtype=torch.long)
    val_data = torch.tensor(val_ids, dtype=torch.long)
    
    return train_abacus(
        config,
        experiment_name=experiment_name,
        train_data=train_data,
        val_data=val_data,
        tokenizer=tokenizer
    )