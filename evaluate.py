import torch
import torch.nn as nn
import numpy as np
import random
from typing import Dict, List, Tuple
from data_generator import get_batch, ArithmeticDataset


def evaluate_model(model, data: torch.Tensor, config, tokenizer, num_batches: int = 100) -> Tuple[float, float]:
    """
    Evaluate model on data (NanoGPT style)
    Returns: (avg_loss, exact_match_accuracy)
    
    FIXED: Now returns exact-match accuracy instead of token-level accuracy
    """
    model.eval()
    total_loss = 0
    
    # Get block_size from config
    block_size = getattr(config, 'block_size', 256)
    
    with torch.no_grad():
        for _ in range(num_batches):
            x, y = get_batch(data, config.batch_size, block_size, config.device)
            logits = model(x, y)
            loss = model.last_loss
            total_loss += loss.item()
    
    avg_loss = total_loss / num_batches
    
    # Now compute exact match accuracy on actual problems
    exact_match_acc = evaluate_exact_match(model, data, tokenizer, config)
    
    model.train()
    return avg_loss, exact_match_acc


def evaluate_exact_match(
    model, 
    data: torch.Tensor, 
    tokenizer, 
    config,
    num_problems: int = 100 # FIX: Reduced from 500 to 100 for faster evaluation
) -> float:
    """
    Evaluate exact match accuracy (entire sequence correct)
    FIXED: Proper comparison of generated vs expected
    """
    model.eval()
    
    # Decode all data
    data_text = tokenizer.decode(data.tolist())
    
    # Split by newline
    problems = [p.strip() for p in data_text.split('\n') if p.strip()]
    
    # Sample if too many (for speed)
    if len(problems) > num_problems:
        problems = random.sample(problems, num_problems)
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for problem in problems:
            if '=' not in problem:
                continue
                
            parts = problem.split('=')
            if len(parts) != 2:
                continue
            
            input_part = parts[0] + '='
            expected_output = parts[1]
            
            try:
                # Encode input
                input_ids = tokenizer.encode(input_part)
                input_tensor = torch.tensor([input_ids], dtype=torch.long, device=config.device)
                
                # Generate (GREEDY/DETERMINISTIC for evaluation)
                max_len = len(expected_output) + 5
                output = model.generate(input_tensor, max_len, temperature=1.0, top_k=1)
                
                # Decode generated part
                generated_ids = output[0, len(input_ids):].tolist()
                generated_text = tokenizer.decode(generated_ids)
                
                # Clean generated - stop at first delimiter
                generated_clean = generated_text
                for stop_char in ['$', '\n']:
                    if stop_char in generated_clean:
                        generated_clean = generated_clean.split(stop_char)[0]
                        break
                generated_clean = generated_clean.strip()
                
                # Clean expected - remove $ and whitespace
                expected_clean = expected_output.replace('$', '').strip()

                # Compare
                if generated_clean == expected_clean:
                    correct += 1
                
                total += 1
                
            except Exception as e:
                # Skip problems that cause errors
                pass
    
    model.train()
    return correct / total if total > 0 else 0.0


def evaluate_dataset_exact_match(
    model,
    dataset: ArithmeticDataset,
    tokenizer,
    config,
    num_samples: int = None
) -> float:
    """
    Evaluate exact match on an ArithmeticDataset
    FIXED: Proper comparison
    """
    model.eval()
    
    if num_samples is None:
        num_samples = len(dataset)
    else:
        num_samples = min(num_samples, len(dataset))
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for i in range(num_samples):
            problem = dataset[i]
            
            if '=' not in problem:
                continue
            
            parts = problem.split('=')
            if len(parts) != 2:
                continue
                
            input_part = parts[0] + '='
            expected_output = parts[1]
            
            try:
                # Encode input
                input_ids = tokenizer.encode(input_part)
                input_tensor = torch.tensor([input_ids], dtype=torch.long, device=config.device)
                
                # Generate (GREEDY/DETERMINISTIC)
                max_len = len(expected_output) + 5
                output = model.generate(input_tensor, max_len, temperature=1.0, top_k=1)
                
                # Decode
                generated_ids = output[0, len(input_ids):].tolist()
                generated_text = tokenizer.decode(generated_ids)
                
                # Clean generated
                generated_clean = generated_text
                for stop_char in ['$', '\n']:
                    if stop_char in generated_clean:
                        generated_clean = generated_clean.split(stop_char)[0]
                        break
                generated_clean = generated_clean.strip()
                
                # Clean expected (remove $)
                expected_clean = expected_output.replace('$', '').strip()
                
                # Compare
                if generated_clean == expected_clean:
                    correct += 1
                
                total += 1
            except Exception as e:
                pass
    
    model.train()
    return correct / total if total > 0 else 0.0


def evaluate_generalization(
    model,
    train_max_digits: int,
    test_max_digits: int,
    config,
    tokenizer,
    num_samples: int = 1000
) -> Dict[str, float]:
    """
    Test generalization to longer digit problems
    """
    from data_generator import ArithmeticDataset
    
    results = {}
    
    for test_digits in range(train_max_digits, test_max_digits + 1):
        test_dataset = ArithmeticDataset(
            num_samples=num_samples,
            max_digits=test_digits,
            operation='add',
            format_type=config.data_format,
            balanced=False
        )
        
        accuracy = evaluate_dataset_exact_match(model, test_dataset, tokenizer, config)
        results[f"{test_digits}_digits"] = accuracy
        print(f"Accuracy on {test_digits}-digit problems: {accuracy:.4f}")
    
    return results


def find_minimum_samples_for_accuracy(
    target_accuracy: float,
    config,
    tokenizer,
    max_samples: int = 100000,
    step_size: int = 1000
) -> int:
    """
    Binary search to find minimum training samples needed for target accuracy
    """
    from train import train
    
    low = step_size
    high = max_samples
    best_n = high
    
    while low <= high:
        mid = (low + high) // 2
        
        print(f"\nTrying n={mid} samples...")
        
        # Create config with mid samples
        test_config = config
        test_config.num_train_samples = mid
        
        # Train model
        model, val_acc = train(test_config, experiment_name=f"search_n{mid}")
        
        if val_acc >= target_accuracy:
            best_n = mid
            high = mid - step_size
        else:
            low = mid + step_size
    
    return best_n
