"""
Configuration classes for training and model architecture
Matches the "Teaching Arithmetic to Small Transformers" paper specifications
"""
import torch
from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelArgs:
    """
    Model architecture configuration
    Matches NanoGPT from "Teaching Arithmetic to Small Transformers" paper
    Default parameters: n_layer=6, n_head=6, n_embd=384, dropout=0.2, block_size=256
    """
    # Model architecture
    dim: int = 384              # n_embd: Embedding dimension
    n_layers: int = 6           # Number of transformer blocks
    n_heads: int = 6            # Number of attention heads
    n_kv_heads: Optional[int] = None  # For grouped-query attention (None = same as n_heads)
    vocab_size: int = 50        # Will be set by tokenizer based on dataset
    hidden_dim: Optional[int] = None  # FFN hidden dim (computed as 4*dim)
    multiple_of: int = 1        # No constraint in NanoGPT
    norm_eps: float = 1e-5      # LayerNorm epsilon
    max_seq_len: int = 256      # block_size: Maximum context length
    dropout: float = 0.2        # Dropout rate (paper uses 0.2)
    bias: bool = False          # Use bias in Linear and LayerNorm (False in NanoGPT)


@dataclass
class TrainingConfig:
    """
    Training configuration
    Matches hyperparameters from "Teaching Arithmetic to Small Transformers" paper
    """
    # Data settings
    data_format: str = 'reverse'  # 'plain', 'reverse', 'scratchpad'
    max_digits: int = 3          # Number of digits in operands
    num_train_samples: int = 10000
    num_val_samples: int = 1000
    num_test_samples: int = 2000
    balanced_sampling: bool = True  # Balance across digit lengths
    
    # Training hyperparameters (from paper's config)
    batch_size: int = 256        # Paper uses 256
    learning_rate: float = 1e-3  # Paper uses 1e-3
    weight_decay: float = 0.1    # Weight decay coefficient
    max_iters: int = 3000       # Total training iterations
    eval_interval: int = 250     # Evaluate every 250 iterations
    eval_iters: int = 200        # Number of iterations to estimate eval loss
    
    # Optimization
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    warmup_iters: int = 100      # Learning rate warmup
    lr_decay_iters: int = 3000  # Should match max_iters for cosine decay
    min_lr: float = 1e-4         # Minimum learning rate (1e-3 / 10)
    
    # Adam optimizer parameters
    beta1: float = 0.9
    beta2: float = 0.99          # Paper uses 0.99
    
    # Model parameters (should match ModelArgs)
    block_size: int = 256        # Context length (same as max_seq_len)
    dropout: float = 0.2         # Dropout rate
    
    # Device
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Logging
    log_interval: int = 10       # Log every 10 iterations
    save_interval: int = 500     # Save checkpoint every 500 iterations
    always_save_checkpoint: bool = False
    
    # Paths
    data_dir: str = './data'
    model_dir: str = './models'
    log_dir: str = './logs'
    
    # WandB logging (optional)
    wandb_log: bool = True
    wandb_project: str = 'arithmetic-llm_3'
    wandb_run_name: str = 'addition'
    
    def __post_init__(self):
        """Set min_lr if not specified"""
        if self.min_lr is None:
            self.min_lr = self.learning_rate / 10