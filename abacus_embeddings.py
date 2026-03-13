"""
Abacus Embeddings Implementation
Based on "Transformers Can Do Arithmetic with the Right Embeddings"
McLeish et al., NeurIPS 2024

GitHub: https://github.com/mcleish7/arithmetic
Paper: https://arxiv.org/abs/2405.17399
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class AbacusEmbeddings(nn.Module):
    """
    Abacus Embeddings: Learned embeddings reused for each digit.
    
    Key insight: Digits of the same significance (position relative to start of number)
    get the same positional embedding, allowing the model to align digits for arithmetic.
    
    CRITICAL: Integers must be REVERSED (LSB-first) for this to work correctly!
    Example: 123 + 456 = 579 becomes "321+654=975"
    
    Args:
        digit_tokens (list): Token IDs for digits 0-9
        embedding_dim (int): Dimension to embed into
        max_seq_length (int): Maximum number of embeddings that can be trained
        max_k (int): Maximum random offset during training (default 99)
    """
    
    def __init__(
        self, 
        digit_tokens: List[int],
        embedding_dim: int,
        max_seq_length: int = 256,
        max_k: int = 99
    ):
        super().__init__()
        
        # Learned positional embeddings for each digit position
        self.embedding = nn.Embedding(max_seq_length, embedding_dim)
        
        # Register digit tokens as buffer (not trainable)
        self.register_buffer("digits", torch.tensor(digit_tokens), persistent=False)
        
        self.max_k = max_k
        self.max_seq_length = max_seq_length
        self.embedding_dim = embedding_dim
    
    def helper(self, mask: torch.Tensor, device: torch.device) -> torch.Tensor:
        """
        Converts a binary mask of digit locations into spans of consecutive digits.
        
        Args:
            mask: Boolean tensor [batch_size, seq_len] where True = digit token
            
        Returns:
            indices: Tensor [batch_size, seq_len] with positional indices for each digit
        """
        batch_size, seq_len = mask.shape
        
        # Create shifted mask to detect changes from 0->1 (start of number)
        shifted_mask = torch.cat([
            torch.zeros(batch_size, 1, dtype=torch.bool, device=device),
            mask[:, :-1]
        ], dim=1)
        
        # Detect starts of new numbers (0->1 transition)
        starts = (~shifted_mask) & mask
        
        # Cumulative sum of starts gives a unique ID for each number span
        span_ids = torch.cumsum(starts.long(), dim=1)
        
        # For each span, compute position within that span
        # Reset counter at start of each new number
        positions = torch.zeros_like(span_ids)
        
        for b in range(batch_size):
            # Get span IDs for this batch item
            batch_span_ids = span_ids[b]
            batch_mask = mask[b]
            
            # For each unique span
            unique_spans = torch.unique(batch_span_ids[batch_mask])
            
            for span_id in unique_spans:
                if span_id == 0:  # Skip non-digit regions
                    continue
                    
                # Find positions in this span
                span_mask = (batch_span_ids == span_id) & batch_mask
                span_positions = torch.arange(
                    span_mask.sum(), 
                    device=device, 
                    dtype=torch.long
                )
                
                # Assign consecutive positions (0, 1, 2, ...)
                positions[b, span_mask] = span_positions
        
        return positions
    
    def forward(
        self, 
        input_ids: torch.Tensor, 
        k: Optional[int] = None
    ) -> torch.Tensor:
        """
        Apply Abacus Embeddings to input tokens.
        
        Args:
            input_ids: Token IDs [batch_size, seq_len]
            k: Random offset (if None, will be sampled during training or set to 0 for eval)
            
        Returns:
            embeddings: Abacus positional embeddings [batch_size, seq_len, embedding_dim]
        """
        device = input_ids.device
        batch_size, seq_len = input_ids.shape
        
        # Create mask for digit tokens
        # True where token is a digit (0-9)
        mask = torch.isin(input_ids, self.digits)
        
        # Get positional indices for each digit
        positions = self.helper(mask, device)
        
        # Apply random offset during training for length generalization
        if self.training and k is None:
            # Sample random k from [0, max_k] - SAME for entire batch
            k = torch.randint(0, self.max_k + 1, (1,), device=device).item()
        elif k is None:
            # At test time, start from position 0 (no offset)
            k = 0
        
        # Add offset to positions (only for digits)
        positions = positions + k
        
        # Clamp positions to valid range
        positions = torch.clamp(positions, 0, self.max_seq_length - 1)
        
        # Get embeddings (will be zero for non-digit positions)
        embeddings = self.embedding(positions)
        
        # Mask out non-digit positions
        embeddings = embeddings * mask.unsqueeze(-1).float()
        
        return embeddings


class TransformerBlock(nn.Module):
    """Single transformer decoder block with causal attention"""
    
    def __init__(self, embedding_dim: int, num_heads: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        
        self.ln1 = nn.LayerNorm(embedding_dim)
        self.attn = CausalSelfAttention(embedding_dim, num_heads, dropout)
        self.ln2 = nn.LayerNorm(embedding_dim)
        self.ff = FeedForward(embedding_dim, ff_dim, dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm architecture
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention"""
    
    def __init__(self, embedding_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        
        assert embedding_dim % num_heads == 0
        
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        
        self.qkv = nn.Linear(embedding_dim, 3 * embedding_dim)
        self.proj = nn.Linear(embedding_dim, embedding_dim)
        
        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)
        
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(256, 256)).view(1, 1, 256, 256),
            persistent=False
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, embedding_dim = x.shape
        
        # Compute Q, K, V
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        
        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention with causal mask
        attn_scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_scores = attn_scores.masked_fill(
            self.causal_mask[:, :, :seq_len, :seq_len] == 0,
            float('-inf')
        )
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)
        
        # Apply attention to values
        out = attn_probs @ v
        
        # Reshape and project
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, embedding_dim)
        out = self.proj_dropout(self.proj(out))
        
        return out


class FeedForward(nn.Module):
    """Position-wise feed-forward network"""
    
    def __init__(self, embedding_dim: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        
        self.fc1 = nn.Linear(embedding_dim, ff_dim)
        self.fc2 = nn.Linear(ff_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class AbacusTransformer(nn.Module):
    """
    Transformer with Abacus Embeddings for arithmetic tasks.
    
    Architecture matches the baseline NanoGPT model:
    - embedding_dim: 384
    - num_layers: 6
    - num_heads: 6
    - ff_dim: 1536 (4 * 384)
    - dropout: 0.2
    """
    
    def __init__(
        self,
        vocab_size: int,
        digit_tokens: List[int],
        embedding_dim: int = 384,
        num_layers: int = 6,
        num_heads: int = 6,
        ff_dim: int = 1536,
        max_seq_length: int = 256,
        dropout: float = 0.2,
        max_k: int = 99,
        use_abacus: bool = True
    ):
        super().__init__()
        
        # Token embeddings
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # Abacus Embeddings
        self.use_abacus = use_abacus
        if use_abacus:
            self.abacus_embedding = AbacusEmbeddings(
                digit_tokens=digit_tokens,
                embedding_dim=embedding_dim,
                max_seq_length=max_seq_length,
                max_k=max_k
            )
        
        # Standard positional embeddings
        self.pos_embedding = nn.Embedding(max_seq_length, embedding_dim)
        
        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerBlock(embedding_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])
        
        # Output projection
        self.ln_f = nn.LayerNorm(embedding_dim)
        self.output = nn.Linear(embedding_dim, vocab_size, bias=False)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Store for compatibility
        self.vocab_size = vocab_size
        self.max_seq_length = max_seq_length
        self.n_layers = num_layers
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize weights"""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
    
    def forward(
        self, 
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None
    ):
        """
        Forward pass with Abacus Embeddings.
        
        Args:
            input_ids: [batch_size, seq_len]
            labels: [batch_size, seq_len] for loss computation
            
        Returns:
            logits: [batch_size, seq_len, vocab_size]
            loss: scalar tensor if labels provided, else None
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # Token embeddings
        x = self.token_embedding(input_ids)
        
        # Add standard positional embeddings
        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        x = x + self.pos_embedding(positions)
        
        # Add Abacus Embeddings (for digits only)
        if self.use_abacus:
            abacus_emb = self.abacus_embedding(input_ids)
            x = x + abacus_emb
        
        x = self.dropout(x)
        
        # Apply transformer layers
        for layer in self.layers:
            x = layer(x)
        
        # Final layer norm and output
        x = self.ln_f(x)
        
        # Compute logits based on whether we have targets
        if labels is not None:
            # Training: compute full sequence logits
            logits = self.output(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1)
            )
            # Store loss for compatibility with baseline
            self.last_loss = loss
        else:
            # Inference: only compute last position
            logits = self.output(x[:, [-1], :])
            loss = None
            self.last_loss = None
        
        return logits, loss
    
    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Generate text autoregressively (compatible with baseline Transformer).
        
        Args:
            idx: Input token indices [batch, seq_len]
            max_new_tokens: Number of tokens to generate
            temperature: Sampling temperature
            top_k: If set to 1, does greedy decoding (deterministic)
        
        Returns:
            Generated token indices [batch, seq_len + max_new_tokens]
        """
        for _ in range(max_new_tokens):
            # Crop context if needed
            idx_cond = idx if idx.size(1) <= self.max_seq_length else idx[:, -self.max_seq_length:]
            
            # Forward pass (returns logits, loss)
            logits, _ = self(idx_cond, labels=None)
            logits = logits[:, -1, :]  # Get last position
            
            # Greedy decoding (deterministic)
            if top_k == 1:
                idx_next = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                # Scale by temperature
                if temperature <= 0:
                    temperature = 1.0
                
                logits = logits / temperature
                
                # Optional top-k sampling
                if top_k is not None and top_k > 1:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float('Inf')
                
                # Sample
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
            
            # Append
            idx = torch.cat((idx, idx_next), dim=1)
        
        return idx