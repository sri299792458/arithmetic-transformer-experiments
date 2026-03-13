import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional
import math


@dataclass
class ModelArgs:
    """Model architecture configuration - matches NanoGPT from the paper"""
    dim: int = 384              # n_embd: Embedding dimension
    n_layers: int = 6           # Number of transformer blocks
    n_heads: int = 6            # Number of attention heads
    n_kv_heads: Optional[int] = None  # For grouped-query attention
    vocab_size: int = 50        # Will be set by tokenizer
    hidden_dim: Optional[int] = None  # FFN hidden dim (will be 4*dim)
    multiple_of: int = 1
    norm_eps: float = 1e-5
    max_seq_len: int = 256      # block_size: Context length
    dropout: float = 0.2        # Dropout rate
    bias: bool = False          # Use bias in Linear and LayerNorm


class LayerNorm(nn.Module):
    """LayerNorm with optional bias (NanoGPT style)"""
    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention (NanoGPT style)"""
    def __init__(self, args: ModelArgs):
        super().__init__()
        assert args.dim % args.n_heads == 0
        
        self.n_heads = args.n_heads
        self.n_embd = args.dim
        self.dropout = args.dropout
        
        # Key, query, value projections
        self.c_attn = nn.Linear(args.dim, 3 * args.dim, bias=args.bias)
        # Output projection
        self.c_proj = nn.Linear(args.dim, args.dim, bias=args.bias)
        
        # Regularization
        self.attn_dropout = nn.Dropout(args.dropout)
        self.resid_dropout = nn.Dropout(args.dropout)
        
        # Causal mask
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(args.max_seq_len, args.max_seq_len))
            .view(1, 1, args.max_seq_len, args.max_seq_len)
        )
        
        # Store attention weights for visualization
        self.attn_weights = None

    def forward(self, x):
        B, T, C = x.size()

        # Calculate query, key, values for all heads
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)
        q = q.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)
        v = v.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)

        # Causal self-attention
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        
        self.attn_weights = att.detach()
        
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # Output projection
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):
    """Feed-forward network (NanoGPT style)"""
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.c_fc = nn.Linear(args.dim, 4 * args.dim, bias=args.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * args.dim, args.dim, bias=args.bias)
        self.dropout = nn.Dropout(args.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    """Transformer block (NanoGPT style)"""
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.ln_1 = LayerNorm(args.dim, bias=args.bias)
        self.attn = CausalSelfAttention(args)
        self.ln_2 = LayerNorm(args.dim, bias=args.bias)
        self.mlp = MLP(args)
        
        # Alias for compatibility
        self.attention = self.attn

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class Transformer(nn.Module):
    """
    Decoder-only Transformer (NanoGPT architecture)
    Matches the model from "Teaching Arithmetic to Small Transformers" paper
    """
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(args.vocab_size, args.dim),
            wpe=nn.Embedding(args.max_seq_len, args.dim),
            drop=nn.Dropout(args.dropout),
            h=nn.ModuleList([Block(args) for _ in range(args.n_layers)]),
            ln_f=LayerNorm(args.dim, bias=args.bias),
        ))
        self.lm_head = nn.Linear(args.dim, args.vocab_size, bias=False)
        
        # Weight tying
        self.transformer.wte.weight = self.lm_head.weight
        
        # Aliases for compatibility
        self.layers = self.transformer.h
        self.vocab_size = args.vocab_size
        self.n_layers = args.n_layers
        
        # Loss storage
        self.last_loss = None

        # Initialize weights
        self.apply(self._init_weights)
        # Special scaled init for residual projections
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * args.n_layers))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """
        Forward pass with optional loss computation
        
        Args:
            idx: (batch, seq_len) input token ids
            targets: (batch, seq_len) target token ids for loss computation
            
        Returns:
            logits: (batch, seq_len, vocab_size) output logits
        """
        device = idx.device
        b, t = idx.size()
        assert t <= self.args.max_seq_len, f"Cannot forward sequence of length {t}, block size is only {self.args.max_seq_len}"
        
        pos = torch.arange(0, t, dtype=torch.long, device=device)

        # Forward the model
        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        x = self.transformer.drop(tok_emb + pos_emb)
        
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)

        if targets is not None:
            # Calculate loss
            logits = self.lm_head(x)
            # FIXED: Simple cross-entropy, no padding logic needed
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            self.last_loss = loss
        else:
            # Inference: only forward lm_head on last position
            logits = self.lm_head(x[:, [-1], :])
            self.last_loss = None

        return logits

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        """
        Configure optimizer with weight decay
        """
        # Separate parameters for weight decay
        decay = set()
        no_decay = set()
        whitelist_weight_modules = (torch.nn.Linear, )
        blacklist_weight_modules = (torch.nn.LayerNorm, LayerNorm, torch.nn.Embedding)
        
        for mn, m in self.named_modules():
            for pn, p in m.named_parameters():
                fpn = '%s.%s' % (mn, pn) if mn else pn
                
                if pn.endswith('bias'):
                    no_decay.add(fpn)
                elif pn.endswith('weight') and isinstance(m, whitelist_weight_modules):
                    decay.add(fpn)
                elif pn.endswith('weight') and isinstance(m, blacklist_weight_modules):
                    no_decay.add(fpn)

        # Validate
        param_dict = {pn: p for pn, p in self.named_parameters()}
        inter_params = decay & no_decay
        union_params = decay | no_decay
        assert len(inter_params) == 0, f"parameters {str(inter_params)} made it into both decay/no_decay sets!"
        assert len(param_dict.keys() - union_params) == 0, f"parameters {str(param_dict.keys() - union_params)} were not separated into either decay/no_decay set!"

        # Create optimizer
        optim_groups = [
            {"params": [param_dict[pn] for pn in sorted(list(decay))], "weight_decay": weight_decay},
            {"params": [param_dict[pn] for pn in sorted(list(no_decay))], "weight_decay": 0.0},
        ]
        
        use_fused = (device_type == 'cuda') and ('fused' in torch.optim.AdamW.__doc__)
        print(f"using fused AdamW: {use_fused}")
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, fused=use_fused)
        return optimizer

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Generate text autoregressively
        
        Args:
            idx: Input token indices [batch, seq_len]
            max_new_tokens: Number of tokens to generate
            temperature: Sampling temperature. Use 1.0 for sampling, 
                        or a small value like 0.8 for less randomness.
                        For greedy (deterministic), use top_k=1 instead.
            top_k: If set to 1, does greedy decoding (deterministic)
        """
        for _ in range(max_new_tokens):
            # Crop context if needed
            idx_cond = idx if idx.size(1) <= self.args.max_seq_len else idx[:, -self.args.max_seq_len:]
            
            # Forward
            logits = self(idx_cond)
            logits = logits[:, -1, :]
            
            # Greedy decoding (deterministic)
            if top_k == 1:
                idx_next = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                # Scale by temperature (must be > 0)
                if temperature <= 0:
                    temperature = 1.0  # Fallback to sampling
                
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