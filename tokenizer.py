"""
Character-level tokenizer - matches "Teaching Arithmetic to Small Transformers" paper
Simple character-level tokenization as used in NanoGPT
"""
from typing import List


class CharTokenizer:
    """
    Character-level tokenizer for arithmetic expressions
    Matches the tokenization approach from the paper
    """
    def __init__(self, chars=None):
        """
        Initialize tokenizer with character vocabulary
        
        Args:
            chars: Optional string of characters to include in vocabulary.
                   If None, uses default arithmetic characters.
        """
        if chars is None:
            # Default vocabulary for arithmetic
            # Includes: digits 0-9, operators (+, -, *, /), special chars (=, space, etc.)
            chars = "0123456789+-*/=().^ $\n"
        
        # Create vocabulary mapping
        self.chars = sorted(list(set(chars)))
        self.vocab_size = len(self.chars)
        
        # Character to index mapping
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        # Index to character mapping
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
        
        # For compatibility with other code
        self.vocab = self.stoi
        self.inv_vocab = self.itos
    
    def encode(self, text: str) -> List[int]:
        """
        Encode text to token IDs
        
        Args:
            text: Input string to encode
            
        Returns:
            List of token IDs
        """
        # Check for unknown characters
        unknown_chars = [c for c in text if c not in self.stoi]
        if unknown_chars:
            raise ValueError(f"Unknown characters in text: {set(unknown_chars)}")
        
        return [self.stoi[c] for c in text]
    
    def decode(self, ids: List[int]) -> str:
        """
        Decode token IDs to text
        
        Args:
            ids: List of token IDs
            
        Returns:
            Decoded string
        """
        return ''.join([self.itos[i] for i in ids if i in self.itos])
    
    @classmethod
    def from_data(cls, data: str):
        """
        Create tokenizer from data (extract unique characters)
        This matches the paper's approach of using characters from the dataset
        
        Args:
            data: String containing all training data
            
        Returns:
            CharTokenizer with vocabulary from data
        """
        chars = sorted(list(set(data)))
        return cls(chars=''.join(chars))
    
    def __repr__(self) -> str:
        return f"CharTokenizer(vocab_size={self.vocab_size}, chars='{self.chars}')"
    
    def __len__(self) -> int:
        return self.vocab_size