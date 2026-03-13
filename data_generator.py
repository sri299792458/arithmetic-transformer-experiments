import torch
import random
import numpy as np
from typing import List, Tuple

from tokenizer import CharTokenizer


class ArithmeticDataset:
    """
    Generate arithmetic problems in various formats
    Supports: addition, subtraction, custom operations
    
    AUTOMATIC CONSTRAINTS (Option 3):
    - Addition: No constraints (can overflow, always non-negative)
    - Subtraction: Automatically ensures a ≥ b (non-negative results)
    - Custom (a#b = ab-a-b): Automatically ensures a,b ≥ 2 (non-negative results)
    
    FIXED: Reverse format now correctly reverses ALL numbers (not just result)
    FIXED: Better borrow/carry forcing for balanced sampling
    """
    def __init__(
        self,
        num_samples: int = 10000,
        max_digits: int = 3,
        operation: str = 'add',
        format_type: str = 'reverse',
        balanced: bool = True,
        coverage: float = 1.0,
        seed: int = 42
    ):
        self.num_samples = num_samples
        self.max_digits = max_digits
        self.operation = operation
        self.format_type = format_type
        self.balanced = balanced
        self.coverage = coverage
        
        random.seed(seed)
        np.random.seed(seed)
        
        # Generate all problems upfront for reproducibility
        self.problems = self._generate_problems()
    
    def _generate_problems(self) -> List[Tuple[int, int, int]]:
        """Generate list of (a, b, result) tuples with automatic constraints"""
        problems = []
        max_val = 10 ** self.max_digits
        
        if self.balanced:
            # Balanced sampling across digit lengths
            for num_digits in range(1, self.max_digits + 1):
                samples_per_length = self.num_samples // self.max_digits
                
                for _ in range(samples_per_length):
                    if self.operation == 'add':
                        # Addition: No constraints needed
                        a, b = self._generate_addition_pair(num_digits)
                    elif self.operation == 'sub':
                        # Subtraction: Ensure a ≥ b (non-negative)
                        a, b = self._generate_subtraction_pair(num_digits)
                    elif self.operation == 'custom':
                        # Custom: Ensure a, b ≥ 2 (non-negative)
                        a, b = self._generate_custom_pair(num_digits)
                    else:
                        raise ValueError(f"Unknown operation: {self.operation}")
                    
                    result = self._compute_result(a, b)
                    
                    # Safety check: Ensure non-negative result
                    if result < 0:
                        print(f"Warning: Negative result {result} for {a} {self.operation} {b}")
                        continue
                    
                    problems.append((a, b, result))
        else:
            # Uniform random sampling with operation-specific constraints
            for _ in range(self.num_samples):
                if self.operation == 'add':
                    a = random.randint(0, max_val - 1)
                    b = random.randint(0, max_val - 1)
                elif self.operation == 'sub':
                    # Ensure a ≥ b
                    a = random.randint(0, max_val - 1)
                    b = random.randint(0, a)  # b ≤ a
                elif self.operation == 'custom':
                    # Ensure both ≥ 2
                    min_val_custom = max(2, 10 ** (self.max_digits - 1)) if self.max_digits > 1 else 2
                    a = random.randint(2, max_val - 1)
                    b = random.randint(2, max_val - 1)
                else:
                    raise ValueError(f"Unknown operation: {self.operation}")
                
                result = self._compute_result(a, b)
                
                # Safety check
                if result < 0:
                    continue
                
                problems.append((a, b, result))
        
        # Apply coverage filter
        if self.coverage < 1.0:
            num_keep = int(len(problems) * self.coverage)
            problems = random.sample(problems, num_keep)
        
        return problems
    
    def _generate_addition_pair(self, num_digits: int) -> Tuple[int, int]:
        """
        Generate addition pair with enhanced carry forcing.
        """
        if num_digits == 1:
            a = random.randint(0, 9)
            b = random.randint(0, 9)
        else:
            min_val = 10 ** (num_digits - 1)
            max_val_digit = 10 ** num_digits - 1
            
            # 50% chance of forcing carry in at least one position
            if random.random() < 0.5:
                # Generate a
                a = random.randint(min_val, max_val_digit)
                
                # Force carry: Make sum of at least one digit position ≥ 10
                a_ones = a % 10
                
                # FIXED: Handle all cases correctly
                if a_ones >= 5:
                    # Already high, high natural chance of carry
                    b_ones = random.randint(5, 9)
                elif a_ones > 0:
                    # Can force carry: need b_ones ≥ (10 - a_ones)
                    min_for_carry = 10 - a_ones
                    b_ones = random.randint(min_for_carry, 9)
                else:
                    # a_ones = 0, can't force single-digit carry
                    # Just pick random
                    b_ones = random.randint(0, 9)
                
                # Generate rest of b normally
                b_rest = random.randint(min_val // 10, max_val_digit // 10)
                b = b_rest * 10 + b_ones
            else:
                # Normal generation
                a = random.randint(min_val, max_val_digit)
                b = random.randint(min_val, max_val_digit)
        
        return a, b
    
    def _generate_subtraction_pair(self, num_digits: int) -> Tuple[int, int]:
        """
        Generate subtraction pair ensuring a ≥ b (non-negative result).
        Enhanced to force borrow scenarios 50% of the time.
        FIXED: Ensures b ≤ a even when forcing borrows.
        """
        if num_digits == 1:
            a = random.randint(0, 9)
            b = random.randint(0, a)  # b ≤ a
        else:
            min_val = 10 ** (num_digits - 1)
            max_val_digit = 10 ** num_digits - 1
            
            # Generate a first
            a = random.randint(min_val, max_val_digit)
            
            # 50% chance of forcing borrow
            if random.random() < 0.5:
                # Try to force borrow: make b_ones > a_ones
                a_ones = a % 10
                a_tens_up = a // 10  # Everything except ones digit
                
                if a_ones < 9 and a_tens_up > 0:
                    # Can force borrow: pick b_ones > a_ones
                    b_ones = random.randint(a_ones + 1, 9)
                    # Now ensure b ≤ a overall
                    # Since b_ones > a_ones, we need b_tens_up < a_tens_up
                    # Maximum b_tens_up to ensure b ≤ a:
                    # b = b_tens_up * 10 + b_ones
                    # We need: b_tens_up * 10 + b_ones ≤ a_tens_up * 10 + a_ones
                    # So: b_tens_up ≤ a_tens_up - 1 (since b_ones > a_ones)
                    max_b_tens_up = a_tens_up - 1
                    
                    if max_b_tens_up >= min_val // 10:
                        # Can satisfy both constraints
                        b_tens_up = random.randint(min_val // 10, max_b_tens_up)
                        b = b_tens_up * 10 + b_ones
                    else:
                        # Can't force borrow while maintaining b ≤ a
                        # Just pick random b ≤ a
                        b = random.randint(0, a)
                else:
                    # Can't force borrow (a_ones = 9 or a is too small)
                    b = random.randint(0, a)
            else:
                # Normal generation: random b ≤ a
                b = random.randint(0, a)
        
        return a, b
    
    def _generate_custom_pair(self, num_digits: int) -> Tuple[int, int]:
        """
        Generate custom operation pair ensuring a, b ≥ 2 (non-negative result).
        
        Custom operation: a # b = (a * b) - (a + b) = (a-1)(b-1) - 1
        For non-negative: (a-1)(b-1) ≥ 1, requires a ≥ 2 AND b ≥ 2
        """
        if num_digits == 1:
            # For 1-digit: a, b ∈ [2, 9]
            a = random.randint(2, 9)
            b = random.randint(2, 9)
        else:
            min_val = 10 ** (num_digits - 1)
            max_val_digit = 10 ** num_digits - 1
            
            # Ensure minimum value is at least 2
            min_val_safe = max(2, min_val)
            
            # 50% chance of both being large (similar to addition/subtraction forcing)
            if random.random() < 0.5:
                a = random.randint(min_val_safe, max_val_digit)
                b = random.randint(min_val_safe, max_val_digit)
            else:
                a = random.randint(2, max_val_digit)
                b = random.randint(2, max_val_digit)
        
        return a, b
    
    def _compute_result(self, a: int, b: int) -> int:
        """Compute result based on operation"""
        if self.operation == 'add':
            return a + b
        elif self.operation == 'sub':
            return a - b
        elif self.operation == 'custom':
            # Custom operation: a # b = (a * b) - (a + b)
            return (a * b) - (a + b)
        else:
            raise ValueError(f"Unknown operation: {self.operation}")
    
    def _format_problem(self, a: int, b: int, result: int) -> str:
        """Format problem according to specified format"""
        op_symbol = '+' if self.operation == 'add' else '-' if self.operation == 'sub' else '#'
        
        if self.format_type == 'plain':
            # Standard format: 123+456=579
            return f"{a}{op_symbol}{b}={result}"
        
        elif self.format_type == 'reverse':
            # FIXED: Reverse ALL numbers (LSB first) for abacus embeddings
            # Example: 123+456=579 becomes $321+654=975$
            a_rev = str(a)[::-1]
            b_rev = str(b)[::-1]
            result_rev = str(result)[::-1]
            return f"${a_rev}{op_symbol}{b_rev}={result_rev}$"
        
        elif self.format_type == 'scratchpad':
            # Simplified scratchpad with intermediate steps
            return self._generate_scratchpad(a, b, result, op_symbol)
        
        else:
            raise ValueError(f"Unknown format: {self.format_type}")
    
    def _generate_scratchpad(self, a: int, b: int, result: int, op: str) -> str:
        """Generate scratchpad format with intermediate steps"""
        a_str = str(a)[::-1]  # Reverse for LSB first
        b_str = str(b)[::-1]
        
        max_len = max(len(a_str), len(b_str))
        steps = []
        carry = 0
        
        for i in range(max_len + 1):  # +1 for final carry
            digit_a = int(a_str[i]) if i < len(a_str) else 0
            digit_b = int(b_str[i]) if i < len(b_str) else 0
            
            if op == '+':
                carry_in = carry
                total = digit_a + digit_b + carry_in
                digit_result = total % 10
                carry = total // 10
                
                if i < max_len or carry_in > 0:
                    steps.append(f"{digit_a}+{digit_b}+{carry_in}={digit_result}")
                
            elif op == '-':
                carry_in = carry
                if digit_a >= digit_b + carry_in:
                    digit_result = digit_a - digit_b - carry_in
                    carry = 0
                else:
                    digit_result = digit_a + 10 - digit_b - carry_in
                    carry = 1
                
                if i < max_len or carry_in > 0:
                    steps.append(f"{digit_a}-{digit_b}-{carry_in}={digit_result}")
        
        return f"{a}{op}{b};{';'.join(steps)};={result}"
    
    def __len__(self) -> int:
        return len(self.problems)
    
    def __getitem__(self, idx: int) -> str:
        a, b, result = self.problems[idx]
        return self._format_problem(a, b, result)
    
    def to_text(self) -> str:
        """Convert all problems to a single text string (NanoGPT style)"""
        return '\n'.join([self[i] for i in range(len(self))])


def create_dataloaders(config: "TrainingConfig"):
    """
    Create train, val, test data in NanoGPT style (no padding needed)
    Returns tensors of token IDs instead of DataLoaders
    """
    
    # Create datasets
    train_dataset = ArithmeticDataset(
        num_samples=config.num_train_samples,
        max_digits=config.max_digits,
        operation='add',
        format_type=config.data_format,
        balanced=config.balanced_sampling,
        seed=42
    )
    
    val_dataset = ArithmeticDataset(
        num_samples=config.num_val_samples,
        max_digits=config.max_digits,
        operation='add',
        format_type=config.data_format,
        balanced=False,
        seed=43
    )
    
    test_dataset = ArithmeticDataset(
        num_samples=config.num_test_samples,
        max_digits=config.max_digits,
        operation='add',
        format_type=config.data_format,
        balanced=False,
        seed=44
    )
    
    # Convert to text
    train_text = train_dataset.to_text()
    val_text = val_dataset.to_text()
    test_text = test_dataset.to_text()
    
    # Create tokenizer from training data
    tokenizer = CharTokenizer.from_data(train_text)
    
    # Tokenize (NanoGPT style - single long sequence)
    train_ids = tokenizer.encode(train_text)
    val_ids = tokenizer.encode(val_text)
    test_ids = tokenizer.encode(test_text)
    
    # Convert to tensors
    train_data = torch.tensor(train_ids, dtype=torch.long)
    val_data = torch.tensor(val_ids, dtype=torch.long)
    test_data = torch.tensor(test_ids, dtype=torch.long)
    
    return train_data, val_data, test_data, tokenizer


def get_batch(data: torch.Tensor, batch_size: int, block_size: int, device: str):
    """
    Get a batch of data (NanoGPT style)
    Samples random contiguous chunks of block_size length
    """
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+1+block_size] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y