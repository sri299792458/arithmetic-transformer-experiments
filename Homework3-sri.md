# Teaching Arithmetic to Small Transformers: An Empirical Study
**Team Name:** sri

  

**Team Member:** Srinivas Kantha Reddy

  

**GitHub ID:** sri299792458

  

**Email:** kanth042@umn.edu
## 1. Problem Statement

### Domain Context

This work investigates the sample efficiency, generalization capabilities, and architectural considerations for training small transformers on elementary arithmetic tasks.

### Data Source

We generate synthetic arithmetic datasets programmatically using a custom data generator (`data_generator.py`). The datasets consist of:

-   **Addition problems**: `a + b = c` where a, b ∈ [0, 10^n - 1]
-   **Subtraction problems**: `a - b = c` where a ≥ b (ensuring non-negative results)
-   **Custom operation**: `a # b = (a × b) - (a + b)` where a, b ≥ 2

Data is formatted in two ways:

1.  **Reverse format** (LSB-first): `$321+654=975$` 
2.  **Plain format**: `123+456=579`



### Goals and Success Criteria

1.  **Sample Efficiency**: Determine the minimum number of training samples required to achieve ≥x% (chosen x=92 here) exact-match accuracy for different digit ranges
2.  **Generalization**: Evaluate whether models can generalize to:
    -   Longer sequences (trained on n-digit, tested on m-digit where m > n)
    -   Unseen combinations (trained on subset of all possible pairs)
3.  **Transfer**: Investigate whether knowledge from addition can transfer to subtraction via fine-tuning
4.  **Robustness**: Measure performance degradation when irrelevant text is injected into training data
5.  **Architectural Improvements**: Explore Abacus Embeddings for improved length generalization

## 2. Importance of the Problem


Understanding how transformers learn arithmetic has several important implications:

1.  **Interpretability**: Arithmetic provides a controlled, interpretable domain to study how transformers acquire structured knowledge
2.  **Sample Efficiency**: Real-world applications require models that can learn from limited data, making sample efficiency studies crucial
3.  **Generalization**: Understanding when and why models fail to generalize helps identify architectural limitations



## 3. Existing Literature and Challenges

### Key References

**1. "Teaching Arithmetic to Small Transformers" (Lee et al., 2023)**

-   Introduced the reverse (LSB-first) format for better arithmetic learning
-   Showed that small transformers (6 layers, 384d) can learn arithmetic with proper data formatting
-   Identified that standard autoregressive models struggle with length generalization

**2. "Transformers Can Do Arithmetic with the Right Embeddings" (McLeish et al., NeurIPS 2024)**

-   Proposed Abacus Embeddings: learned positional embeddings that align digits of the same significance
-   Critical insight: digits at the same position relative to the start of a number share embeddings
-   Requires LSB-first format for proper alignment
-   Demonstrated improved length generalization compared to baseline transformers



### Gaps and Limitations to Address

1.  **Sample Efficiency**: Limited systematic study of training data requirements across different operations and digit ranges
2.  **Transfer Learning**: Unclear whether arithmetic knowledge transfers between operations (e.g., addition → subtraction)
3.  **Robustness**: Little investigation of performance under noisy training conditions
4.  **Format Comparison**: Limited comparison between LSB-first (reverse) and standard (plain) formats across multiple operations
5.  **Interpolation vs. Extrapolation**: Need to distinguish between interpolation (unseen combinations within training range) and extrapolation (beyond training range)



## 4. Evaluation Criteria


### Metric: Exact-Match Accuracy

We evaluate models using **exact-match accuracy**: the percentage of problems where the entire predicted answer exactly matches the expected answer. This is more stringent than token-level accuracy and better reflects practical performance.

**Evaluation Procedure:**

-   Models generate answers autoregressively using greedy decoding (deterministic, `top_k=1`)
-   Generated sequences are truncated at the first delimiter (`$` or `\n`)
-   No partial credit is given; the entire answer must be correct


## 5. Detailed Explanation of Approaches

### Baseline Method: Standard Transformer (NanoGPT)

**Architecture Specifications:**

-   **Model Size**: 6 layers, 6 attention heads, 384-dimensional embeddings
-   **Feed-Forward**: 1536-dimensional (4× embedding dimension)
-   **Context Length**: 256 tokens (block size)
-   **Dropout**: 0.2
-   **Normalization**: Pre-norm architecture with LayerNorm
-   **Weight Tying**: Token embeddings tied with output layer

**Training Configuration:**

-   **Optimizer**: AdamW (β₁=0.9, β₂=0.99, weight_decay=0.1)
-   **Learning Rate**: 1e-3 with linear warmup (100 iterations) + cosine decay to 1e-4
-   **Batch Size**: 256
-   **Training Iterations**: 3000 (with early stopping at ≥92% validation accuracy)
-   **Gradient Clipping**: Max norm = 1.0

**Tokenization:**

-   **Character-level tokenizer**: Each character (digit, operator, special symbol) is a separate token
-   **Vocabulary**: `"0123456789+-*/=().^ $\n#"` (extracted from training data)
-   **Format**: Reverse (LSB-first) by default, e.g., `$321+654=975$`

### Second Approach: Abacus Embeddings

 Abacus Embeddings modify the positional encoding scheme to align digits of the same significance across different numbers in a sequence.

**Implementation Details:**

1.  **Digit Detection**: Identify digit tokens (0-9) in the input sequence
2.  **Span Identification**: Group consecutive digit tokens into "number spans"
3.  **Position Assignment**: Within each span, assign positions (0, 1, 2, ...) starting from the least significant digit
4.  **Shared Embeddings**: All digits at position k (across different numbers) share the same learned positional embedding
5.  **Random Offset**: During training, add random offset k ∈ [0, 99] to positions for length generalization

**Architecture Modifications:**

-   **Base Architecture**: Same transformer architecture as baseline (6 layers, 384d, 6 heads)
-   **Embeddings**: Token embeddings + Standard positional embeddings + Abacus embeddings (additive)
-   **Training**: Identical training procedure to baseline for fair comparison



### Transfer Learning Approach

**Fine-Tuning Strategy:**

1.  Pre-train model on addition with 10,000 samples (2-digit, [0, 99])
2.  Initialize subtraction model with pre-trained addition weights
3.  Fine-tune on subtraction with varying sample sizes (100, 500, 1000, 5000)
4.  Use lower learning rate (1e-4) to preserve pre-trained knowledge

**Baseline Comparison:**

-   Train subtraction from scratch with same sample sizes
-   Compare sample efficiency gain from transfer learning

## Failed Approach: Zero-Shot Subtraction via 2's Complement

**Motivation:** Subtraction `a - b` can be reformulated as `a + (-b)`. Using 2's complement representation, we can express `-b` and potentially reuse addition circuitry.

**Proposed Method:**

1.  Fine-tune addition model with complement examples: `-80 = 20` (meaning 100 - 80 = 20 for 2-digit)
2.  At inference, replace `a - b` with `a + (complement of b)`
3.  Apply post-processing to handle overflow (e.g., 90 + 20 = 110 → 10)

 **This approach did not work.**




# 6. Primary Experiments and Ablation Studies

### Experiment 1: Sample Efficiency Across Operations (2-Digit)

The sample efficiency study for 2-digit arithmetic using the Reverse (LSB-first) format shows distinct learning curves for the three operations.

| Operation | 1000 samples | 5000 samples | 10000 samples |
|-----------|--------------|--------------|---------------|
| Addition  | 13.0%        | 89.0%        | 90.0%         |
| Subtraction | 72.0%      | 93.0%        | 100.0%        |
| Custom    | 60.0%        | 68.0%        | 78.0%         |


- **Sharp Phase Transition**: For Addition and Subtraction, there is a sharp phase transition in accuracy between 1,000 and 5,000 samples, increasing from ≈13% to ≈89% for Addition and ≈72% to ≈93% for Subtraction. This confirms the result from the reference paper, suggesting a non-linear acquisition of arithmetic structure.
- **Sample Complexity**: Subtraction requires fewer samples to reach high accuracy (≥92%), achieving 100% accuracy with 10,000 samples, compared to Addition, which plateaus at 90.0% at 10,000 samples.
- **Custom Operation**: The Custom operation exhibits a significantly higher sample complexity, achieving only 78.0% accuracy with 10,000 samples, suggesting the model struggles to internalize the rule for this more complex operation.

---
### Experiment 2: Scaling to 3-Digit Operations

**Setup:**

- Train on [0, 999] range  
- 20,000 training samples (larger dataset for increased complexity)  
- Test on validation set (2,000 samples)  
- Format: Reverse (LSB-first)

**Research Questions:**

- Can models learn 3-digit arithmetic with reasonable sample sizes?  
- How does sample requirement scale with digit count?

**Results:**

| Operation   | Training Samples | Validation Accuracy |
|-------------|------------------|---------------------|
| Addition    | 20,000           | 84.0%               |
| Subtraction | 20,000           | 92.0%               |

### Experiment 3: Transfer Learning (Addition → Subtraction)

The results show a clear benefit of pre-training on Addition and fine-tuning on Subtraction.

| Method        | Subtraction Samples | Validation Accuracy |
|---------------|---------------------|---------------------|
| Fine-tune     | 100                 | 46.0%               |
| Fine-tune     | 500                 | 82.0%               |
| Fine-tune     | 1000                | 90.0%               |
| Fine-tune     | 5000                | 97.0%               |
| From Scratch  | 1000                | 79.0%               |


- **Efficiency Gain**: Fine-tuning achieves 90.0% accuracy with 1,000 samples, whereas training From Scratch on 1,000 samples only reaches 79.0% accuracy. This indicates that the low-level processing/carry-propagation mechanism learned during Addition training is effectively transferred to the Subtraction task.
- **Reduced Data Requirement**: The fine-tuned model reaches 97.0% with 5,000 samples, demonstrating substantial sample efficiency improvement over the From Scratch baseline at 1,000 samples.

---

### Experiment 4: Length Generalization

The standard baseline transformer model shows significant degradation when tested on sequences longer than those encountered during training.

| Train Digits | Test Digits | Accuracy |
|--------------|-------------|----------|
| 2            | 2           | 1.0      |
| 2            | 3           | 0.667    |
| 2            | 4           | 0.5      |
| 2            | 5           | 0.4      |



- **Extrapolation Failure**: The model trained on 2-digit addition problems achieves perfect accuracy (1.0) on 2-digit test problems but its performance gradually decreases as the test problem length increases: 66.7% for 3-digit, 50.0% for 4-digit, and 40.0% for 5-digit.
- **Conclusion**: This confirms that the standard positional embedding scheme in the baseline transformer fails to generalize the arithmetic operation to longer sequences, necessitating architectural changes like Abacus Embeddings.

---

### Experiment 6a: Abacus Embeddings vs. Baseline

This experiment compares the generalization of the Abacus model against the Baseline when training is stopped early after reaching a validation accuracy of ≈92%.

| Model     | Train Digits | Test Digits | Accuracy |
|-----------|--------------|-------------|----------|
| Baseline  | 2            | 2           | 1.0      |
| Abacus    | 2            | 2           | 0.994    |
| Baseline  | 2            | 3           | 0.667    |
| Abacus    | 2            | 3           | 0.667    |
| Baseline  | 2            | 4           | 0.5      |
| Abacus    | 2            | 4           | 0.5      |
| Baseline  | 2            | 5           | 0.4      |
| Abacus    | 2            | 5           | 0.4      |



- **No Improvement Observed**: The Abacus model shows no improvement in length generalization over the Baseline model for 3, 4, and 5-digit test problems.
- **Hypothesis**: This lack of generalization improvement, despite the architectural advantage of Abacus Embeddings, suggests that the models may have stopped training too early (3,000 iterations), leading to memorization of the 2-digit problems rather than learning the generalized arithmetic algorithm. Continued training (now extended to 20,000 iterations) is required to test if Abacus Embeddings can effectively leverage the longer training duration to generalize.

---

### Experiment 7: Noise Robustness

The model shows high robustness to irrelevant random characters prepended to the arithmetic problems.

| Noise Level | Validation Accuracy |
|-------------|---------------------|
| 0.01        | 94.0%               |
| 0.25        | 99.0%               |
| 0.5         | 100.0%              |



- **Robustness to Prepended Noise**: The model maintains high accuracy, even reaching 100.0% accuracy when 50% of the training data has random letters prepended to the problem. This suggests that the model can effectively use the leading special character (`$`) to ignore the preceding irrelevant text.
- **Future Work**: The next step is to test robustness when noise is inserted in between the numbers and operators within the problem string, as this is a more challenging scenario for the model.

---

### Experiment 8: Format Comparison (Plain vs. Reverse)

The sample efficiency of the Plain (MSB-first) format is compared against the Reverse (LSB-first) format.

| Operation   | Format   | 1000 samples | 5000 samples | 10000 samples |
|-------------|----------|--------------|--------------|---------------|
| Addition    | Reverse  | 13.0%        | 89.0%        | 90.0%         |
| Addition    | Plain    | 67.0%        | 94.0%        | 92.0%         |
| Subtraction | Reverse  | 72.0%        | 93.0%        | 100.0%        |
| Subtraction | Plain    | 67.0%        | 90.0%        | 97.0%         |
| Custom      | Reverse  | 60.0%        | 68.0%        | 78.0%         |
| Custom      | Plain    | 60.0%        | 67.0%        | 76.0%         |



- **Addition**: The Plain format shows a surprisingly good initial performance (67.0% at 1,000 samples) compared to Reverse (13.0%). However, at higher sample counts, the two formats are similarly effective for 2-digit addition (Plain: 92.0%; Reverse: 90.0% at 10,000 samples).
- **Subtraction**: The Reverse format is superior for Subtraction, reaching 100.0% accuracy with 10,000 samples compared to 97.0% for the Plain format.
- **Custom**: Both formats are similarly poor for the Custom operation.
- **Conclusion**: For 2-digit problems, the Plain (MSB-first) format performs as well as, or close to, the Reverse format. This suggests that the Reverse format's benefit (as claimed by the original paper for better carry propagation) needs to be re-tested on higher-digit problems (e.g., 3-digit) to confirm its general advantage over the Plain format.

---


## 8. Limitations of This Work


1.  **Operation Scope**
    -   Only studied addition, subtraction, and one custom operation
    -   Did not explore multiplication, division, or multi-step operations
    -   No investigation of scratchpad methods or chain-of-thought prompting


   

## 9. Future Work



1.  **Investigate 2's Complement Failure**
    -   Analyze what representations the model learned when attempting zero-shot transfer
    -   Test intermediate steps: can model learn complement mapping in isolation?
    -   Explore whether architectural modifications (e.g., explicit feature gates) could enable the approach

2.  **Compositional Generalization**
    -   Train on simple operations, test on compositions: (a + b) - c
    -   Investigate whether models learn reusable subroutines
    -   Test zero-shot generalization to new operation combinations




### Ambitious Research Directions

**Interpretability**
	
-  Come up with models like this paper [Language Models Use Trigonometry to Do Addition](https://www.arxiv.org/abs/2502.00873) to explain different arithmetic operations. 

----------

