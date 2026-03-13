# Arithmetic Transformer Experiments

This repository implements and evaluates small transformer models for elementary arithmetic tasks such as addition, subtraction, and custom operators.

The experiments draw on ideas from:

- "Teaching Arithmetic to Small Transformers" (Lee et al., 2023)
- "Transformers Can Do Arithmetic with the Right Embeddings" (McLeish et al., NeurIPS 2024)

## Repository Structure

```text
.
|-- config.py
|-- model.py
|-- abacus_embeddings.py
|-- tokenizer.py
|-- data_generator.py
|-- train.py
|-- train_abacus.py
|-- evaluate.py
|-- experiments.py
|-- Homework3-sri.md
`-- README.md
```

## Installation

```bash
pip install torch>=2.0.0 numpy>=1.24.0 pandas>=1.5.0 wandb>=0.15.0
```

## Quick Start

Run an experiment with:

```bash
python experiments.py --exp <EXPERIMENT_ID> --output_dir ./results
```

## Covered Experiments

- sample efficiency for addition, subtraction, and custom operators
- transfer from addition to subtraction
- length generalization
- interpolation on unseen combinations
- abacus embeddings versus baseline transformers
- robustness to noisy inputs

See `Homework3-sri.md` for the full writeup.
