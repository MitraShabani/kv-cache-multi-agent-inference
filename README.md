# Cross-Model KV Cache Mapping and Adaptation

## Overview

This project explores the adaptation of Key-Value (KV) caches across different Large Language Models (LLMs).

Different models have different architectures, including variations in the number of transformer layers, KV attention heads, and head dimensions. These differences make direct KV cache transfer challenging.

The project implements a pipeline to map and adapt KV caches between different models by addressing differences in tokenization and model architecture.

## Models

The following instruction-tuned models are used:

| Model | Layers | KV Heads | Head Dimension |
|---|---:|---:|---:|
| Qwen2.5-7B-Instruct | 28 | 4 | 128 |
| Mistral-7B-Instruct-v0.3 | 32 | 8 | 128 |
| Phi-3.5-mini-instruct | 32 | 32 | 96 |

All six possible directed model pairs (excluding same-model pairs) are considered.

## Methodology

The project consists of four main stages:

### 1. Baseline

A basic KV cache adaptation experiment using a simplified adapter serves as an initial reference for testing the adaptation process.

### 2. Pretrained Models

The pretrained models are loaded, and their architectural dimensions, tokenization behavior, and KV caches are inspected.

KV caches are extracted for five input sentences and saved for subsequent experiments.

### 3. Token Alignment and Adapter Training

Since different models may tokenize the same text differently, token alignment is performed using character-level token offsets.

The alignment process consists of:

- `align_tokens()`: identifies corresponding tokens between source and target tokenizers.
- `align_cache_tokens()`: uses the alignment mapping to adapt the source cache sequence to the target token positions.

A trainable `KVLayerAdapter` transforms the KV head counts and head dimensions.

The `adapt_cache()` function handles layer mapping and interpolation to match the target model's number of layers.

Adapters are trained separately for each source-target model pair using Mean Squared Error (MSE) loss.

### 4. Evaluation

The initial evaluation includes:

- Training loss tracking across epochs.
- Verification of adapted layer counts.
- Verification of KV tensor dimensions.
- Comparison of adapted cache shapes with target cache shapes.

## Project Structure

```text
project/
├── caches/                       # Extracted KV caches (not committed)
├── results/
│   └── training_results.json      # Training and verification results
├── adapter.py                     # Alignment, adaptation and training
├── inspect_cache.py               # KV cache inspection
├── inspect_different_models.py    # Model comparison experiments
├── inspect_task_models.py        # Task-specific model inspection
├── kvbridge_experiments.ipynb     # Experiment notebook
├── test_adapter.py                # Adapter baseline testing
└── .gitignore
```

## Requirements

- Python
- PyTorch
- Hugging Face Transformers
- Access to pretrained model weights

Install the main dependencies:

```bash
pip install torch transformers
```

A Hugging Face access token may be useful for higher download limits.

## Running the Project

1. Inspect the pretrained models and their architectural dimensions.
2. Extract and save KV caches for the selected input sentences.
3. Load the saved caches.
4. Prepare source-target cache pairs using token alignment.
5. Initialize and train the adapters.
6. Apply the trained adapters and verify the resulting cache dimensions.
7. Review the results in `results/training_results.json`.

## Results

Six source-target model pairs were successfully trained using five sentence examples each.

Training loss decreased across all six pairs, although the rate of decrease varied considerably.

Structural verification confirmed that the adapted caches matched the target cache dimensions for the tested sentences.

The results are saved in:

```text
results/training_results.json
```

## Limitations and Future Work

The current implementation focuses on structural KV cache adaptation.

Matching tensor dimensions and reducing MSE loss do not establish that adapted caches preserve the target model's inference or generation behavior.

Further evaluation is needed to investigate:

- The quality of adapted representations.
- Their effect on downstream model behavior.
- The effectiveness of cache transfer during inference.
- Performance across a broader range of inputs and models.

## Project Status

Initial implementation completed. Structural adaptation and verification are working for the three selected models.