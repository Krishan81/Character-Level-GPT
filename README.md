# Character-Level GPT Language Model

A small GPT-style language model built from scratch using PyTorch. This project learns character patterns from Shakespeare's text and generates new text using a Transformer architecture.

## Project Overview

The model predicts the next character based on previously seen characters. It uses token embeddings, positional embeddings, causal self-attention, multi-head attention, and feed-forward neural networks.

This project is intended for learning the fundamentals of GPT-style language models and Transformer architectures.

## Project Architecture

![Character-Level GPT Architecture](https://github.com/Krishan81/Character-Level-GPT/blob/main/Character-Level%20GPT%20Project%20Infographic.png?raw=true)

### Workflow

1. Load the Tiny Shakespeare dataset.
2. Convert characters into numerical token IDs.
3. Create token and positional embeddings.
4. Pass the embeddings through four Transformer blocks.
5. Predict the next character using a linear output layer.
6. Train the model using cross-entropy loss and the AdamW optimizer.
7. Generate new text one character at a time.

## Model Parameters

The model is configured using the following hyperparameters:

| Parameter | Value | Description |
|---|---:|---|
| `batch_size` | 16 | Number of sequences processed in one batch |
| `block_size` | 32 | Maximum context length in characters |
| `max_iters` | 5000 | Number of training iterations |
| `eval_interval` | 100 | Evaluate loss every 100 iterations |
| `learning_rate` | 0.001 | Learning rate for the optimizer |
| `eval_iters` | 200 | Batches used to estimate each loss |
| `n_embd` | 64 | Embedding dimension |
| `n_head` | 4 | Number of attention heads per Transformer block |
| `n_layer` | 4 | Number of Transformer blocks |
| `dropout` | 0.0 | Dropout probability |
| `seed` | 1337 | Random seed for reproducibility |
| `optimizer` | AdamW | Optimization algorithm |
| `loss_function` | Cross-Entropy | Measures next-character prediction error |

### Model Details

- **Tokenization:** Character-level
- **Context length:** 32 characters
- **Embedding dimension:** 64
- **Attention heads:** 4 per block
- **Transformer blocks:** 4
- **Feed-forward expansion:** 4 times the embedding dimension
- **Training split:** 90%
- **Validation split:** 10%
- **Output:** Generated text of up to 2,000 new characters

The model has approximately 0.2 million parameters, depending on the vocabulary size of the dataset.

## Features

- Character-level tokenization
- Token and positional embeddings
- Causal self-attention
- Multi-head attention
- Transformer blocks with residual connections
- Layer normalization
- Feed-forward neural networks
- Training and validation loss evaluation
- Text generation using learned probabilities
- GPU support through CUDA when available

## Technologies Used

- Python
- PyTorch
- Deep Learning
- Transformer Architecture
- Natural Language Processing (NLP)

## Dataset

This project uses the Tiny Shakespeare dataset, a collection of Shakespeare's writings commonly used for educational language-model experiments.

Download the dataset:

```bash
curl -L https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o input.txt
```

Place `input.txt` in the same directory as `bigram.py`.

## Project Structure

```text
character-level-gpt/
├── bigram.py
├── input.txt
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
└── images/
    └── project-architecture.png
```

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/character-level-gpt.git
cd character-level-gpt
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset using the command above if it is not already included.

## Run the Project

```bash
python bigram.py
```

The program displays the number of model parameters, training loss, validation loss, and generated text.

Training time depends on your hardware.

## Example Output

The program generates Shakespeare-style text after training. The exact output varies because characters are sampled probabilistically.

Add a sample from your actual run here after testing the model.

## Learning Objectives

This project demonstrates:

- How text is converted into numerical tokens
- How embeddings represent characters and their positions
- How causal self-attention works
- How multiple attention heads process context
- How Transformer blocks are constructed
- How a neural language model is trained
- How next-character prediction produces generated text

## Limitations

- This is a small educational model, not a production-scale LLM.
- The model predicts individual characters rather than words or subword tokens.
- The context length is limited to 32 characters.
- Generated text may contain spelling errors, repetition, or inconsistent meaning.
- The model is trained from scratch and does not use pretrained weights.

## Acknowledgements

Inspired by Andrej Karpathy's educational GPT implementation and Tiny Shakespeare experiments.

## License

See the `LICENSE` file for licensing terms.
