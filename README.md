# NanoGPT from Scratch

A small, educational GPT implementation built directly with PyTorch. The goal
is to make each part of a decoder-only Transformer understandable, testable,
and easy to explain in a technical interview—not to wrap or fine-tune a
Hugging Face GPT model.

The project is being built incrementally. The character tokenizer and
train/validation sequence batching are implemented; model and training code
will be added one module at a time.

## Project layout

```text
.
├── data/                       # Local training text; downloaded/generated data is not committed
├── experiments/                # Small experiment configurations and notes
├── checkpoints/                # Model and optimizer checkpoints (not committed)
├── src/
│   ├── model/
│   │   ├── embeddings.py       # Token and learned positional embeddings
│   │   ├── attention.py        # Scaled dot-product attention, causal mask, and multi-head attention
│   │   ├── feed_forward.py     # Position-wise feed-forward network
│   │   ├── block.py            # Pre-norm decoder block and residual connections
│   │   └── gpt.py              # GPT configuration, decoder stack, and language-model logits
│   ├── data/
│   │   ├── tokenizer.py        # Character vocabulary, encode/decode, and unknown-character handling
│   │   └── dataset.py          # Train/validation split and random input-target batches
│   ├── training/
│   │   ├── trainer.py          # Training loop, validation, and loss reporting
│   │   └── checkpoint.py       # Save and restore model, optimizer, and training state
│   └── generation/
│       └── sampler.py          # Autoregressive sampling, including inference KV caching
├── tests/                      # Focused tests for each implemented component
├── train.py                    # Training command-line entry point
├── generate.py                 # Checkpoint loading and text-generation entry point
├── requirements.txt            # Runtime dependencies (PyTorch)
└── .gitignore                  # Python artifacts, local data, and generated checkpoints
```

The `src/data/` tokenizer and dataset modules are implemented and covered by
tests. Remaining Python files under `src/` and `tests/` describe planned module
boundaries and will be created as their implementations are approved. The
top-level entry points are placeholders for now.

## Next implementation stages

1. Token and positional embeddings, then scaled dot-product and causal
   multi-head attention.
2. Feed-forward network and pre-norm residual decoder block.
3. GPT model assembled from those independently tested parts.
4. Training and validation on a small text corpus, with checkpoints and a
   CPU-friendly default configuration.
5. Autoregressive generation, followed by KV caching and output-equivalence
   tests against uncached generation.

The initial tokenizer and dataset are intended to keep setup simple and the
corpus small enough for CPU experimentation; the model design will use plain
PyTorch modules and operations. No pretrained model weights or Hugging Face
model implementation will be used.

## Requirements and future usage

Python 3.10+ and PyTorch are planned. Install PyTorch using the command
appropriate for your operating system and CPU/GPU from the
[official PyTorch instructions](https://pytorch.org/get-started/locally/), then
install this project's requirements:

```bash
python -m pip install -r requirements.txt
```

Run the current tokenizer and dataset tests with:

```bash
python -m unittest discover -s tests
```

Training and generation commands will be documented here once those entry
points are implemented. This is still an incomplete NanoGPT implementation;
the model, training, and generation modules have not been built yet.
