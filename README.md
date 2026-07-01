# niche_tze

This workspace contains two small PyTorch experiments:

- a character-level BPE tokenizer and transformer language model trained on *Thus Spoke Zarathustra* / Nietzsche text
- a starter MNIST multi-layer perceptron notebook

The main code lives in the notebooks, with a reusable tokenizer helper in `bpe.py` and a saved model checkpoint in `nietzsche_model.pth`.

## Project Layout

- `hi.ipynb` - Nietzsche text processing, BPE vocabulary training, transformer language model training, generation, and attention visualization
- `bpe.py` - simple BPE training, encoding, and decoding helpers
- `pt2.ipynb` - MNIST dataset loading and MLP exploration
- `nietzsche.txt` - training corpus used by the language model
- `nietzsche_model.pth` - saved model weights
- `mnist/` - local MNIST dataset files

## Requirements

The notebooks use:

- Python 3.10+
- PyTorch
- torchvision
- matplotlib
- numpy
- pandas
- seaborn

## Getting Started

1. Create and activate a Python environment.
2. Install the dependencies:

```bash
pip install torch torchvision matplotlib numpy pandas seaborn
```

3. Open the notebooks in VS Code or Jupyter.

## Running The Language Model Notebook

Open `hi.ipynb` and run the cells from top to bottom.

What it does:

1. Loads `nietzsche.txt`
2. Trains a BPE vocabulary with `bpe.py`
3. Encodes the corpus into token IDs
4. Builds a small transformer language model
5. Trains the model and saves weights to `nietzsche_model.pth`
6. Generates sample text and visualizes attention

If you want to load the saved checkpoint instead of retraining, the notebook already includes a `torch.load` example.

