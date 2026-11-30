# Homework 8: Neural Networks and Deep Learning

ML Zoomcamp 2026 — Azubuike Ochiagu.

## Task

Classify curly and straight hair using the official PyTorch CPU reference pipeline.

## Environment

- Python 3.11.15
- torch 2.9.0+cpu
- torchvision 0.24.0+cpu
- NumPy 2.3.3
- Pillow 11.3.0

## Dataset

The fixed archive contains 800 training images and 201 held-out evaluation
images consumed by ImageFolder. Class labels are curly=0 and straight=1.

Archive URL:
https://github.com/SVizor42/ML_Zoomcamp/releases/download/straight-curly-data/data.zip

Verified SHA-256:

```text
9e53453e3017502f22860cb08558f0cdb343e102fb61feab75960616185e7d67
```

## Method

The model uses a convolution, ReLU, max pooling, flattening, a 64-neuron
hidden layer with ReLU, and one output logit.

Training uses BCEWithLogitsLoss and SGD with learning rate 0.002 and
momentum 0.8. The global random seed is 42.

The official reference script runs 10 baseline epochs followed by
10 augmented epochs, continuing with the same model and optimizer.
The training-loader seeds are 42 for baseline and 43 for augmentation.

Evaluation uses the fixed held-out split with deterministic preprocessing,
model.eval(), and torch.no_grad(). Loss and accuracy are averaged by
number of examples.

## Answers

| Question | Calculation | Answer |
|---|---|---|
| Q1 | Loss for one binary output logit | nn.BCEWithLogitsLoss() |
| Q2 | Trainable parameters, including biases | 20073473 |
| Q3 | Median baseline training accuracy | 0.81 |
| Q4 | Population standard deviation of baseline training loss | 0.139 |
| Q5 | Mean augmented evaluation loss | 0.575 |
| Q6 | Mean evaluation accuracy over the last five augmented epochs | 0.72 |

## Reproduce

From this directory, with Python 3.11 and uv installed:

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install --index-strategy unsafe-best-match -r requirements-cpu.txt

wget https://github.com/SVizor42/ML_Zoomcamp/releases/download/straight-curly-data/data.zip
sha256sum data.zip
unzip -q data.zip

python reference_train.py --data-dir data --output-dir results
```

The script prints the unrounded answer statistics when training finishes.

## Saved results

- [Baseline history](results/history_baseline.json)
- [Augmented history](results/history_augmented.json)

Each history contains ten values for train_loss, train_accuracy,
evaluation_loss, and evaluation_accuracy.

## Reference code

The included reference_train.py and requirements-cpu.txt were downloaded
from the official course repository:

https://github.com/DataTalksClub/machine-learning-zoomcamp/tree/main/cohorts/2026/homework/08-deep-learning

The dataset and virtual environment are excluded from Git.