# SoftHebb — Backpropagation-Free Deep Learning from Scratch

> **81.3% on MNIST. No backpropagation. No PyTorch. CPU only. Pure NumPy.**

A from-scratch implementation of **Hebbian learning** for deep neural networks, inspired by the SoftHebb paper (Journé et al., 2022 — [arxiv:2209.11883](https://arxiv.org/abs/2209.11883)).

This project is part of a broader research effort to **rebuild AI training from first principles** — questioning backpropagation, the artificial neuron, and the entire foundation of modern deep learning.

---

## Results

| Dataset | Accuracy | Backprop? | Framework? |
|---|---|---|---|
| MNIST | **81.3%** | ❌ None | ❌ NumPy only |
| CIFAR-10 | 🔄 In progress | ❌ None | ❌ NumPy only |

---

## Core Idea

Modern deep learning is built on **backpropagation** (Rumelhart, 1986) — a method that is:
- Biologically impossible (the brain doesn't do backprop)
- Requires storing all activations during the forward pass
- Non-local: each weight update depends on a global error signal
- Fundamentally slow, regardless of model size

**SoftHebb replaces this entirely** with a local Hebbian plasticity rule:

```
Δw_i = lr · y_i · (x - y_i · w_i)
```

Where `y_i` is computed via **Soft Winner-Takes-All** (softmax with temperature τ over pre-activations). Each neuron updates its weights based only on its own activity and its local input — no global signal, no backward pass.

---

## Architecture

### MNIST (Fully Connected)
```
Input (784)
  → Hebbian Layer 1 (1000 neurons, Soft-WTA)
  → ReLU
  → Hebbian Layer 2 (500 neurons, Soft-WTA)
  → ReLU
  → Linear Classifier (10 classes)  ← only supervised part
```

### CIFAR-10 (Convolutional)
```
Input (3 × 32 × 32)
  → Hebbian Conv1 (64 filters, 5×5) → ReLU → AvgPool
  → Hebbian Conv2 (128 filters, 3×3) → ReLU → AvgPool
  → Hebbian Conv3 (256 filters, 3×3) → ReLU → AvgPool
  → Flatten (2304)
  → Linear Classifier (10 classes)  ← only supervised part
```

**Training is greedy layer-by-layer** — each Hebbian layer is trained independently before the next one, exactly as described in the paper.

---

## How to Run

```bash
pip install numpy

# MNIST
python mnist/train.py

# CIFAR-10
python cifar/train_cifar.py
```

MNIST and CIFAR-10 datasets are downloaded automatically.

---

## Project Structure

```
├── README.md
├── summary-ENG.md         ← one-paragraph summary
├── summary-FR.md          ← résumé en français
├── research-ENG.md        ← full research doc (English)
├── research-FR.md         ← doc de recherche complète (Français)
├── mnist/
│   ├── hebbian_layer.py   ← SoftHebb rule + Soft-WTA
│   ├── network.py         ← full network + save/load
│   └── train.py           ← training pipeline
└── cifar/
    ├── hebbian_conv.py    ← Hebbian conv layer (im2col from scratch)
    ├── network_cifar.py   ← full conv network
    └── train_cifar.py     ← training pipeline
```

---

## Why This Matters

Current AI research is converging on one approach: **scale backprop-based transformers**. But this project explores a fundamentally different question:

> What if the training method itself is wrong?

The artificial neuron hasn't meaningfully changed since 1943. Backprop hasn't changed since 1986. This project is a step toward rebuilding both — starting from biological plausibility, local learning rules, and zero global supervision.

**SoftHebb shows that deep networks can learn useful features without any of the machinery that makes backprop expensive and biologically implausible.**

---

## References

- Journé et al. (2022) — *Hebbian Deep Learning Without Feedback* — [arxiv:2209.11883](https://arxiv.org/abs/2209.11883)
- Hinton (2022) — *The Forward-Forward Algorithm* — [arxiv:2212.13345](https://arxiv.org/abs/2212.13345)
- Millidge et al. (2022) — *Predictive Coding* — [arxiv:2202.09467](https://arxiv.org/abs/2202.09467)

---

## Author

**Klem** (https://voidware.xyz/) — Voidware Labs  
Independent researcher, 14 y/o.

> *"The goal is not to optimize what exists — it's to replace the foundations."*
