# Research: Extreme Optimization of AI Training

## Objective
Find a method to train AI models **much faster** (near-instantaneous or drastically reduced training time), without being limited to existing solutions.

---

## Core Problem

Even with:
- small models (e.g. 100M params)
- existing optimizations

➡️ training remains **far too slow**

The problem is not just:
- model size
- VRAM

➡️ but the **training method itself**

---

## Explored Hypotheses

### 1. Parameters vs. Dataset

- Maybe the problem isn't parameter count
- But datasets that are too small

However:
- parameters still matter
- dataset alone isn't enough

➡️ not a complete solution

---

### 2. Scaling (params)

- More parameters = current industry approach
- But probably **not the final answer**

➡️ direction: change the architecture rather than just scaling

---

## Explored Architectures

### 1. MoE / Mamba

- Improve efficiency
- Reduce some costs

❌ but:
- don't solve the global problem
- remain insufficient

---

### 2. Diffusion Applied to Text/Code

Idea:
- like diffusion models (images)
- but for text/code

Principle:
- start from a noisy state
- progressively refine

Potential:
- better global coherence
- progressive correction

---

### 3. Hybridization

Key idea — combine:
- Transformer (base)
- Diffusion (refinement)
- Loop (progressive improvement)

➡️ smarter hybrid architecture

---

## Persistent Problem

Even with all these ideas:

➡️ training remains **too slow**

---

## LoRA

- trains only a small subset of the model
- avoids modifying everything

But:
- limited impact
- doesn't deeply change the model
- still slow

➡️ minor optimization

---

## Meta-learning

- learning to learn quickly

But:

➡️ still requires a **long initial training phase**

So:
- doesn't remove the cost
- just moves it

---

## Critical Conclusion

Current solutions:

- LoRA
- MoE
- Mamba
- Meta-learning

➡️ are **optimizations**

❌ but don't solve:

> the fundamental cost of training

---

## Core Insight

The real problem is **two-fold**:

> 1. The training method (backprop or equivalent) is fundamentally slow
> 2. The architecture itself is not optimal — it's also a major problem

➡️ Both are linked and must be rethought together

---

## New Finding: The Problem is Deeper Than Expected

Even a model with **10M parameters or fewer** takes too long to train.

➡️ It's not a size issue — the **entire foundation** is the problem.

---

## Research Direction: Rebuild Everything from Scratch

The logical conclusion is to **not build on existing research** but to restart from zero, questioning:

### 1. The Artificial Neuron Itself

- The current neuron (McCulloch-Pitts, 1943) is an **extreme simplification** of the biological neuron
- Current model: `weighted sum + activation function` → too basic
- Real biological neurons involve: temporality, electrical spikes, synaptic plasticity, complex chemistry

➡️ The base unit is potentially **fundamentally flawed**

### 2. Backpropagation

- Invented in 1986 (Rumelhart et al.)
- Mathematically convenient, but **biologically impossible**
- The brain does not do backprop
- It's a convenience solution, not necessarily the right one

➡️ Find a **radically different** learning method

### 3. Stacked Layer Structure

- Is stacking layers actually optimal?
- Maybe a spatial, recurrent, or dynamic organization would be better

### 4. Loss Functions

- Is guiding learning through a loss function the right approach?
- Alternatives: constraint-based learning, emergent learning, local reward signals...

---

## State of the Art: Alternatives to Backpropagation (arXiv / research)

### Comparison Table

| Method | No backprop? | Faster? | Scalable? |
|---|---|---|---|
| Forward-Forward (Hinton 2022) | ✅ | ⚠️ partial | ❌ not yet |
| Predictive Coding | ⚠️ partial | ❌ | ⚠️ |
| SNN + Forward-Forward | ✅ | ⚠️ | ⚠️ |
| SoftHebb | ✅ | ✅ (up to 70x) | ✅ ImageNet |

---

### 1. Forward-Forward Algorithm (Hinton, 2022)
`arxiv: 2212.13345`

- Replaces the backward pass with **two forward passes**: one with real data, one with negative data
- Each layer has its own local objective function ("goodness")
- **No need to store activations** for the backward pass → potentially faster
- Limitation: sensitive to hyperparameters, not yet scalable on large models

---

### 2. Predictive Coding
`arxiv: 2202.09467`

- **100% local learning** — each layer learns independently
- Can simultaneously act as classifier, generator, and associative memory
- Works on arbitrary graph topologies (not necessarily linear layers)
- Critical limitation: time complexity **at least equal to backprop** → no guaranteed speed gain

---

### 3. Spiking Neural Networks (SNNs)

- Bio-inspired model: discrete spike-based computation, event-driven
- Very energy-efficient on neuromorphic hardware
- Limitation: training still dominated by BPTT + surrogate gradients → still backprop-dependent
- Promising direction: **SNN + Forward-Forward** with no backprop at all (`arxiv: 2502.20411`)

---

### 4. SoftHebb / Hebbian Learning ⭐ (main direction)
`arxiv: 2209.11883`

Core principle (Hebb, 1949):
> "Neurons that fire together, wire together"

Why it's interesting:
- **Zero feedback signal** — no target, no error, no global loss
- No weight transport, no layer update locking
- **Purely local and unsupervised** learning
- Scaled to ImageNet + VGG (FastHebb, up to 70x faster)

SoftHebb update rule (derived from the paper):
```
Δw_i = lr * y_i * (x - y_i * w_i)
```
with Soft-WTA = softmax over pre-activations (temperature tau)

---

## ✅ Proof of Concept: SoftHebb on MNIST

**From-scratch implementation (NumPy only — no PyTorch, no backprop)**

Architecture:
- Hebbian Layer 1: 784 → 1000 neurons
- Hebbian Layer 2: 1000 → 500 neurons
- Final linear classifier: 500 → 10 (only supervised part)

Training:
- Phase 1: Hebbian layers trained greedily (layer by layer, unsupervised)
- Phase 2: linear classifier trained on frozen features

Results:

| Epoch | Loss | Test Accuracy |
|---|---|---|
| 1/50 | 2.279 | 24.6% |
| 10/50 | 1.921 | 73.6% |
| 20/50 | 1.633 | 76.9% |
| 30/50 | 1.426 | 79.3% |
| 40/50 | 1.274 | 80.3% |
| 50/50 | 1.160 | **81.3%** |

> **81.3% accuracy on MNIST — no backpropagation, no PyTorch, no GPU** 🔥

Files:
- `hebbian_layer.py` — SoftHebb rule + Soft-WTA
- `network.py` — full network + save/load weights
- `train.py` — MNIST training pipeline

---

## Next Steps

- Push toward **90%+** on MNIST: more Hebbian epochs, smaller tau, more layers
- Test on **CIFAR-10** (paper reports 80.3%) — conv Hebbian layers
- Explore a **fully unsupervised** version without a final classifier
- Write and publish results

---

## Long-Term Goal: Rebuild All of AI Research from Scratch

Research scope:

- ❌ Don't rely on existing architectures (Transformer, CNN, RNN...)
- ❌ Don't rely on backprop as the training method
- ✅ Go back to **first principles**: what does it mean to learn? to represent?
- ✅ Include **fundamental machine learning** research
- ✅ Include **AGI** research from the start

> The goal is not to optimize what exists — it's to **replace the foundations**

---

## Global Summary

- reducing params → insufficient
- improving dataset → insufficient
- optimizing architecture → useful but not enough
- optimizing current training → limit reached
- even 10M params → too slow → proves the problem is fundamental
- **SoftHebb proof of concept → 81.3% on MNIST with no backprop ✅**

➡️ need for a **complete break**: new base unit, new learning method, new architecture — everything from scratch
