# Research v2: Toward a Radically Different AI Architecture

> Follow-up to `research-FR.md` — new directions explored: Diffusion LLMs (Mercury 2), Loop-LMs (Ouro), and their synthesis with the SoftHebb approach

---

## Where We Left Off

The previous doc concluded that:

- Backpropagation is **fundamentally slow**
- The current architecture (Transformer + scaling) is **not the final answer**
- **SoftHebb** is the main lead: local learning, no backprop, 81.3% on MNIST ✅

➡️ Two pieces were still missing: a method for **fast inference** and a way to **reason deeply** without exploding parameter count.

Both pieces have now been found.

---

## Piece 1: Mercury 2 — Diffusion Applied to Text

**Paper**: `arxiv: 2506.17298` — Inception Labs  
**Model**: [inceptionlabs.ai](https://www.inceptionlabs.ai/)

### Core Idea

Current LLMs are **autoregressive**: they generate one token at a time, left to right. This is inherently sequential → unavoidable speed ceiling.

Mercury 2 breaks this:

- Generation via **parallel refinement** — all tokens simultaneously
- **Iterative denoising** applied to text (same paradigm as Stable Diffusion for images)
- Starts from a noisy state → progressively refines toward coherent text

### Results

| Metric | Mercury 2 | Autoregressive LLMs |
|---|---|---|
| Speed | **1000+ tokens/sec** on H100 | ~100 tokens/sec |
| Speedup | **5-10x** vs speed-optimized models | baseline |
| Quality | On par with Claude Haiku / Gemini Flash | — |

### Key Architectural Point

> Diffusion is **orthogonal to architecture** — a dLLM can be based on a Transformer, a recurrent network, or a looped architecture. These are two separate things.

➡️ Nothing prevents combining diffusion + loop.

---

## Piece 2: Ouro — Loop-LM (Iterative Latent Reasoning)

**Paper**: `arxiv: 2510.25741` — ByteDance Seed + Princeton + CMU + Mila  
**Models**: [Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B), [Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B)  
**Website**: [ouro-llm.github.io](https://ouro-llm.github.io/)

### Core Idea

Instead of stacking different layers, Ouro reuses **the same Transformer blocks** recurrently (4 loops = R4).

- Iterative computation in **latent space**
- Same parameter count, but deeper reasoning
- **Entropy-regularized objective**: simple inputs exit early, complex ones use more iterations

### Results

| Model | Standard Equivalent |
|---|---|
| Ouro-1.4B | ~4B standard transformer |
| Ouro-2.6B | ~8B standard transformer |
| Efficiency gain | **2-3x** in params |

### Key Insight

> The advantage doesn't come from greater knowledge storage — but from **superior knowledge manipulation** (fact composition, multi-hop reasoning).

➡️ More loops = more "thinking", not more memory.

---

## Synthesis: The Triple Architecture

### The Three-Speed Problem

| Stage | Current Problem | Proposed Solution |
|---|---|---|
| **Training** | Backprop is fundamentally slow | SoftHebb (local, no backprop) |
| **Inference** | Sequential token-by-token generation | Parallel diffusion (Mercury) |
| **Reasoning** | Param scaling is inefficient | Latent loop (Ouro) |

### The Proposed Architecture: **Diffusion + Loop + Hebbian**

```
[Training]
  SoftHebb local learning
  → no backprop
  → greedy layer-by-layer learning
  → fast, low memory footprint

[Architecture]
  Shared blocks (Ouro R4 style)
  → reused N times in a loop
  → deep latent reasoning
  → reduced parameter count

[Inference]
  Parallel diffusion (Mercury style)
  → all tokens generated simultaneously
  → iterative denoising
  → 5-10x faster
```

### Why This Is Coherent

- **Diffusion** and **loops** are two different iteration mechanisms:
  - Loop (Ouro): iterates over **latent representation** (same tokens, more "thinking")
  - Diffusion (Mercury): iterates over **the generation process** (refines noisy tokens → text)
  - Both can coexist in the same architecture

- **SoftHebb** adapts naturally to shared blocks: if the same weights are reused in a loop, the local Hebbian rule applies independently at each pass

---

## Comparison with State of the Art

| Architecture | Training | Inference | Reasoning | Param Efficiency |
|---|---|---|---|---|
| Classic Transformer | Backprop | Autoregressive | Stacked layers | Baseline |
| MoE | Backprop | Autoregressive | Sparse routing | ✅ better |
| VoidGPT (Mamba + MoE) | Backprop | Efficient | SSM + sparse | ✅✅ |
| Ouro (Loop-LM) | Backprop | Autoregressive | ✅ Latent loop | ✅✅ 2-3x |
| Mercury 2 (dLLM) | Backprop | ✅ Diffusion | Classic | ✅ speed |
| **This direction** | ✅ **SoftHebb** | ✅ **Diffusion** | ✅ **Loop** | ✅✅✅ |

---

## Context: Relation to VoidGPT

VoidGPT (Mamba + MoE) represents the current direction — efficient inference, solid architecture.

**This research is not "how to improve VoidGPT".**

The real relationship is the opposite:

> VoidGPT uses Mamba + MoE because that's the best available today.  
> But even that is constrained by foundations (backprop, sequential generation) that are fundamentally limited.  
> This research explores what the next generation would look like — if we started from scratch.

➡️ SoftHebb + Loop + Diffusion is not a patch on VoidGPT — it's an **independent research direction** that could, eventually, replace the foundations VoidGPT currently relies on.

---

## Open Questions / Next Research Steps

### 1. SoftHebb + Shared Blocks

- Does the SoftHebb rule work well on weights reused N times?
- Does the loop create a natural form of Hebbian "consolidation"?
- **To test**: SoftHebb on a looped architecture (same weights, N passes)

### 2. Diffusion + Loop

- Ouro's loops operate in latent space **before** generation
- Mercury's diffusion operates **during** generation
- Natural combination: latent loops first → diffusion to generate
- **Question**: do the two iterative processes interfere or complement each other?

### 3. Adaptive Computation

- Ouro: adaptive number of loops based on difficulty
- Mercury: adaptive number of denoising steps
- Combo: **double adaptivity** — loops AND steps adjusted dynamically

### 4. End-to-End Training

- SoftHebb is unsupervised (Hebbian layers) + minimal supervised (final classifier)
- With diffusion: can the denoising process be trained with Hebbian learning?
- This is an open question with no answer in current literature

---

## Key Resources

| Resource | Link |
|---|---|
| Mercury 2 (Inception Labs) | [inceptionlabs.ai](https://www.inceptionlabs.ai/) |
| Mercury paper | `arxiv: 2506.17298` |
| Ouro (Loop-LM) | [ouro-llm.github.io](https://ouro-llm.github.io/) |
| Ouro paper | `arxiv: 2510.25741` |
| SoftHebb paper | `arxiv: 2209.11883` |
| Forward-Forward (Hinton) | `arxiv: 2212.13345` |
| Stanford CS25 Transformers | [web.stanford.edu/class/cs25](https://web.stanford.edu/class/cs25/) |

---

## Summary

```
SoftHebb    → train fast, without backprop
Loop-LM     → reason deeply, without more params
Diffusion   → generate fast, in parallel

All three together → radically different architecture
                  → independent research direction
                  → potential next generation beyond Mamba/MoE
```

> This is not an optimization of what exists.  
> It's a **ground-up recomposition** using the best available primitives.
