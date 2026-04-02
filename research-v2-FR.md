# Recherche v2 : Vers une architecture IA radicalement différente

> Suite de `research-FR.md` — nouvelles pistes explorées : Diffusion LLM (Mercury 2), Loop-LM (Ouro), et leur synthèse avec l'approche SoftHebb

---

## Contexte : où on en était

Le doc précédent concluait que :

- La backpropagation est **fondamentalement lente**
- L'architecture actuelle (Transformer + scaling) n'est **pas la solution finale**
- **SoftHebb** est la piste principale : apprentissage local, sans backprop, 81.3% sur MNIST ✅

➡️ Il manquait deux pièces : une méthode d'**inférence rapide** et une façon de **raisonner profondément** sans exploser les params

Ces deux pièces viennent d'être trouvées.

---

## Pièce 1 : Mercury 2 — Diffusion appliqué au texte

**Paper** : `arxiv: 2506.17298` — Inception Labs  
**Modèle dispo** : [inceptionlabs.ai](https://www.inceptionlabs.ai/)

### Principe

Les LLMs actuels sont **autorégressifs** : ils génèrent un token à la fois, de gauche à droite. C'est séquentiel par nature → plafond de vitesse inévitable.

Mercury 2 casse ce paradigme :

- Génération par **parallel refinement** — tous les tokens simultanément
- Processus de **dénoising itératif** appliqué au texte (comme Stable Diffusion avec les images)
- Part d'un état bruité → raffine progressivement vers le texte cohérent

### Résultats

| Métrique | Mercury 2 | LLMs autorégressifs |
|---|---|---|
| Vitesse | **1000+ tokens/sec** sur H100 | ~100 tokens/sec |
| Speedup | **5-10x** vs modèles optimisés vitesse | référence |
| Qualité | Comparable à Claude Haiku / Gemini Flash | — |

### Point clé architectural

> La diffusion est **orthogonale à l'architecture** — un dLLM peut être basé sur un Transformer, un réseau récurrent, ou une architecture loopée. Ce sont deux choses distinctes.

➡️ Rien n'empêche de combiner diffusion + loop.

---

## Pièce 2 : Ouro — Loop-LM (raisonnement latent itératif)

**Paper** : `arxiv: 2510.25741` — ByteDance Seed + Princeton + CMU + Mila  
**Modèles dispo** : [Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B), [Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B)  
**Site** : [ouro-llm.github.io](https://ouro-llm.github.io/)

### Principe

Au lieu d'empiler des layers différents, Ouro réutilise **les mêmes blocs Transformer** de façon récurrente (4 loops = R4).

- Calcul itératif dans **l'espace latent**
- Même nombre de paramètres, mais raisonnement plus profond
- **Entropy-regularized objective** : les inputs simples sortent vite, les complexes utilisent plus d'itérations

### Résultats

| Modèle | Equivalent standard |
|---|---|
| Ouro-1.4B | ~4B params standard |
| Ouro-2.6B | ~8B params standard |
| Gain d'efficacité | **2-3x** en params |

### Insight clé

> L'avantage ne vient pas d'un stockage de connaissance supérieur — mais de **meilleures capacités de manipulation des connaissances** (fact composition, multi-hop reasoning).

➡️ Plus de loops = plus de "réflexion", pas plus de mémoire.

---

## Synthèse : l'architecture triple

### Le problème des trois vitesses

| Étape | Problème actuel | Solution |
|---|---|---|
| **Training** | Backprop trop lente, fondamentalement | SoftHebb (local, sans backprop) |
| **Inférence** | Génération séquentielle token/token | Diffusion parallèle (Mercury) |
| **Raisonnement** | Scaling en params pas efficient | Loop latent (Ouro) |

### L'architecture proposée : **Diffusion + Loop + Hebbian**

```
[Training]
  SoftHebb local learning
  → pas de backprop
  → apprentissage greedy layer par layer
  → rapide, peu de VRAM

[Architecture]
  Blocs partagés (style Ouro R4)
  → réutilisés N fois en loop
  → raisonnement latent profond
  → params réduits

[Inférence]
  Diffusion parallèle (style Mercury)
  → génération de tous les tokens en parallèle
  → dénoising itératif
  → 5-10x plus rapide
```

### Pourquoi c'est cohérent

- La **diffusion** et les **loops** sont deux mécanismes d'itération différents :
  - Loop (Ouro) : itère sur la **représentation latente** (même tokens, plus de "réflexion")
  - Diffusion (Mercury) : itère sur le **processus de génération** (raffine les tokens bruits → texte)
  - Les deux peuvent coexister dans la même architecture

- Le **SoftHebb** s'adapte naturellement aux blocs partagés : si les mêmes poids sont réutilisés en loop, la règle Hebbian locale s'applique à chaque passe indépendamment

---

## Comparaison avec l'état de l'art

| Architecture | Training | Inférence | Raisonnement | Efficacité params |
|---|---|---|---|---|
| Transformer classique | Backprop | Autorégressif | Layers empilés | Baseline |
| MoE | Backprop | Autorégressif | Sparse routing | ✅ meilleure |
| Ouro (Loop-LM) | Backprop | Autorégressif | ✅ Loop latent | ✅✅ 2-3x |
| Mercury 2 (dLLM) | Backprop | ✅ Diffusion | Classique | ✅ vitesse |
| **Cette direction** | ✅ **SoftHebb** | ✅ **Diffusion** | ✅ **Loop** | ✅✅✅ |

---

## Questions ouvertes / prochaines étapes de recherche

### 1. SoftHebb + blocs partagés

- Est-ce que la règle SoftHebb fonctionne bien sur des poids réutilisés N fois ?
- Est-ce que le loop crée une forme naturelle de "consolidation" Hebbienne ?
- **À tester** : SoftHebb sur architecture loopée (même poids, N passes)

### 2. Diffusion + Loop

- Les loops d'Ouro opèrent dans l'espace latent **avant** la génération
- La diffusion de Mercury opère **pendant** la génération
- La combo naturelle : loops latents d'abord → diffusion pour générer
- **Question** : est-ce que les deux processus itératifs interfèrent ou se complètent ?

### 3. Adaptive computation

- Ouro : nombre de loops adaptatif selon la difficulté
- Mercury : nombre de steps de dénoising adaptatif
- Combo : **double adaptativité** — loops ET steps ajustés dynamiquement

### 4. Training end-to-end

- SoftHebb est non-supervisé (layers Hebbiens) + supervisé minimal (classifieur final)
- Avec diffusion : est-ce qu'on peut entraîner le processus de dénoising avec Hebbian learning ?
- C'est une question ouverte sans réponse dans la littérature actuelle

---

## Contexte VoidGPT

VoidGPT (architecture Mamba + MoE) représente la direction actuelle — efficacité à l'inférence, pas de contrainte ultra-low VRAM particulière.

**La recherche ici n'est pas "comment améliorer VoidGPT".**

Le vrai sens c'est l'inverse :

> VoidGPT utilise Mamba + MoE parce que c'est ce qui existe de mieux aujourd'hui.  
> Mais même ça, ça reste contraint par des fondations (backprop, génération séquentielle) qui sont fondamentalement limitées.  
> Cette recherche explore ce que serait la prochaine génération — si on repartait de zéro.

➡️ SoftHebb + Loop + Diffusion n'est pas un patch sur VoidGPT — c'est une **direction de recherche indépendante** qui pourrait, à terme, remplacer les fondations sur lesquelles VoidGPT repose.

---

## Ressources clés

| Ressource | Lien |
|---|---|
| Mercury 2 (Inception Labs) | [inceptionlabs.ai](https://www.inceptionlabs.ai/) |
| Mercury paper | `arxiv: 2506.17298` |
| Ouro (Loop-LM) | [ouro-llm.github.io](https://ouro-llm.github.io/) |
| Ouro paper | `arxiv: 2510.25741` |
| SoftHebb paper | `arxiv: 2209.11883` |
| Forward-Forward (Hinton) | `arxiv: 2212.13345` |
| Stanford CS25 Transformers | [web.stanford.edu/class/cs25](https://web.stanford.edu/class/cs25/) |

---

## Résumé

```
SoftHebb   → entraîner vite, sans backprop
Loop-LM    → raisonner profondément, sans plus de params  
Diffusion  → générer vite, en parallèle

Les trois ensemble → architecture radicalement différente
                   → direction de recherche indépendante
                   → potentielle prochaine génération après Mamba/MoE
```

> Ce n'est pas une optimisation de l'existant.  
> C'est une **recomposition from scratch** avec les meilleures primitives disponibles.
