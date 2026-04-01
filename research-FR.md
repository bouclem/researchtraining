# Recherche : Optimisation extrême de l'entraînement IA

## Objectif
Trouver une méthode pour entraîner des modèles IA **très rapidement** (quasi instantané ou drastiquement réduit), sans se limiter aux solutions actuelles.

---

## Problème principal

Même avec :
- petits modèles (ex: 100M params)
- optimisations existantes

➡️ l'entraînement reste **beaucoup trop long**

Donc le problème n'est pas seulement :
- la taille du modèle
- la VRAM

➡️ mais la **méthode d'entraînement elle-même**

---

## Hypothèses explorées

### 1. Paramètres vs dataset

- Peut-être que le problème n'est pas le nombre de paramètres
- Mais des datasets trop petits

Mais :
- les paramètres restent importants
- dataset seul ne suffit pas

➡️ donc ce n'est pas une solution complète

---

### 2. Scaling (params)

- Beaucoup de paramètres = solution actuelle
- Mais probablement **pas la solution finale**

➡️ piste : changer l'architecture plutôt que scaler

---

## Architectures explorées

### 1. MoE / Mamba

- Améliorent efficacité
- Réduisent certains coûts

❌ mais :
- ne résolvent pas le problème global
- restent insuffisants

---

### 2. Diffusion appliqué au texte/code

Idée :
- comme les modèles diffusion (images)
- mais pour texte/code

Principe :
- partir d'un état bruité
- raffiner progressivement

Potentiel :
- meilleure cohérence globale
- correction progressive

---

### 3. Hybridation

Idée clé :

Combiner :
- Transformer (base)
- Diffusion (raffinement)
- Loop (amélioration progressive)

➡️ architecture hybride plus intelligente

---

## Problème persistant

Même avec toutes ces idées :

➡️ l'entraînement reste **trop lent**

---

## LoRA

- entraîne seulement une petite partie du modèle
- évite de modifier tout

Mais :
- impact limité
- ne change pas profondément le modèle
- reste lent

➡️ optimisation mineure

---

## Meta-learning

- apprendre à apprendre vite

Mais problème :

➡️ nécessite quand même un **entraînement initial long**

Donc :
- ne supprime pas le coût
- le déplace

---

## Conclusion critique

Les solutions actuelles :

- LoRA
- MoE
- Mamba
- Meta-learning

➡️ sont des **optimisations**

❌ mais ne résolvent pas :

> le coût fondamental de l'entraînement

---

## Insight principal

Le vrai problème est **double** :

> 1. La méthode d'entraînement (backprop ou équivalent) est fondamentalement lente
> 2. L'architecture elle-même n'est pas optimisée — elle aussi est un problème majeur

➡️ Les deux sont liés et doivent être repensés ensemble

---

## Nouveau constat : Le problème est plus fondamental qu'on pensait

Même un modèle de **10M de paramètres ou moins** reste trop lent à entraîner.

➡️ Ce n'est donc pas une question de taille — c'est la **base entière** qui est en cause.

---

## Direction de recherche : Tout refaire from scratch

La conclusion logique est de **ne pas partir des recherches existantes** mais de recommencer depuis zéro, en remettant en question :

### 1. Le neurone artificiel lui-même

- Le neurone actuel (McCulloch-Pitts, 1943) est une **simplification extrême** du neurone biologique
- Modèle actuel : `somme pondérée + fonction d'activation` → trop basique
- Le vrai neurone biologique fait : temporalité, spikes électriques, plasticité synaptique, chimie complexe

➡️ L'unité de base est peut-être **fondamentalement mauvaise**

### 2. La backpropagation

- Inventée en 1986 (Rumelhart et al.)
- Mathématiquement pratique, mais **biologiquement impossible**
- Le cerveau ne fait pas de backprop
- C'est une solution de convenance, pas nécessairement la bonne

➡️ Trouver une méthode d'apprentissage **radicalement différente**

### 3. La structure en layers empilés

- Est-ce que empiler des couches est vraiment optimal ?
- Peut-être qu'une organisation spatiale, récurrente, ou dynamique serait meilleure

### 4. Les fonctions de loss

- Est-ce que guider l'apprentissage par une loss function est la bonne approche ?
- Alternatives à explorer : apprentissage par contraintes, par émergence, par récompense locale...

---

## État de l'art : Alternatives à la backprop (papers arXiv / recherche)

### Tableau comparatif

| Méthode | Sans backprop ? | Plus rapide ? | Scalable ? |
|---|---|---|---|
| Forward-Forward (Hinton 2022) | ✅ | ⚠️ partiel | ❌ pas encore |
| Predictive Coding | ⚠️ partiel | ❌ | ⚠️ |
| SNN + Forward-Forward | ✅ | ⚠️ | ⚠️ |
| SoftHebb | ✅ | ✅ (jusqu'à 70x) | ✅ ImageNet |

---

### 1. Forward-Forward Algorithm (Hinton, 2022)
`arxiv: 2212.13345`

- Remplace le backward pass par **deux forward passes** : un avec données réelles, un avec données négatives
- Chaque layer a sa propre fonction objectif locale ("goodness")
- **Pas besoin de stocker les activations** pour le backward → potentiellement plus rapide
- Limite : sensible aux hyperparamètres, pas encore scalable sur de gros modèles

---

### 2. Predictive Coding
`arxiv: 2202.09467`

- Apprentissage **100% local** — chaque layer apprend indépendamment
- Peut fonctionner simultanément comme classifieur, générateur et mémoire associative
- Fonctionne sur des topologies de graphes arbitraires (pas forcément des layers linéaires)
- Limite critique : complexité temporelle **au moins égale à celle de la backprop** → pas de gain de vitesse garanti

---

### 3. Spiking Neural Networks (SNNs)

- Modèle bio-inspiré : calcul par spikes discrets, event-driven
- Très efficaces en énergie sur hardware neuromorphique
- Limite : entraînement encore dominé par BPTT + surrogate gradients → toujours dépendant de backprop
- Piste prometteuse : **SNN + Forward-Forward** sans backprop du tout (`arxiv: 2502.20411`)

---

### 4. SoftHebb / Hebbian Learning ⭐ (piste principale)
`arxiv: 2209.11883`

Principe de base (Hebb, 1949) :
> "Les neurones qui s'activent ensemble, se connectent ensemble"

Ce qui le rend intéressant :
- **Zéro signal de feedback** — pas de target, pas d'erreur, pas de loss globale
- Pas de weight transport, pas de time-locking des layers
- Apprentissage **purement local et non-supervisé**
- Scalé jusqu'à ImageNet + VGG (FastHebb, jusqu'à 70x plus rapide)

Règle SoftHebb (dérivée du paper) :
```
Δw_i = lr * y_i * (x - y_i * w_i)
```
avec Soft-WTA = softmax sur les pré-activations (température tau)

---

## ✅ Proof of Concept : SoftHebb sur MNIST

**Implémentation from scratch (NumPy only, zéro PyTorch, zéro backprop)**

Architecture :
- Layer 1 Hebbian : 784 → 1000 neurons
- Layer 2 Hebbian : 1000 → 500 neurons
- Classifieur linéaire final : 500 → 10 (seule partie supervisée)

Entraînement :
- Phase 1 : layers Hebbiens entraînés greedy (layer par layer, non-supervisé)
- Phase 2 : classifieur linéaire entraîné sur features figées

Résultats obtenus :

| Epoch | Loss | Test Accuracy |
|---|---|---|
| 1/50 | 2.279 | 24.6% |
| 10/50 | 1.921 | 73.6% |
| 20/50 | 1.633 | 76.9% |
| 30/50 | 1.426 | 79.3% |
| 40/50 | 1.274 | 80.3% |
| 50/50 | 1.160 | **81.3%** |

> **81.3% de précision sur MNIST — sans backpropagation, sans PyTorch, sans GPU** 🔥

Fichiers :
- `hebbian_layer.py` — règle SoftHebb + Soft-WTA
- `network.py` — réseau complet + save/load poids
- `train.py` — pipeline entraînement MNIST

---

## Prochaines étapes

- Pousser vers **90%+** : plus d'epochs Hebbiens, tau plus petit, plus de layers
- Tester sur **CIFAR-10** (le paper annonce 80.3%)
- Explorer une version **100% non-supervisée** sans classifieur final
- Publier les résultats / écrire un article

---

## Objectif final : Refaire toute la recherche en IA from scratch

Scope de la recherche à mener :

- ❌ Ne pas s'appuyer sur les architectures actuelles (Transformer, CNN, RNN...)
- ❌ Ne pas s'appuyer sur la backprop comme méthode d'entraînement
- ✅ Repartir des **premiers principes** : qu'est-ce qu'apprendre ? qu'est-ce que représenter ?
- ✅ Inclure les recherches en **machine learning fondamental**
- ✅ Inclure les recherches en **AGI** dès le départ

> Le but n'est pas d'optimiser ce qui existe — c'est de **remplacer les fondations**

---

## Résumé global

- réduire les params → insuffisant
- améliorer dataset → insuffisant
- optimiser archi → utile mais pas suffisant
- optimiser training actuel → limite atteinte
- même 10M params → trop lent → preuve que le problème est fondamental
- **SoftHebb proof of concept → 81.3% MNIST sans backprop ✅**

➡️ besoin d'une **rupture complète** : nouvelle unité de base, nouvelle méthode d'apprentissage, nouvelle architecture — tout from scratch
