import numpy as np


class SoftHebbLayer:
    """
    Implémentation fidèle au paper "Hebbian Deep Learning Without Feedback" (2022).
    
    La règle SoftHebb dérivée du paper :
        Δw_i = y_i * (x - y_i * w_i)   ← anti-Hebbian pour les non-winners
    
    Le Soft-WTA est un VRAI softmax sur les pré-activations (pas un percentile).
    Le résultat : un seul neurone "gagne" doucement, les autres sont inhibés.
    """

    def __init__(self, input_size, output_size, lr=0.01, tau=1.0):
        """
        tau : température du softmax WTA
              tau petit → WTA dur (un seul winner)
              tau grand → tous les neurones s'activent pareil
        """
        # Init aléatoire, normalisée par neurone
        W = np.random.randn(output_size, input_size)
        self.W = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-8)
        self.lr = lr
        self.tau = tau

    def forward(self, x, train=True):
        """
        x : (batch, input_size) — pas forcément normalisé
        """
        # Normalise l'input par exemple
        x_norm = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)

        # Pré-activations
        z = x_norm @ self.W.T   # (batch, output_size)

        # Soft-WTA via softmax (température tau)
        z_shift = z - z.max(axis=1, keepdims=True)
        exp_z = np.exp(z_shift / self.tau)
        y = exp_z / (exp_z.sum(axis=1, keepdims=True) + 1e-8)   # (batch, output)

        if train:
            self._update(x_norm, y)

        # Retourne les pré-activations z (pas y) comme features pour la couche suivante
        # → plus d'information que les probabilités softmax
        return z

    def _update(self, x_norm, y):
        """
        Règle SoftHebb du paper :
        Pour chaque neurone i :
            Δw_i = lr * mean_batch[ y_i * (x - y_i * w_i) ]
        
        Forme vectorisée :
            ΔW = lr * (y^T @ x_norm - diag(y^T @ y) @ W) / batch
        """
        batch = x_norm.shape[0]

        # Terme Hebbian : corrélation pré/post synaptique
        hebb = y.T @ x_norm / batch            # (output, input)

        # Terme anti-Hebbian : y_i² * w_i (normalisation des poids)
        y2 = (y ** 2).sum(axis=0) / batch      # (output,)
        anti = y2[:, None] * self.W             # (output, input)

        dW = hebb - anti
        self.W += self.lr * dW

        # Re-normalise chaque vecteur de poids (norme unitaire)
        norms = np.linalg.norm(self.W, axis=1, keepdims=True)
        self.W /= norms + 1e-8

    def __call__(self, x, train=True):
        return self.forward(x, train=train)
