import numpy as np
from hebbian_layer import SoftHebbLayer


class SoftHebbNet:
    """
    Architecture fidèle au paper SoftHebb :
    - Couches Hebbienne entraînées de manière greedy (l'une après l'autre)
    - Classifieur linéaire final (seule partie supervisée)
    """

    def __init__(self, lr_hebb=0.02, lr_clf=0.1, tau=0.1):
        # tau petit = compétition forte entre neurones = features plus distinctes
        self.hebb1 = SoftHebbLayer(784, 1000, lr=lr_hebb, tau=tau)
        self.hebb2 = SoftHebbLayer(1000, 500, lr=lr_hebb, tau=tau)

        # Classifieur linéaire final
        self.W_clf = np.random.randn(500, 10) * 0.01
        self.b_clf = np.zeros(10)
        self.lr_clf = lr_clf

    def softmax(self, z):
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / (e.sum(axis=1, keepdims=True) + 1e-8)

    def get_features(self, x, train=True):
        h1 = self.hebb1(x, train=train)
        # ReLU entre les couches pour couper les valeurs négatives
        h1 = np.maximum(h1, 0)
        h2 = self.hebb2(h1, train=train)
        h2 = np.maximum(h2, 0)
        return h2

    def clf_step(self, h, y_oh):
        """Update du classifieur uniquement (cross-entropy + descente de gradient)."""
        probs = self.softmax(h @ self.W_clf + self.b_clf)
        delta = (probs - y_oh) / h.shape[0]
        self.W_clf -= self.lr_clf * (h.T @ delta)
        self.b_clf -= self.lr_clf * delta.sum(axis=0)
        loss = -np.mean(np.sum(y_oh * np.log(probs + 1e-8), axis=1))
        return loss

    def predict(self, x):
        h = self.get_features(x, train=False)
        return np.argmax(self.softmax(h @ self.W_clf + self.b_clf), axis=1)

    def accuracy(self, x, y):
        return np.mean(self.predict(x) == y)

    def save(self, path="weights.npz"):
        np.savez(path,
            W1=self.hebb1.W, W2=self.hebb2.W,
            W_clf=self.W_clf, b_clf=self.b_clf)
        print(f"Poids sauvegardés → {path}")

    def load(self, path="weights.npz"):
        d = np.load(path)
        self.hebb1.W = d["W1"]
        self.hebb2.W = d["W2"]
        self.W_clf   = d["W_clf"]
        self.b_clf   = d["b_clf"]
        print(f"Poids chargés ← {path}")
