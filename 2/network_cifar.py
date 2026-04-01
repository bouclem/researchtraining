import numpy as np
from hebbian_conv import SoftHebbConv, avg_pool2d


class SoftHebbCIFAR:
    """
    Architecture SoftHebb pour CIFAR-10.
    Inspirée du paper (2209.11883) — couches conv Hebbienne + classifieur linéaire.

    Architecture :
        Conv Hebb 1 : (3, 32, 32) → 64 filtres 5x5 → (64, 28, 28) → pool → (64, 14, 14)
        Conv Hebb 2 : (64, 14, 14) → 128 filtres 3x3 → (128, 12, 12) → pool → (128, 6, 6)
        Conv Hebb 3 : (128, 6, 6) → 256 filtres 3x3, pad=1 → (256, 6, 6) → pool → (256, 3, 3)
        Flatten → 256*3*3 = 2304
        Classifieur linéaire : 2304 → 10
    """

    def __init__(self, lr_hebb=0.02, lr_clf=0.05, tau=0.1):
        self.conv1 = SoftHebbConv(3,   64,  kernel_size=5, stride=1, pad=0, lr=lr_hebb, tau=tau)
        self.conv2 = SoftHebbConv(64,  128, kernel_size=3, stride=1, pad=0, lr=lr_hebb, tau=tau)
        self.conv3 = SoftHebbConv(128, 256, kernel_size=3, stride=1, pad=1, lr=lr_hebb, tau=tau)

        feat_size = 256 * 3 * 3
        self.W_clf = np.random.randn(feat_size, 10) * 0.01
        self.b_clf = np.zeros(10)
        self.lr_clf = lr_clf

    def softmax(self, z):
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / (e.sum(axis=1, keepdims=True) + 1e-8)

    def get_features(self, x, train=True):
        """x : (N, 3, 32, 32)"""
        # Conv 1 + ReLU + pool
        h = self.conv1(x, train=train)         # (N, 64, 28, 28)
        h = np.maximum(h, 0)
        h = avg_pool2d(h, size=2)              # (N, 64, 14, 14)

        # Conv 2 + ReLU + pool
        h = self.conv2(h, train=train)         # (N, 128, 12, 12)
        h = np.maximum(h, 0)
        h = avg_pool2d(h, size=2)              # (N, 128, 6, 6)

        # Conv 3 + ReLU + pool
        h = self.conv3(h, train=train)         # (N, 256, 6, 6)
        h = np.maximum(h, 0)
        h = avg_pool2d(h, size=2)              # (N, 256, 3, 3)

        # Flatten
        return h.reshape(h.shape[0], -1)       # (N, 2304)

    def clf_step(self, h, y_oh):
        probs = self.softmax(h @ self.W_clf + self.b_clf)
        delta = (probs - y_oh) / h.shape[0]
        self.W_clf -= self.lr_clf * (h.T @ delta)
        self.b_clf -= self.lr_clf * delta.sum(axis=0)
        return -np.mean(np.sum(y_oh * np.log(probs + 1e-8), axis=1))

    def predict(self, x):
        h = self.get_features(x, train=False)
        return np.argmax(self.softmax(h @ self.W_clf + self.b_clf), axis=1)

    def accuracy(self, x, y, batch_size=128):
        preds = []
        for i in range(0, len(x), batch_size):
            preds.append(self.predict(x[i:i+batch_size]))
        return np.mean(np.concatenate(preds) == y)

    def save(self, path="weights_cifar.npz"):
        np.savez(path,
            W1=self.conv1.W, W2=self.conv2.W, W3=self.conv3.W,
            W_clf=self.W_clf, b_clf=self.b_clf)
        print(f"Poids sauvegardés → {path}")

    def load(self, path="weights_cifar.npz"):
        d = np.load(path)
        self.conv1.W = d["W1"]
        self.conv2.W = d["W2"]
        self.conv3.W = d["W3"]
        self.W_clf   = d["W_clf"]
        self.b_clf   = d["b_clf"]
        print(f"Poids chargés ← {path}")
