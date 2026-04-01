import numpy as np
import os, gzip, struct, urllib.request
from network import SoftHebbNet

MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES  = ["train-images-idx3-ubyte.gz","train-labels-idx1-ubyte.gz",
          "t10k-images-idx3-ubyte.gz","t10k-labels-idx1-ubyte.gz"]

def download(data_dir="data"):
    os.makedirs(data_dir, exist_ok=True)
    for f in FILES:
        p = os.path.join(data_dir, f)
        if not os.path.exists(p):
            print(f"  Téléchargement {f}...")
            urllib.request.urlretrieve(MIRROR + f, p)

def load_images(p):
    with gzip.open(p,"rb") as f:
        _,n,r,c = struct.unpack(">IIII", f.read(16))
        return np.frombuffer(f.read(),dtype=np.uint8).reshape(n,r*c).astype(np.float32)/255.

def load_labels(p):
    with gzip.open(p,"rb") as f:
        _,n = struct.unpack(">II", f.read(8))
        return np.frombuffer(f.read(),dtype=np.uint8).astype(np.int32)

def one_hot(y, c=10):
    oh = np.zeros((len(y),c), dtype=np.float32)
    oh[np.arange(len(y)), y] = 1.
    return oh

def batches(X, y, bs, shuffle=True):
    idx = np.random.permutation(len(X)) if shuffle else np.arange(len(X))
    for s in range(0, len(X), bs):
        b = idx[s:s+bs]
        yield X[b], y[b]


def train():
    print("=== SoftHebb — Proof of Concept MNIST ===")
    print("(Implémentation fidèle au paper 2209.11883)\n")

    try:
        download()
        X_tr = load_images("data/train-images-idx3-ubyte.gz")
        y_tr = load_labels("data/train-labels-idx1-ubyte.gz")
        X_te = load_images("data/t10k-images-idx3-ubyte.gz")
        y_te = load_labels("data/t10k-labels-idx1-ubyte.gz")
        print("MNIST chargé ✅\n")
    except Exception as e:
        print(f"⚠️  MNIST indispo — données synthétiques\n")
        np.random.seed(42)
        X_tr = np.random.rand(5000,784).astype(np.float32)
        y_tr = np.random.randint(0,10,5000).astype(np.int32)
        X_te = np.random.rand(1000,784).astype(np.float32)
        y_te = np.random.randint(0,10,1000).astype(np.int32)

    model = SoftHebbNet(lr_hebb=0.02, lr_clf=0.1, tau=0.1)
    BS = 256

    # ── Phase 1 : Hebbian greedy layer-by-layer ──
    # On entraîne layer 1, puis layer 2 séparément (comme dans le paper)
    HEBB_EP = 3

    print(f"── Phase 1a : Layer 1 Hebbian ({HEBB_EP} epochs) ──")
    for ep in range(1, HEBB_EP+1):
        for xb, _ in batches(X_tr, y_tr, BS):
            model.hebb1(xb, train=True)
        # Stats
        h1 = model.hebb1(X_tr[:1000], train=False)
        print(f"  Epoch {ep}/{HEBB_EP} — h1 mean: {h1.mean():.4f}, std: {h1.std():.4f}")

    print(f"\n── Phase 1b : Layer 2 Hebbian ({HEBB_EP} epochs) ──")
    for ep in range(1, HEBB_EP+1):
        for xb, _ in batches(X_tr, y_tr, BS):
            h1 = np.maximum(model.hebb1(xb, train=False), 0)
            model.hebb2(h1, train=True)
        h2 = model.get_features(X_tr[:1000], train=False)
        print(f"  Epoch {ep}/{HEBB_EP} — h2 mean: {h2.mean():.4f}, std: {h2.std():.4f}")

    # ── Phase 2 : Classifieur ──
    CLF_EP = 50
    print(f"\n── Phase 2 : Classifieur ({CLF_EP} epochs) ──")
    best_acc = 0
    for ep in range(1, CLF_EP+1):
        losses = []
        for xb, yb in batches(X_tr, y_tr, BS):
            h = model.get_features(xb, train=False)
            losses.append(model.clf_step(h, one_hot(yb)))

        if ep % 10 == 0 or ep == 1:
            acc_te = model.accuracy(X_te, y_te)
            best_acc = max(best_acc, acc_te)
            print(f"  Epoch {ep:02d}/{CLF_EP} | Loss: {np.mean(losses):.4f} | Test: {acc_te*100:.1f}%")

    model.save("weights.npz")
    print(f"\n✅ Accuracy finale : {model.accuracy(X_te, y_te)*100:.2f}%")
    print(f"🏆 Meilleure accuracy : {best_acc*100:.2f}%")


if __name__ == "__main__":
    train()
