import os

# Force NumPy à utiliser tous les threads CPU dispo
os.environ["OMP_NUM_THREADS"]     = "16"
os.environ["MKL_NUM_THREADS"]     = "16"
os.environ["OPENBLAS_NUM_THREADS"]= "16"
os.environ["NUMEXPR_NUM_THREADS"] = "16"

import numpy as np
import urllib.request, tarfile, pickle
from network_cifar import SoftHebbCIFAR
from hebbian_conv import avg_pool2d

CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
DATA_DIR  = os.path.join(os.path.dirname(__file__), "data")  # cifar/data/


def download_cifar():
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, "cifar-10-python.tar.gz")
    if not os.path.exists(os.path.join(DATA_DIR, "cifar-10-batches-py")):
        if not os.path.exists(path):
            print("  Téléchargement CIFAR-10 (~170MB)...")
            urllib.request.urlretrieve(CIFAR_URL, path)
        print("  Extraction...")
        with tarfile.open(path, "r:gz") as tar:
            tar.extractall(DATA_DIR)


def load_cifar():
    base = os.path.join(DATA_DIR, "cifar-10-batches-py")
    X_list, y_list = [], []
    for i in range(1, 6):
        with open(os.path.join(base, f"data_batch_{i}"), "rb") as f:
            d = pickle.load(f, encoding="bytes")
        X_list.append(d[b"data"])
        y_list.extend(d[b"labels"])
    X_tr = np.array(X_list).reshape(-1, 3, 32, 32).astype(np.float32) / 255.
    y_tr = np.array(y_list, dtype=np.int32)
    with open(os.path.join(base, "test_batch"), "rb") as f:
        d = pickle.load(f, encoding="bytes")
    X_te = d[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.
    y_te = np.array(d[b"labels"], dtype=np.int32)
    return X_tr, y_tr, X_te, y_te


def normalize(X, mean=None, std=None):
    if mean is None:
        mean = X.mean(axis=(0, 2, 3), keepdims=True)
        std  = X.std(axis=(0, 2, 3), keepdims=True) + 1e-8
    return (X - mean) / std, mean, std


def one_hot(y, c=10):
    oh = np.zeros((len(y), c), dtype=np.float32)
    oh[np.arange(len(y)), y] = 1.
    return oh


def batches(X, y, bs, shuffle=True):
    idx = np.random.permutation(len(X)) if shuffle else np.arange(len(X))
    for s in range(0, len(X), bs):
        b = idx[s:s+bs]
        yield X[b], y[b]


def train():
    print("=== SoftHebb CIFAR-10 — Conv Hebbian ===\n")

    try:
        download_cifar()
        X_tr, y_tr, X_te, y_te = load_cifar()
        print("CIFAR-10 chargé ✅\n")
    except Exception as e:
        print(f"⚠️  CIFAR indispo ({e}) — données synthétiques 32x32\n")
        np.random.seed(42)
        X_tr = np.random.rand(2000, 3, 32, 32).astype(np.float32)
        y_tr = np.random.randint(0, 10, 2000).astype(np.int32)
        X_te = np.random.rand(500, 3, 32, 32).astype(np.float32)
        y_te = np.random.randint(0, 10, 500).astype(np.int32)

    X_tr, mean, std = normalize(X_tr)
    X_te, _, _      = normalize(X_te, mean, std)
    print(f"Train: {X_tr.shape[0]} | Test: {X_te.shape[0]}\n")

    model = SoftHebbCIFAR(lr_hebb=0.02, lr_clf=0.05, tau=0.1)
    BS = 64

    HEBB_EP = 3

    # ── Phase 1a : Conv1 ──
    print(f"── Phase 1a : Conv1 Hebbian ({HEBB_EP} epochs) ──")
    for ep in range(1, HEBB_EP+1):
        for xb, _ in batches(X_tr, y_tr, BS):
            model.conv1(xb, train=True)
        h = np.maximum(model.conv1(X_tr[:100], train=False), 0)
        print(f"  Epoch {ep}/{HEBB_EP} — mean: {h.mean():.4f}, std: {h.std():.4f}")

    # ── Phase 1b : Conv2 ──
    print(f"\n── Phase 1b : Conv2 Hebbian ({HEBB_EP} epochs) ──")
    for ep in range(1, HEBB_EP+1):
        for xb, _ in batches(X_tr, y_tr, BS):
            h1 = avg_pool2d(np.maximum(model.conv1(xb, train=False), 0), 2)
            model.conv2(h1, train=True)
        h1s = avg_pool2d(np.maximum(model.conv1(X_tr[:100], train=False), 0), 2)
        h2  = np.maximum(model.conv2(h1s, train=False), 0)
        print(f"  Epoch {ep}/{HEBB_EP} — mean: {h2.mean():.4f}, std: {h2.std():.4f}")

    # ── Phase 1c : Conv3 ──
    print(f"\n── Phase 1c : Conv3 Hebbian ({HEBB_EP} epochs) ──")
    for ep in range(1, HEBB_EP+1):
        for xb, _ in batches(X_tr, y_tr, BS):
            h1 = avg_pool2d(np.maximum(model.conv1(xb, train=False), 0), 2)
            h2 = avg_pool2d(np.maximum(model.conv2(h1, train=False), 0), 2)
            model.conv3(h2, train=True)
        feat = model.get_features(X_tr[:100], train=False)
        print(f"  Epoch {ep}/{HEBB_EP} — features: mean={feat.mean():.4f}, std={feat.std():.4f}")

    # ── Phase 2 : Classifieur ──
    CLF_EP = 50
    print(f"\n── Phase 2 : Classifieur ({CLF_EP} epochs) ──")
    best = 0
    for ep in range(1, CLF_EP+1):
        losses = []
        for xb, yb in batches(X_tr, y_tr, BS):
            h = model.get_features(xb, train=False)
            losses.append(model.clf_step(h, one_hot(yb)))

        if ep % 10 == 0 or ep == 1:
            acc = model.accuracy(X_te, y_te)
            best = max(best, acc)
            print(f"  Epoch {ep:02d}/{CLF_EP} | Loss: {np.mean(losses):.4f} | Test: {acc*100:.1f}%")

    model.save(os.path.join(os.path.dirname(__file__), "weights_cifar.npz"))
    print(f"\n✅ Accuracy finale : {model.accuracy(X_te, y_te)*100:.2f}%")
    print(f"🏆 Meilleure : {best*100:.2f}%")


if __name__ == "__main__":
    train()
