import numpy as np


def im2col(x, kh, kw, stride=1, pad=0):
    """
    Transforme un batch d'images en colonnes pour la convolution efficace.
    x : (N, C, H, W)
    retourne : (N, C*kh*kw, out_h*out_w)
    """
    N, C, H, W = x.shape
    if pad > 0:
        x = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')
    out_h = (H + 2*pad - kh) // stride + 1
    out_w = (W + 2*pad - kw) // stride + 1

    cols = np.zeros((N, C, kh, kw, out_h, out_w), dtype=x.dtype)
    for i in range(kh):
        i_max = i + stride * out_h
        for j in range(kw):
            j_max = j + stride * out_w
            cols[:, :, i, j, :, :] = x[:, :, i:i_max:stride, j:j_max:stride]

    # (N, C*kh*kw, out_h*out_w)
    return cols.reshape(N, C * kh * kw, out_h * out_w), out_h, out_w


class SoftHebbConv:
    """
    Couche convolutionnelle Hebbienne avec Soft-WTA.
    Fidèle au paper SoftHebb (2209.11883).

    Chaque filtre = un neurone qui apprend via règle SoftHebb locale.
    Règle : Δw_i = lr * y_i * (x_patch - y_i * w_i)
    """

    def __init__(self, in_channels, out_channels, kernel_size=5,
                 stride=1, pad=0, lr=0.01, tau=0.1):
        self.in_ch  = in_channels
        self.out_ch = out_channels
        self.ksize  = kernel_size
        self.stride = stride
        self.pad    = pad
        self.lr     = lr
        self.tau    = tau

        # Poids : (out_channels, in_channels * kh * kw)
        fan_in = in_channels * kernel_size * kernel_size
        W = np.random.randn(out_channels, fan_in) * np.sqrt(2.0 / fan_in)
        # Normalise chaque filtre
        self.W = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-8)

    def forward(self, x, train=True):
        """
        x : (N, C, H, W)
        retourne : (N, out_ch, out_h, out_w)
        """
        N = x.shape[0]
        cols, out_h, out_w = im2col(x, self.ksize, self.ksize,
                                     self.stride, self.pad)
        # cols : (N, C*k*k, out_h*out_w)

        # Normalise chaque patch
        col_norm = cols / (np.linalg.norm(cols, axis=1, keepdims=True) + 1e-8)

        # (N, out_ch, out_h*out_w) = (N, C*k*k, out_h*out_w) * W^T
        # → reshape pour matmul
        col_flat = col_norm.transpose(0, 2, 1)  # (N, out_h*out_w, C*k*k)
        z_flat = col_flat @ self.W.T             # (N, out_h*out_w, out_ch)

        # Soft-WTA via softmax (température tau) sur les out_ch neurones
        z_shift = z_flat - z_flat.max(axis=2, keepdims=True)
        exp_z = np.exp(z_shift / self.tau)
        y_flat = exp_z / (exp_z.sum(axis=2, keepdims=True) + 1e-8)
        # y_flat : (N, out_h*out_w, out_ch)

        if train:
            self._update(col_flat, y_flat)

        # Retourne les pré-activations z (avant softmax) comme features
        z_out = z_flat.transpose(0, 2, 1).reshape(N, self.out_ch, out_h, out_w)
        return z_out

    def _update(self, col_flat, y_flat):
        """
        Règle SoftHebb vectorisée sur tous les patches du batch.
        col_flat : (N, out_h*out_w, C*k*k)
        y_flat   : (N, out_h*out_w, out_ch)
        """
        N, P, _ = col_flat.shape  # P = out_h * out_w patches

        # Flatten batch + patches : (N*P, C*k*k) et (N*P, out_ch)
        x_all = col_flat.reshape(-1, col_flat.shape[-1])   # (N*P, fan_in)
        y_all = y_flat.reshape(-1, self.out_ch)             # (N*P, out_ch)

        total = x_all.shape[0]

        # Terme Hebbian : y^T @ x  → (out_ch, fan_in)
        hebb = y_all.T @ x_all / total

        # Terme anti-Hebbian : diag(y^T y) @ W
        y2 = (y_all ** 2).sum(axis=0) / total  # (out_ch,)
        anti = y2[:, None] * self.W

        self.W += self.lr * (hebb - anti)

        # Re-normalise
        self.W /= np.linalg.norm(self.W, axis=1, keepdims=True) + 1e-8

    def __call__(self, x, train=True):
        return self.forward(x, train=train)


def avg_pool2d(x, size=2):
    """Average pooling simple (size x size, stride=size)."""
    N, C, H, W = x.shape
    oh, ow = H // size, W // size
    out = x[:, :, :oh*size, :ow*size].reshape(N, C, oh, size, ow, size)
    return out.mean(axis=(3, 5))
