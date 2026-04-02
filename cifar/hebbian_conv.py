import numpy as np


def im2col(x, kh, kw, stride=1, pad=0):
    """
    im2col vectorisé — zéro boucle Python.
    x : (N, C, H, W)
    retourne : (N, C*kh*kw, out_h*out_w)
    """
    N, C, H, W = x.shape
    if pad > 0:
        x = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')
    out_h = (H + 2*pad - kh) // stride + 1
    out_w = (W + 2*pad - kw) // stride + 1

    # Index des lignes et colonnes — vectorisé
    i0 = np.repeat(np.arange(kh), kw)
    i0 = np.tile(i0, C)
    i1 = stride * np.repeat(np.arange(out_h), out_w)

    j0 = np.tile(np.arange(kw), kh * C)
    j1 = stride * np.tile(np.arange(out_w), out_h)

    i = i0.reshape(-1, 1) + i1.reshape(1, -1)  # (C*kh*kw, out_h*out_w)
    j = j0.reshape(-1, 1) + j1.reshape(1, -1)

    k = np.repeat(np.arange(C), kh * kw).reshape(-1, 1)  # (C*kh*kw, 1)

    cols = x[:, k, i, j]  # (N, C*kh*kw, out_h*out_w) — un seul indexing numpy
    return cols, out_h, out_w


def avg_pool2d(x, size=2):
    N, C, H, W = x.shape
    oh, ow = H // size, W // size
    return x[:, :, :oh*size, :ow*size].reshape(N, C, oh, size, ow, size).mean(axis=(3, 5))


class SoftHebbConv:
    def __init__(self, in_channels, out_channels, kernel_size=5,
                 stride=1, pad=0, lr=0.01, tau=0.1):
        self.in_ch  = in_channels
        self.out_ch = out_channels
        self.ksize  = kernel_size
        self.stride = stride
        self.pad    = pad
        self.lr     = lr
        self.tau    = tau

        fan_in = in_channels * kernel_size * kernel_size
        W = np.random.randn(out_channels, fan_in) * np.sqrt(2.0 / fan_in)
        self.W = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-8)

    def forward(self, x, train=True):
        N = x.shape[0]
        cols, out_h, out_w = im2col(x, self.ksize, self.ksize, self.stride, self.pad)

        col_norm = cols / (np.linalg.norm(cols, axis=1, keepdims=True) + 1e-8)
        col_flat = col_norm.transpose(0, 2, 1)       # (N, P, fan_in)
        z_flat   = col_flat @ self.W.T               # (N, P, out_ch)

        z_shift  = z_flat - z_flat.max(axis=2, keepdims=True)
        exp_z    = np.exp(z_shift / self.tau)
        y_flat   = exp_z / (exp_z.sum(axis=2, keepdims=True) + 1e-8)

        if train:
            self._update(col_flat, y_flat)

        return z_flat.transpose(0, 2, 1).reshape(N, self.out_ch, out_h, out_w)

    def _update(self, col_flat, y_flat):
        x_all = col_flat.reshape(-1, col_flat.shape[-1])
        y_all = y_flat.reshape(-1, self.out_ch)
        total = x_all.shape[0]

        hebb = y_all.T @ x_all / total
        y2   = (y_all ** 2).sum(axis=0) / total
        anti = y2[:, None] * self.W

        self.W += self.lr * (hebb - anti)
        self.W /= np.linalg.norm(self.W, axis=1, keepdims=True) + 1e-8

    def __call__(self, x, train=True):
        return self.forward(x, train=train)
