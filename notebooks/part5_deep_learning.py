
import numpy as np
import time
import json
import os

rng = np.random.default_rng(42)


def im2col(x, kh, kw, stride=1, pad=1):
    N, C, H, W = x.shape

    xp = np.pad(
        x,
        ((0, 0), (0, 0), (pad, pad), (pad, pad))
    )

    Ho = (H + 2 * pad - kh) // stride + 1
    Wo = (W + 2 * pad - kw) // stride + 1

    cols = np.zeros(
        (N, C, kh, kw, Ho, Wo),
        dtype=x.dtype
    )

    for i in range(kh):
        i_max = i + stride * Ho

        for j in range(kw):
            j_max = j + stride * Wo

            cols[:, :, i, j, :, :] = xp[
                :, :, i:i_max:stride, j:j_max:stride
            ]

    cols = cols.transpose(
        0, 4, 5, 1, 2, 3
    ).reshape(N * Ho * Wo, -1)

    return cols, Ho, Wo


def col2im(cols, x_shape, kh, kw, stride=1, pad=1):
    N, C, H, W = x_shape

    Ho = (H + 2 * pad - kh) // stride + 1
    Wo = (W + 2 * pad - kw) // stride + 1

    cols_r = cols.reshape(
        N, Ho, Wo, C, kh, kw
    ).transpose(0, 3, 4, 5, 1, 2)

    xp = np.zeros(
        (N, C, H + 2 * pad, W + 2 * pad),
        dtype=cols.dtype
    )

    for i in range(kh):
        i_max = i + stride * Ho

        for j in range(kw):
            j_max = j + stride * Wo

            xp[
                :, :, i:i_max:stride, j:j_max:stride
            ] += cols_r[:, :, i, j, :, :]

    if pad == 0:
        return xp

    return xp[:, :, pad:-pad, pad:-pad]


class Adam:

    def __init__(
        self,
        lr=1e-3,
        b1=0.9,
        b2=0.999,
        eps=1e-8
    ):
        self.lr = lr
        self.b1 = b1
        self.b2 = b2
        self.eps = eps

        self.m = {}
        self.v = {}
        self.t = 0

    def step(self, params, grads):

        self.t += 1

        for k in params:

            if k not in self.m:
                self.m[k] = np.zeros_like(params[k])
                self.v[k] = np.zeros_like(params[k])

            self.m[k] = (
                self.b1 * self.m[k]
                + (1 - self.b1) * grads[k]
            )

            self.v[k] = (
                self.b2 * self.v[k]
                + (1 - self.b2) * (grads[k] ** 2)
            )

            mhat = self.m[k] / (
                1 - self.b1 ** self.t
            )

            vhat = self.v[k] / (
                1 - self.b2 ** self.t
            )

            params[k] -= (
                self.lr
                * mhat
                / (np.sqrt(vhat) + self.eps)
            )


class ConvLayer:

    def __init__(self, c_in, c_out, k=3, pad=1):

        scale = np.sqrt(
            2.0 / (c_in * k * k)
        )

        self.W = rng.normal(
            0,
            scale,
            (c_out, c_in, k, k)
        ).astype(np.float32)

        self.b = np.zeros(
            c_out,
            dtype=np.float32
        )

        self.k = k
        self.pad = pad
        self.c_in = c_in
        self.c_out = c_out

    def forward(self, x):

        self.x_shape = x.shape

        N, C, H, W = x.shape

        cols, Ho, Wo = im2col(
            x,
            self.k,
            self.k,
            1,
            self.pad
        )

        self.cols = cols

        Wcol = self.W.reshape(
            self.c_out,
            -1
        ).T

        out = cols @ Wcol + self.b

        out = out.reshape(
            N,
            Ho,
            Wo,
            self.c_out
        ).transpose(
            0,
            3,
            1,
            2
        )

        self.Ho = Ho
        self.Wo = Wo

        return out

    def backward(self, dout):

        N = self.x_shape[0]

        dout_r = dout.transpose(
            0, 2, 3, 1
        ).reshape(
            -1,
            self.c_out
        )

        dW = (
            self.cols.T @ dout_r
        ).T.reshape(self.W.shape)

        db = dout_r.sum(axis=0)

        Wcol = self.W.reshape(
            self.c_out,
            -1
        )

        dcols = dout_r @ Wcol

        dx = col2im(
            dcols,
            self.x_shape,
            self.k,
            self.k,
            1,
            self.pad
        )

        self.grads = {
            "W": dW,
            "b": db
        }

        return dx


class ReLU:

    def forward(self, x):

        self.mask = x > 0

        return x * self.mask

    def backward(self, dout):

        return dout * self.mask


class MaxPool:

    def __init__(self, size=2):

        self.size = size

    def forward(self, x):

        N, C, H, W = x.shape

        s = self.size

        x_r = x.reshape(
            N,
            C,
            H // s,
            s,
            W // s,
            s
        )

        out = x_r.max(
            axis=(3, 5)
        )

        self.x_shape = x.shape

        self.mask = (
            x_r ==
            out[:, :, :, None, :, None]
        )

        return out

    def backward(self, dout):

        N, C, H, W = self.x_shape

        s = self.size

        dout_r = (
            dout[:, :, :, None, :, None]
            * self.mask
        )

        return dout_r.reshape(
            N,
            C,
            H,
            W
        )


class Flatten:

    def forward(self, x):

        self.shape = x.shape

        return x.reshape(
            x.shape[0],
            -1
        )

    def backward(self, dout):

        return dout.reshape(
            self.shape
        )


class Dense:

    def __init__(self, n_in, n_out):

        scale = np.sqrt(
            2.0 / n_in
        )

        self.W = rng.normal(
            0,
            scale,
            (n_in, n_out)
        ).astype(np.float32)

        self.b = np.zeros(
            n_out,
            dtype=np.float32
        )

    def forward(self, x):

        self.x = x

        return x @ self.W + self.b

    def backward(self, dout):

        dW = self.x.T @ dout

        db = dout.sum(axis=0)

        dx = dout @ self.W.T

        self.grads = {
            "W": dW,
            "b": db
        }

        return dx


def sigmoid(x):

    return 1 / (
        1 + np.exp(
            -np.clip(x, -30, 30)
        )
    )


class CNN:

    def __init__(self):

        self.conv1 = ConvLayer(
            1,
            8,
            3,
            1
        )

        self.relu1 = ReLU()

        self.pool1 = MaxPool(2)

        self.conv2 = ConvLayer(
            8,
            16,
            3,
            1
        )

        self.relu2 = ReLU()

        self.pool2 = MaxPool(2)

        self.flat = Flatten()

        self.fc1 = Dense(
            16 * 16 * 16,
            64
        )

        self.relu3 = ReLU()

        self.fc2 = Dense(
            64,
            1
        )

    def forward(self, x):

        h = self.conv1.forward(x)

        h = self.relu1.forward(h)

        h = self.pool1.forward(h)

        h = self.conv2.forward(h)

        h = self.relu2.forward(h)

        h = self.pool2.forward(h)

        h = self.flat.forward(h)

        h = self.fc1.forward(h)

        h = self.relu3.forward(h)

        h = self.fc2.forward(h)

        return sigmoid(h).ravel()

    def backward(self, y_true, y_pred):

        N = len(y_true)

        dout = (
            (y_pred - y_true) / N
        ).reshape(-1, 1)

        dout = self.fc2.backward(dout)

        dout = self.relu3.backward(dout)

        dout = self.fc1.backward(dout)

        dout = self.flat.backward(dout)

        dout = self.pool2.backward(dout)

        dout = self.relu2.backward(dout)

        dout = self.conv2.backward(dout)

        dout = self.pool1.backward(dout)

        dout = self.relu1.backward(dout)

        dout = self.conv1.backward(dout)

    def params_and_grads(self):

        layers = {
            "conv1": self.conv1,
            "conv2": self.conv2,
            "fc1": self.fc1,
            "fc2": self.fc2
        }

        params = {}
        grads = {}

        for name, layer in layers.items():

            params[f"{name}.W"] = layer.W
            params[f"{name}.b"] = layer.b

            grads[f"{name}.W"] = layer.grads["W"]
            grads[f"{name}.b"] = layer.grads["b"]

        return params, grads

    def set_params(self, params):

        self.conv1.W = params["conv1.W"]
        self.conv1.b = params["conv1.b"]

        self.conv2.W = params["conv2.W"]
        self.conv2.b = params["conv2.b"]

        self.fc1.W = params["fc1.W"]
        self.fc1.b = params["fc1.b"]

        self.fc2.W = params["fc2.W"]
        self.fc2.b = params["fc2.b"]


def bce(y_true, y_pred):

    eps = 1e-7

    y_pred = np.clip(
        y_pred,
        eps,
        1 - eps
    )

    return -np.mean(
        y_true * np.log(y_pred)
        + (1 - y_true)
        * np.log(1 - y_pred)
    )


if __name__ == "__main__":

    # Local Windows path
    data = np.load(
        r"data/processed/casting_images.npz"
    )

    Xtr = data["Xtr"]
    ytr = data["ytr"]

    Xte = data["Xte"]
    yte = data["yte"]

    Xtr = Xtr[:, None, :, :]
    Xte = Xte[:, None, :, :]

    ytr = ytr.astype(np.float32)
    yte = yte.astype(np.float32)

    # Balanced training subset
    rng2 = np.random.default_rng(0)

    class0 = np.where(ytr == 0)[0]
    class1 = np.where(ytr == 1)[0]

    n_per_class = min(
        800,
        len(class0),
        len(class1)
    )

    if n_per_class == 0:
        raise ValueError(
            "One of the image classes has zero images. "
            "Check data/processed/casting_images.npz"
        )

    idx0 = rng2.choice(
        class0,
        n_per_class,
        replace=False
    )

    idx1 = rng2.choice(
        class1,
        n_per_class,
        replace=False
    )

    idx = np.concatenate(
        [idx0, idx1]
    )

    rng2.shuffle(idx)

    Xtr_s = Xtr[idx]
    ytr_s = ytr[idx]

    net = CNN()

    opt = Adam(
        lr=1e-3
    )

    batch_size = 32
    epochs = 12

    n = len(Xtr_s)

    history = []

    t0 = time.time()

    for epoch in range(epochs):

        perm = rng2.permutation(n)

        Xs = Xtr_s[perm]
        ys = ytr_s[perm]

        losses = []

        for i in range(
            0,
            n,
            batch_size
        ):

            xb = Xs[i:i + batch_size]
            yb = ys[i:i + batch_size]

            pred = net.forward(xb)

            loss = bce(
                yb,
                pred
            )

            losses.append(loss)

            net.backward(
                yb,
                pred
            )

            params, grads = (
                net.params_and_grads()
            )

            opt.step(
                params,
                grads
            )

            net.set_params(
                params
            )

        # Validation sample
        val_size = min(
            200,
            len(Xte)
        )

        val_idx = rng2.choice(
            len(Xte),
            val_size,
            replace=False
        )

        val_pred = net.forward(
            Xte[val_idx]
        )

        val_acc = (
            (
                (val_pred > 0.5).astype(int)
                == yte[val_idx]
            ).mean()
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": round(
                float(np.mean(losses)),
                4
            ),
            "val_acc_sample": round(
                float(val_acc),
                4
            )
        })

        print(history[-1])

    print(
        "training time:",
        round(
            time.time() - t0,
            1
        ),
        "s"
    )

    # Full test evaluation
    test_proba = []

    for i in range(
        0,
        len(Xte),
        128
    ):

        test_proba.append(
            net.forward(
                Xte[i:i + 128]
            )
        )

    test_proba = np.concatenate(
        test_proba
    )

    test_pred = (
        test_proba > 0.5
    ).astype(int)

    from sklearn.metrics import (
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
        confusion_matrix
    )

    result = {
        "model": "DeepLearning_CNN_numpy",

        "precision": round(
            precision_score(
                yte,
                test_pred
            ),
            4
        ),

        "recall": round(
            recall_score(
                yte,
                test_pred
            ),
            4
        ),

        "f1": round(
            f1_score(
                yte,
                test_pred
            ),
            4
        ),

        "roc_auc": round(
            roc_auc_score(
                yte,
                test_proba
            ),
            4
        ),

        "confusion_matrix":
            confusion_matrix(
                yte,
                test_pred
            ).tolist()
    }

    print(result)

    # Make sure output folders exist
    os.makedirs(
        "plots",
        exist_ok=True
    )

    os.makedirs(
        "data/processed",
        exist_ok=True
    )

    # Save CNN results
    with open(
        "plots/cnn_results.json",
        "w"
    ) as f:

        json.dump(
            {
                "history": history,
                "result": result
            },
            f,
            indent=2
        )

    # Save predictions
    np.savez(
        "data/processed/cnn_preds.npz",
        pred=test_pred,
        proba=test_proba,
        yte=yte
    )

    print("DONE")