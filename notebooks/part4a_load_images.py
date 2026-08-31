import numpy as np
from PIL import Image
import glob
import time
import os

IMG_SIZE = 64

# Windows project path
BASE = r"data/image/engine image/casting_data/casting_data"


def load_split(split):
    X, y, paths = [], [], []

    for label, cls in enumerate(["ok_front", "def_front"]):
        folder = os.path.join(BASE, split, cls)
        files = sorted(glob.glob(os.path.join(folder, "*.jpeg")))

        print(f"{split}/{cls}: {len(files)} images")

        for f in files:
            im = Image.open(f).convert("L").resize((IMG_SIZE, IMG_SIZE))
            X.append(np.asarray(im, dtype=np.float32) / 255.0)
            y.append(label)
            paths.append(f)

    return np.array(X), np.array(y, dtype=np.int64), paths


t0 = time.time()

Xtr, ytr, ptr = load_split("train")
Xte, yte, pte = load_split("test")

print("loaded", Xtr.shape, Xte.shape,
      "in", round(time.time() - t0, 1), "s")

if len(ytr) > 0:
    print("train class balance:", np.bincount(ytr))

if len(yte) > 0:
    print("test class balance:", np.bincount(yte))

# Create output directory
os.makedirs("data/processed", exist_ok=True)

np.savez_compressed(
    "data/processed/casting_images.npz",
    Xtr=Xtr,
    ytr=ytr,
    Xte=Xte,
    yte=yte
)

with open("data/processed/casting_paths.txt", "w") as f:
    f.write("\n".join(ptr + ["---TEST---"] + pte))

print("saved successfully")