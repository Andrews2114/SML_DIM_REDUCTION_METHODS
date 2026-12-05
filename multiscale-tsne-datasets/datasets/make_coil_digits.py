"""COIL-20 loops + handwritten digits (1720 images, 32x32 -> PCA 50).

- COIL-20 processed (coil-20-proc.zip, Columbia CAVE): odd objects 1,3,...,19 x 72 poses = 720 images,
  greyscale, resized to 32x32 (bilinear), scaled to [0, 1].
- 1000 sklearn digits, 100 per class chosen with np.random.RandomState(0), upscaled 8x8 -> 32x32
  (bilinear), scaled to [0, 1].
- Stacked (1720 x 1024), then PCA(50, random_state=0).

Columns: label (0-9 = COIL objects 1,3,...,19; 10-19 = digits 0-9), source ('coil'/'digit'),
coil_object (1-19 or -1), pose (0-71 or -1), digit (0-9 or -1).
The .npz also stores the raw 1024 pixels per image (X_pixels).
Usage: python -m datasets.make_coil_digits [path/to/coil-20-proc.zip]
       (downloads the zip into raw/ if no path is given and it is not there yet)
"""
import io, os, sys, re, zipfile, urllib.request
import numpy as np
from PIL import Image
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from datasets.io import save

URL = "http://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-20/coil-20-proc.zip"
CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "raw", "coil-20-proc.zip")


def resize(img, size=32):
    return np.asarray(Image.fromarray(np.asarray(img, np.float32), mode="F").resize((size, size), Image.BILINEAR))


def coil(zip_path):
    if not os.path.exists(zip_path):
        os.makedirs(os.path.dirname(zip_path), exist_ok=True)
        print("downloading", URL)
        urllib.request.urlretrieve(URL, zip_path)
    imgs, obj, pose = [], [], []
    with zipfile.ZipFile(zip_path) as z:
        for f in z.namelist():
            m = re.search(r"obj(\d+)__(\d+)\.png$", f)
            if not m or int(m.group(1)) % 2 == 0:
                continue
            g = np.asarray(Image.open(io.BytesIO(z.read(f))).convert("L"), np.float32)
            imgs.append(resize(g) / 255.0); obj.append(int(m.group(1))); pose.append(int(m.group(2)))
    order = np.lexsort((pose, obj))
    return np.array(imgs)[order], np.array(obj)[order], np.array(pose)[order]


def digits(n_per_class=100, seed=0):
    D = load_digits()
    r = np.random.RandomState(seed)
    idx = np.concatenate([r.choice(np.where(D.target == c)[0], n_per_class, replace=False) for c in range(10)])
    imgs = np.array([resize(D.images[i]) for i in idx]) / 16.0
    return np.clip(imgs, 0, 1), D.target[idx]


def main(zip_path=CACHE):
    ci, cobj, cpose = coil(zip_path)
    assert len(ci) == 720, len(ci)
    di, dlab = digits()
    pixels = np.vstack([ci.reshape(720, -1), di.reshape(1000, -1)])
    X = PCA(50, random_state=0).fit_transform(pixels)
    nC, nD = 720, 1000
    save("coil_digits", X, dict(
        label=np.concatenate([(cobj - 1) // 2, 10 + dlab]),
        source=np.array(["coil"] * nC + ["digit"] * nD),
        coil_object=np.concatenate([cobj, -np.ones(nD, int)]),
        pose=np.concatenate([cpose, -np.ones(nD, int)]),
        digit=np.concatenate([-np.ones(nC, int), dlab])),
        extra=dict(X_pixels=pixels.astype(np.float32)))


if __name__ == "__main__":
    main(*sys.argv[1:])
