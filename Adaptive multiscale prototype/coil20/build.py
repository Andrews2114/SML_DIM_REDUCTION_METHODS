import re, glob, numpy as np
from PIL import Image
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
SZ = 32
files = sorted(glob.glob('raw/coil-20-proc/*.png'))
obj = np.array([int(re.search(r'obj(\d+)__', f).group(1)) for f in files]); pose = np.array([int(re.search(r'__(\d+)\.png', f).group(1)) for f in files])
C = np.array([np.asarray(Image.open(f).convert('L').resize((SZ, SZ), Image.BILINEAR), float).ravel() / 255 for f in files])
d = load_digits(); rng = np.random.RandomState(0)
di = np.concatenate([rng.choice(np.where(d.target == c)[0], 100, replace=False) for c in range(10)])
Dg = np.array([np.asarray(Image.fromarray((d.images[i] / 16 * 255).astype(np.uint8)).resize((SZ, SZ), Image.BILINEAR), float).ravel() / 255 for i in di])
# A: COIL alone
XA = PCA(50, random_state=0).fit_transform(C)
# B: 10 COIL objects (odd ids, 720 images) + 1000 digits (100 per class)
keep = obj % 2 == 1
XB_raw = np.vstack([C[keep], Dg]); XB = PCA(50, random_state=0).fit_transform(XB_raw)
grpB = np.r_[obj[keep] - 1, 100 + d.target[di]]          # group label: COIL object id-1, digits 100+class
np.savez('coil_sets.npz', XA=XA, objA=obj, poseA=pose, XB=XB, grpB=grpB, poseB=np.r_[pose[keep], -np.ones(1000, int)], iscoilB=np.r_[np.ones(keep.sum(), bool), np.zeros(1000, bool)])
print('A', XA.shape, 'B', XB.shape)
