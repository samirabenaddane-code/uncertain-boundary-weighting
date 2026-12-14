"""Write one fixed SUIM split without train/test copies. Run from the repository folder."""
import json
import pathlib
import random

import numpy as np
from PIL import Image

root = pathlib.Path("data/SUIM")


def feats(split):
    ids, out = [], []
    for p in sorted((root / split / "images").iterdir()):
        with Image.open(p) as im:
            g = np.asarray(im.convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float32).ravel()
        g = g - g.mean()
        out.append(g / (np.linalg.norm(g) + 1e-6))
        ids.append(p.stem)
    return ids, np.stack(out)


tr, ftr = feats("train_val")
te, fte = feats("TEST")
x = fte @ ftr.T
drop = {tr[j]: te[int(x[:, j].argmax())] for j in np.where(x.max(0) > 0.97)[0]}
drop["f_r_1356_"] = "f_r_1410_"  # same scene, confirmed by eye
keep = [i for i, n in enumerate(tr) if n not in drop]

# Group near-identical training images so a group never spans train and val.
s = ftr[keep] @ ftr[keep].T
parent = list(range(len(keep)))


def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


for a, b in zip(*np.where(np.triu(s, 1) > 0.97)):
    parent[find(int(a))] = find(int(b))
groups = {}
for k in range(len(keep)):
    groups.setdefault(find(k), []).append(tr[keep[k]])
gs = sorted(groups.values())
random.Random(20261213).shuffle(gs)
target, val, train = round(0.15 * len(keep)), [], []
for g in gs:
    (val if len(val) < target else train).extend(g)
assert not (set(val) & set(train)) and not (set(drop) & set(val + train))
split = {"train": sorted(train), "val": sorted(val), "test": te,
         "excluded_from_train_val": drop,
         "note": "Excluded images copy or closely match the test image named beside them."}
(root / "split.json").write_text(json.dumps(split, indent=1), encoding="utf-8")
print("train", len(train), "val", len(val), "test", len(te), "excluded", len(drop),
      "lookalike groups", sum(len(g) > 1 for g in gs))
