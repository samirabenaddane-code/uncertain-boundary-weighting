"""SUIM loading. Real files only: anything missing raises an error."""
import hashlib
import json
import pathlib

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Colour statistics expected by the pretrained encoder.
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLASSES = ["water", "diver", "plant", "wreck", "robot", "reef", "fish", "floor"]


def find_root():
    """Find the project folder, so the code also works from the copy stage 12 makes."""
    for d in pathlib.Path(__file__).resolve().parents:
        if (d / "data" / "SUIM" / "split.json").is_file():
            return d
    raise FileNotFoundError("data/SUIM/split.json not found. This experiment never uses substitute data.")


def load_split(root, name, size, device):
    """Return uint8 images [N,3,S,S] and masks [N,S,S] for 'train', 'val' or 'test'."""
    base = root / "data" / "SUIM"
    ids = json.loads((base / "split.json").read_text(encoding="utf-8"))[name]
    folder = base / ("TEST" if name == "test" else "train_val")
    xs, ys = [], []
    for i in ids:
        with Image.open(folder / "images" / f"{i}.jpg") as im:
            xs.append(np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR)))
        with Image.open(folder / "masks" / f"{i}.bmp") as m:
            if m.mode != "L":
                raise ValueError(f"mask {i} is not single-channel")
            y = np.asarray(m.resize((size, size), Image.NEAREST))
        if y.max() >= len(CLASSES):
            raise ValueError(f"mask {i} has an unknown class id {y.max()}")
        ys.append(y)
    x = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).contiguous()
    return x.to(device), torch.from_numpy(np.stack(ys)).to(device)


def normalise(x):
    return (x - x.new_tensor(MEAN)[:, None, None]) / x.new_tensor(STD)[:, None, None]


def to_input(x):
    return normalise(x.float() / 255.0)


def load_encoder(root):
    """ImageNet weights for ResNet-18 from pytorch.org, checked against the published hash."""
    f = root / "data" / "weights" / "resnet18-f37072fd.pth"
    if not hashlib.sha256(f.read_bytes()).hexdigest().startswith("f37072fd"):
        raise ValueError(f"{f} is damaged")
    return torch.load(f, weights_only=True)


def augment(x, y, gen):
    """Random crop (50-100% of each side), flip, brightness and contrast.

    Random numbers come only from `gen`, so every condition with the same seed
    sees exactly the same batches.
    """
    n = x.shape[0]
    r = torch.rand(n, 6, generator=gen).to(x.device)
    scale = 0.5 + 0.5 * r[:, 0]
    flip = torch.where(r[:, 1] < 0.5, -1.0, 1.0)
    theta = torch.zeros(n, 2, 3, device=x.device)
    theta[:, 0, 0] = scale * flip
    theta[:, 1, 1] = scale
    theta[:, 0, 2] = (1 - scale) * (2 * r[:, 2] - 1)
    theta[:, 1, 2] = (1 - scale) * (2 * r[:, 3] - 1)
    grid = F.affine_grid(theta, (n, 1, *x.shape[-2:]), align_corners=False)
    xf = F.grid_sample(x.float() / 255.0, grid, mode="bilinear", padding_mode="border", align_corners=False)
    yf = F.grid_sample(y[:, None].float(), grid, mode="nearest", padding_mode="border", align_corners=False)
    contrast = (0.8 + 0.4 * r[:, 4])[:, None, None, None]
    bright = (0.4 * r[:, 5] - 0.2)[:, None, None, None]
    mean = xf.mean((1, 2, 3), keepdim=True)
    xf = ((xf - mean) * contrast + mean + bright).clamp(0, 1)
    return normalise(xf), yf[:, 0].round().long()
