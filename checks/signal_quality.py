"""Does the uncertainty signal find mistakes? Uses saved trial models and validation images only.

Reports the share of errors in the 20% most uncertain pixels (random = 20), over the whole
image and inside the boundary band alone, which is where the proposed loss uses the signal.
"""
import json
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiment"))
from losses import CONDITIONS, boundary_steps  # noqa: E402
from suim_data import CLASSES, find_root, load_split, to_input  # noqa: E402
from unet import UNet, predict  # noqa: E402

store = pathlib.Path(sys.argv[1])
dev = torch.device("cuda")


def share(u, wrong):
    w = wrong[u.argsort()].double()
    return (100 * w[len(w) - round(0.2 * len(w)):].sum() / w.sum()).item()


xv, yv = load_split(find_root(), "val", 256, dev)
for f in sorted(store.glob("*_seed*.json")):
    r = json.loads(f.read_text(encoding="utf-8"))
    print(f"\n{r['condition']} seed {r['seed']}: {r['seconds']:.0f}s")
    print("  " + ", ".join(f"{k} {v:.4f}" for k, v in r["metrics"].items()))
    print("  class IoU: " + ", ".join(f"{c} {v:.2f}" for c, v in zip(CLASSES, r["extra"]["class_iou"])))
    if not CONDITIONS[r["condition"]]["dropout"]:
        continue
    ck = torch.load(f.with_suffix(".pt"), weights_only=True)
    m = UNet(len(CLASSES), ck["head.a.weight"].shape[0], CONDITIONS[r["condition"]]["dropout"]).to(dev)
    m.load_state_dict(ck)
    m.eval()
    torch.manual_seed(0)
    mi, ent, wr, band = [], [], [], []
    for i in range(0, len(xv), 16):
        y = yv[i:i + 16].long()
        p, e, u = predict(m, to_input(xv[i:i + 16]), 8)
        mi.append(u.flatten()), ent.append(e.flatten())
        wr.append((p.argmax(1) != y).flatten()), band.append((boundary_steps(y, 5) < 5).flatten())
    mi, ent, wr, band = map(torch.cat, (mi, ent, wr, band))
    print(f"  errors found, whole image: epistemic {share(mi, wr):.1f}%, entropy {share(ent, wr):.1f}%")
    print(f"  errors found, band only:   epistemic {share(mi[band], wr[band]):.1f}%, entropy {share(ent[band], wr[band]):.1f}%")
    print(f"  mean epistemic: band {mi[band].mean():.4f}, interior {mi[~band].mean():.4f}; "
          f"wrong pixels {mi[wr].mean():.4f}, right pixels {mi[~wr].mean():.4f}")
    print("  unfamiliar images: " + ", ".join(f"{k} {v:.4f}" for k, v in r["unfamiliar_images_mi"].items()))
