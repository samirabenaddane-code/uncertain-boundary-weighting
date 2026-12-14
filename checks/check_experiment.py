"""Small checks of the experiment code against slow, independent calculations."""
import math
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiment"))
from losses import CONDITIONS, boundary_steps, class_weights, pixel_weights, scale01, strength, training_loss  # noqa: E402
from main import CFG, compare  # noqa: E402
from scoring import Scorer  # noqa: E402
from suim_data import augment, find_root, load_split  # noqa: E402
from unet import UNet, decoder_samples, mc_stats, predict  # noqa: E402

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
rng = np.random.default_rng(0)


def blobs(n=2, s=48):
    y = np.zeros((n, s, s), dtype=np.int64)
    for k in range(n):
        for c in range(1, 8):
            a, b = rng.integers(0, s - 12, 2)
            y[k, a:a + rng.integers(4, 14), b:b + rng.integers(4, 14)] = c
    return y


def slow_steps(y, r):
    n, h, w = y.shape
    out = np.full(y.shape, r)
    for k in range(n):
        for i in range(h):
            for j in range(w):
                for d in range(r, 0, -1):
                    win = y[k, max(0, i - d):i + d + 1, max(0, j - d):j + d + 1]
                    if (win != y[k, i, j]).any():
                        out[k, i, j] = d - 1
    return out


def ok(name, cond):
    print(("pass  " if cond else "WRONG ") + name)
    ok.bad += not cond


ok.bad = 0
y = blobs()
ty = torch.from_numpy(y).to(dev)
ok("boundary distance matches slow version", (boundary_steps(ty, 5).cpu().numpy() == slow_steps(y, 5)).all())
ok("no boundary in a one-class image", (boundary_steps(torch.zeros_like(ty), 5) == 5).all().item())
ok("a(t) is 1, 0.5, 0, 0 at 0, 30, 60, 90 percent",
   np.allclose([strength("anneal", p) for p in (0, .3, .6, .9)], [1, .5, 0, 0]) and strength("constant", .9) == .5)

torch.manual_seed(0)
cfg = {**CFG}
model = UNet(8, 16, 0.3).to(dev)
x = torch.randn(2, 3, 48, 48, device=dev)
feats = model.encode(x)
band = boundary_steps(ty, 5) < 5
for name, c in CONDITIONS.items():
    if not c.get("signal"):
        continue
    w, _ = pixel_weights(model, feats, ty, c, 0.0, cfg)
    late, _ = pixel_weights(model, feats, ty, c, 0.7, cfg)
    inside, outside = w[band].mean(), w[~band]
    ok(f"{name}: mean 1, flat outside band, no gradient, right direction, right ending",
       abs(w.mean().item() - 1) < 1e-4 and outside.std().item() < 1e-5 and not w.requires_grad
       and (inside < outside.mean()).item() == (c["sign"] < 0)
       and ((late - 1).abs().max().item() < 1e-5) == (c["schedule"] == "anneal"))

model.train()
before = {k: v.clone() for k, v in model.state_dict().items()}
keep = torch.cuda.get_rng_state() if dev.type == "cuda" else torch.get_rng_state()
pixel_weights(model, feats, ty, CONDITIONS["scheduled_epistemic_downweighting"], 0.0, cfg)
now = torch.cuda.get_rng_state() if dev.type == "cuda" else torch.get_rng_state()
ok("uncertainty passes leave the model and random numbers unchanged", model.up.training and torch.equal(keep, now)
   and all(torch.equal(v, before[k]) for k, v in model.state_dict().items()))
m, tot, mi = mc_stats(decoder_samples(model, feats, 8))
ok("0 <= mutual information <= entropy <= log 8",
   (mi >= 0).all().item() and (mi <= tot + 1e-5).all().item() and tot.max().item() <= math.log(8) + 1e-4)
p0 = [torch.softmax(torch.randn(1, 8, 4, 4, device=dev), 1)] * 5
ok("mutual information is 0 when passes agree", mc_stats(p0)[2].max().item() < 1e-5)
u = torch.rand(2, 48, 48, device=dev) * 0.01
ok("batch_p95 scaling spans 0 to 1", scale01(u, band, "batch_p95").max().item() == 1.0)

# Uniform conditions must equal plain cross-entropy; weighted loss must equal it once a(t) = 0.
det = UNet(8, 16, 0.0).to(dev).eval()
plain = F.cross_entropy(det.head(det.decode(det.encode(x), False)).float(), ty).item()
ok("uniform loss is plain cross-entropy",
   abs(training_loss(det, x, ty, CONDITIONS["deterministic_unet_uniform"], 0, cfg)[0].item() - plain) < 1e-2)
cw = class_weights(ty, 8)
flat = F.cross_entropy(det.head(det.decode(det.encode(x), False)).float(), ty, reduction="none") * cw[ty]
ok("class weights average 1 and reach the loss", abs(cw[ty].mean().item() - 1) < 1e-4 and abs(
    training_loss(det, x, ty, CONDITIONS["deterministic_unet_uniform"], 0, cfg, cw)[0].item() - flat.mean().item()) < 1e-2)
ones = torch.ones(8, device=dev)
al2 = UNet(8, 16, 0.0, True).to(dev).eval()
pair = []
for c in (None, ones):
    torch.manual_seed(1)
    pair.append(training_loss(al2, x, ty, CONDITIONS["aleatoric_loss_attenuation"], 0, cfg, c)[0].item())
ok("class weights of 1 change nothing in the aleatoric loss", abs(pair[0] - pair[1]) < 1e-5)
vals = []
for name in ("stochastic_head_uniform", "scheduled_epistemic_downweighting", "distance_to_boundary_curriculum"):
    torch.manual_seed(5)
    vals.append(training_loss(model.eval(), x, ty, CONDITIONS[name], 0.8, cfg)[0].item())
ok("all weighted losses equal the uniform loss after annealing", max(vals) - min(vals) < 1e-5)
al = UNet(8, 16, 0.0, True).to(dev)
loss, _ = training_loss(al, x, ty, CONDITIONS["aleatoric_loss_attenuation"], 0, cfg)
loss.backward()
ok("aleatoric loss is finite and trains the variance output",
   math.isfinite(loss.item()) and al.log_var.weight.grad.abs().sum().item() > 0)
inits = []
for c in CONDITIONS.values():
    torch.manual_seed(3)
    inits.append(UNet(8, 16, c["dropout"], bool(c.get("aleatoric"))).head.b.weight.sum().item())
ok("all conditions start from the same weights", len(set(inits)) == 1)

# Scores against direct numpy calculations.
prob = torch.softmax(3 * F.one_hot(torch.from_numpy(blobs()), 8).permute(0, 3, 1, 2).float()
                     + 2 * F.one_hot(torch.from_numpy(y), 8).permute(0, 3, 1, 2) + torch.rand(2, 8, 48, 48), 1).to(dev)
ent = -(prob * prob.log()).sum(1)
s = Scorer(8, 5)
for k in range(2):
    s.add(prob[k:k + 1], ent[k:k + 1], None, ty[k:k + 1])
got, _ = s.result()
P = prob.cpu().numpy()
pr = P.argmax(1)
gb, pb = slow_steps(y, 5) < 5, slow_steps(pr, 5) < 5


def iou(a, b):
    return [np.sum(i & j) / np.sum(i | j) for i, j in zip(a, b) if np.sum(i | j)]


ref = {"boundary_iou": np.mean(iou([(y == c) & gb for c in range(8)], [(pr == c) & pb for c in range(8)])),
       "mean_iou": np.mean(iou([y == c for c in range(8)], [pr == c for c in range(8)])),
       "interior_iou": np.mean(iou([(y == c) & ~gb for c in range(8)], [(pr == c) & ~gb for c in range(8)]))}
conf, hit = P.max(1).ravel(), (pr == y).ravel()
b = np.minimum((conf * 15).astype(int), 14)
ref["ece"] = sum(abs(hit[b == i].mean() - conf[b == i].mean()) * (b == i).mean() for i in range(15) if (b == i).any())
wrong = ~hit[np.argsort(ent.cpu().numpy().ravel(), kind="stable")]
n = len(wrong)
ref["risk_coverage_auc"] = np.mean(np.cumsum(wrong) / np.arange(1, n + 1))
ref["error_share_20_percent_uncertain"] = 100 * wrong[n - round(.2 * n):].sum() / wrong.sum()
for k, v in ref.items():
    ok(f"{k}: {got[k]:.5f} vs {v:.5f}", abs(got[k] - v) < 1e-4)
s = Scorer(8, 5)
s.add(F.one_hot(ty, 8).permute(0, 3, 1, 2).float(), torch.zeros_like(ty).float(), None, ty)
r, _ = s.result()
ok("a perfect prediction scores IoU 1 and ECE 0",
   np.allclose([r["boundary_iou"], r["mean_iou"], r["interior_iou"], r["ece"]], [1, 1, 1, 0]))

fake = {c: {str(i): {"metrics": {"boundary_iou": v}} for i, v in enumerate(rng.normal(.5, .02, 5))} for c in CONDITIONS}
rows = compare(fake, "boundary_iou")
from scipy import stats  # noqa: E402
pp = "scheduled_epistemic_downweighting"
a = [fake[pp][str(i)]["metrics"]["boundary_iou"] for i in range(5)]
right = all(abs(stats.ttest_rel(a, [fake[q["baseline"]][str(i)]["metrics"]["boundary_iou"] for i in range(5)]).pvalue
                - q["p_value"]) < 1e-9 for q in rows)
ok("paired test matches scipy, and Holm never lowers p", right and all(q["p_holm"] >= q["p_value"] for q in rows))

root = find_root()
xv, yv = load_split(root, "val", 256, dev)
ok("221 validation images, class ids 0 to 7", len(xv) == 221 and yv.unique().tolist() == list(range(8)))
g = [torch.Generator().manual_seed(1) for _ in range(2)]
(a1, b1), (a2, b2) = augment(xv[:8], yv[:8], g[0]), augment(xv[:8], yv[:8], g[1])
ok("same seed gives the same augmented batch", torch.equal(a1, a2) and torch.equal(b1, b2))
# The image and mask must move together: use the mask itself as the image.
fk = (yv[:8, None].repeat(1, 3, 1, 1) * 30).to(torch.uint8)
ga = torch.Generator().manual_seed(4)
xa, ya = augment(fk, yv[:8], ga)
far = boundary_steps(ya, 3) == 3
spread = max(xa[k, 0][far[k] & (ya[k] == c)].std().item() for k in range(8) for c in range(8)
             if (far[k] & (ya[k] == c)).sum() > 50)
ok("image and mask are cropped and flipped together", spread < 0.02)
print("problems:", ok.bad)
sys.exit(ok.bad)
