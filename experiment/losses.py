"""The eight training conditions. They differ only in what is defined here."""
import math

import torch
import torch.nn.functional as F

from unet import decoder_samples, mc_stats, noise_samples

# signal:   what the pixel weight is based on (None = uniform loss)
# sign:     -1 lowers the weight of uncertain boundary pixels, +1 raises it
# schedule: "anneal" runs a(t) from 1 to 0, "constant" keeps a = 0.5
CONDITIONS = {
    "deterministic_unet_uniform": dict(dropout=0.0),
    "stochastic_head_uniform": dict(dropout=0.3),
    "distance_to_boundary_curriculum": dict(dropout=0.3, signal="distance", sign=-1, schedule="anneal"),
    "aleatoric_loss_attenuation": dict(dropout=0.0, aleatoric=True),
    "scheduled_epistemic_downweighting": dict(dropout=0.3, signal="mi", sign=-1, schedule="anneal"),
    "constant_epistemic_downweighting": dict(dropout=0.3, signal="mi", sign=-1, schedule="constant"),
    "epistemic_upweighting": dict(dropout=0.3, signal="mi", sign=+1, schedule="anneal"),
    "predictive_entropy_weighting": dict(dropout=0.3, signal="entropy", sign=-1, schedule="anneal"),
}
PROPOSED = "scheduled_epistemic_downweighting"


def boundary_steps(y, radius):
    """Rings around label boundaries: 0 = touches another class, up to radius - 1.

    Pixels farther away get `radius`. Distance is chessboard distance, which
    matches the 3x3 erosion used by the published Boundary IoU code. The image
    edge does not count as a boundary.
    """
    f = y[:, None].float()
    out = torch.full_like(f, float(radius))
    for r in range(radius, 0, -1):
        k = 2 * r + 1
        mixed = F.max_pool2d(f, k, 1, r) != -F.max_pool2d(-f, k, 1, r)
        out = torch.where(mixed, torch.full_like(f, float(r - 1)), out)
    return out[:, 0]


def strength(schedule, progress, anneal_end=0.6, constant=0.5):
    """a(t): linear from 1 to 0 at `anneal_end` of training, or a constant."""
    if schedule == "constant":
        return constant
    return max(0.0, 1.0 - progress / anneal_end)


def scale01(u, band, rule):
    """Scale a raw uncertainty map to [0, 1]."""
    if rule == "log_classes":
        return (u / math.log(8)).clamp(0, 1)
    if rule == "batch_p95":
        # Relative scale: the 95th percentile of boundary pixels in this batch becomes 1.
        inside = u[band]
        if inside.numel() == 0:
            return torch.zeros_like(u)
        k = max(1, math.ceil(0.95 * inside.numel()))
        return (u / inside.kthvalue(k).values.clamp_min(1e-8)).clamp(0, 1)
    raise ValueError(rule)


@torch.no_grad()
def pixel_weights(model, maps, y, cond, progress, cfg):
    """Detached weights with batch mean 1, plus raw signal size for the log."""
    steps = boundary_steps(y, cfg["band_px"])
    band = steps < cfg["band_px"]
    a = strength(cond["schedule"], progress, cfg["anneal_end"])
    raw = None
    if cond["signal"] == "distance":
        u = 1.0 - steps / cfg["band_px"]
    else:
        # Keep uncertainty passes from shifting the random numbers of the training pass.
        with torch.random.fork_rng(devices=[y.device] if y.is_cuda else []):
            # Evaluation mode: same statistics as at test time, and the passes leave them unchanged.
            training = model.up.training
            model.up.eval()
            _, total, mi = mc_stats(decoder_samples(model, [m.detach() for m in maps], cfg["passes"]))
            model.up.train(training)
        raw = mi if cond["signal"] == "mi" else total
        u = scale01(raw, band, cfg["signal_scale"])
    w = torch.where(band, 1.0 + cond["sign"] * a * u, torch.ones_like(u))
    info = {"a": a, "band_share": band.float().mean(), "band_weight": w[band].mean() if band.any() else w.mean()}
    if raw is not None:
        info["raw_band"], info["raw_interior"] = raw[band].mean(), raw[~band].mean()
    return w / w.mean().clamp_min(1e-6), info


def class_weights(y, classes):
    """Inverse square root of class frequency, scaled so the average training pixel counts 1."""
    share = torch.bincount(y.flatten().long(), minlength=classes).double()
    share = share / share.sum()
    w = share.clamp_min(1e-6).rsqrt()
    return (w / (w * share).sum()).float()


def training_loss(model, x, y, cond, progress, cfg, class_w=None):
    """Return the loss and a small dict for logging. Class weights are the same for all conditions."""
    per_pixel = 1.0 if class_w is None else class_w[y]
    with torch.autocast(x.device.type, enabled=x.device.type == "cuda"):
        maps = model.encode(x)
        feats = model.decode(maps, sample=True)
        logits = model.head(feats).float()
        log_var = model.log_var(feats).float().clamp(-10, 10) if cond.get("aleatoric") else None
    if log_var is not None:
        p = 0.0
        for s in noise_samples(logits, log_var, cfg["passes"]):
            p = p + s
        picked = (p / cfg["passes"]).gather(1, y[:, None]).clamp_min(1e-7)
        return (per_pixel * -picked.log()[:, 0]).mean(), {}
    ce = per_pixel * F.cross_entropy(logits, y, reduction="none")
    # Once a(t) is 0 every weight is exactly 1, so the uncertainty passes can be skipped.
    if cond.get("signal") is None or strength(cond["schedule"], progress, cfg["anneal_end"]) == 0:
        return ce.mean(), {}
    with torch.autocast(x.device.type, enabled=x.device.type == "cuda"):
        w, info = pixel_weights(model, maps, y, cond, progress, cfg)
    return (w.float() * ce).mean(), info
