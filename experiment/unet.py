"""One U-Net shared by every condition, with a decoder that can be stochastic."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


def block(i, o):
    # BatchNorm, not GroupNorm: with this few channels GroupNorm removed the information
    # about which object an image contains, and four classes were never learned.
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Head(nn.Module):
    def __init__(self, width, classes):
        super().__init__()
        self.a, self.b = nn.Conv2d(width, width, 1), nn.Conv2d(width, classes, 1)

    def forward(self, f):
        return self.b(F.relu(self.a(f)))

class UNet(nn.Module):
    """ResNet-18 encoder, U-Net decoder. Dropout acts after the three deepest decoder blocks.

    Dropout removes whole channels, so one pass is one sampled decoder applied to the
    entire image. In validation trials, dropout nearer the output gave uncertainty that
    did not find errors. The encoder runs once; each pass repeats the decoder and head.
    """

    DROPOUT_BLOCKS = 3

    def __init__(self, classes, width=32, dropout=0.0, predict_noise=False, weights=None):
        super().__init__()
        net = resnet18()
        if weights is not None:
            net.load_state_dict(weights)
        self.encoder = nn.ModuleList([
            nn.Sequential(net.conv1, net.bn1, net.relu), nn.Sequential(net.maxpool, net.layer1),
            net.layer2, net.layer3, net.layer4])
        self.stem = block(3, 16)  # full-resolution detail for boundaries
        w, skips = width, (256, 128, 64, 64, 16)
        outs = (8 * w, 4 * w, 2 * w, 2 * w, w)
        ins = (512,) + outs[:-1]
        self.up = nn.ModuleList([block(i + s, o) for i, s, o in zip(ins, skips, outs)])
        self.p = dropout
        self.head = Head(w, classes)
        # Created last, so all shared weights start the same for a given seed.
        self.log_var = nn.Conv2d(w, 1, 1) if predict_noise else None

    def encode(self, x):
        maps = [self.stem(x)]
        for e in self.encoder:
            x = e(x)
            maps.append(x)
        return maps

    def decode(self, maps, sample):
        x = maps[-1]
        for i, (u, s) in enumerate(zip(self.up, maps[-2::-1])):
            x = u(torch.cat([F.interpolate(x, size=s.shape[-2:], mode="nearest"), s], 1))
            if i < self.DROPOUT_BLOCKS:
                x = F.dropout2d(x, self.p, training=sample and self.p > 0)
        return x


def entropy(p, dim=1):
    return -(p * p.clamp_min(1e-12).log()).sum(dim)


def mc_stats(prob_samples):
    """Mean softmax, predictive entropy and mutual information, in nats."""
    mean, ent, n = 0.0, 0.0, 0
    for p in prob_samples:
        mean, ent, n = mean + p, ent + entropy(p), n + 1
    mean = mean / n
    total = entropy(mean)
    return mean, total, (total - ent / n).clamp_min(0)


def decoder_samples(model, maps, t):
    for _ in range(t):
        yield model.head(model.decode(maps, sample=True)).float().softmax(1)


def noise_samples(logits, log_var, t):
    """Kendall and Gal (2017): softmax of logits with learned Gaussian noise."""
    std = (0.5 * log_var).exp()
    for _ in range(t):
        yield (logits + std * torch.randn_like(logits)).softmax(1)


@torch.no_grad()
def predict(model, x, t):
    """Mean softmax, predictive entropy and (stochastic decoders only) mutual information."""
    with torch.autocast(x.device.type, enabled=x.device.type == "cuda"):
        maps = model.encode(x)
        if model.p > 0:
            return mc_stats(decoder_samples(model, maps, t))
        f = model.decode(maps, sample=False)
        logits = model.head(f).float()
        s = model.log_var(f).float().clamp(-10, 10) if model.log_var is not None else None
    if s is not None:
        mean, total, _ = mc_stats(noise_samples(logits, s, t))
    else:
        mean = logits.softmax(1)
        total = entropy(mean)
    return mean, total, None

