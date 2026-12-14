"""Scores over a whole split. All conditions are scored by the same code."""
import torch

from losses import boundary_steps


class Scorer:
    def __init__(self, classes, band_px, bins=15):
        self.c, self.band, self.bins = classes, band_px, bins
        self.full = self.inner = self.edge = 0.0
        self.cal = 0.0
        self.wrong, self.unc, self.unc_mi = [], [], []

    def _counts(self, gt, pr, gt_on, pr_on):
        """Intersection, ground-truth and predicted pixel counts for each class."""
        both = gt[gt_on & pr_on & (gt == pr)]
        return torch.stack([torch.bincount(v, minlength=self.c).double() for v in (both, gt[gt_on], pr[pr_on])])

    @torch.no_grad()
    def add(self, prob, total, mi, y):
        conf, pred = prob.max(1)
        gt_band = boundary_steps(y, self.band) < self.band
        pr_band = boundary_steps(pred, self.band) < self.band
        everything = torch.ones_like(gt_band)
        self.full = self.full + self._counts(y, pred, everything, everything)
        self.inner = self.inner + self._counts(y, pred, ~gt_band, ~gt_band)
        # Boundary IoU (Cheng et al. 2021): overlap of the two boundary strips, per class.
        self.edge = self.edge + self._counts(y, pred, gt_band, pr_band)
        ok = (pred == y).double().flatten()
        b = (conf.flatten() * self.bins).long().clamp(0, self.bins - 1)
        self.cal = self.cal + torch.stack(
            [torch.bincount(b, w, minlength=self.bins) for w in (torch.ones_like(ok), conf.double().flatten(), ok)])
        self.wrong.append((pred != y).flatten())
        self.unc.append(total.float().flatten())
        if mi is not None:
            self.unc_mi.append(mi.float().flatten())

    @staticmethod
    def _iou(k):
        inter, g, p = k
        return torch.where(g + p > 0, inter / (g + p - inter).clamp_min(1), torch.full_like(inter, float("nan")))

    @staticmethod
    def _ranking(unc, wrong):
        """Area under risk-coverage, and % of all errors in the 20% most uncertain pixels."""
        w = wrong[unc.argsort()].double()
        n = w.numel()
        risk = w.cumsum(0) / torch.arange(1, n + 1, device=w.device, dtype=torch.double)
        top = w[n - round(0.2 * n):].sum()
        return risk.mean().item(), (100 * top / w.sum().clamp_min(1)).item()

    def result(self):
        n, conf, ok = self.cal
        out = {"boundary_iou": self._iou(self.edge).nanmean().item(),
               "mean_iou": self._iou(self.full).nanmean().item(),
               "interior_iou": self._iou(self.inner).nanmean().item(),
               "ece": ((ok - conf).abs().sum() / n.sum()).item()}
        wrong = torch.cat(self.wrong)
        # Predictive entropy exists for all conditions, so it gives the main comparison.
        out["risk_coverage_auc"], out["error_share_20_percent_uncertain"] = self._ranking(torch.cat(self.unc), wrong)
        extra = {"pixel_accuracy": 1 - wrong.double().mean().item(),
                 "class_iou": self._iou(self.full).tolist(), "class_boundary_iou": self._iou(self.edge).tolist()}
        if self.unc_mi:
            a, s = self._ranking(torch.cat(self.unc_mi), wrong)
            extra["risk_coverage_auc_mi"], extra["error_share_20_percent_uncertain_mi"] = a, s
        return out, extra
