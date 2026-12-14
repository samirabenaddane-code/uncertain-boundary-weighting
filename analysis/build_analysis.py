"""Rebuild the report, table and charts in this folder from the 40 saved runs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
STORE = HERE.parent / "runs" / "suim_final_73da56cf3f"
P = "scheduled_epistemic_downweighting"
NAMES = {
    "aleatoric_loss_attenuation": "Aleatoric loss",
    "deterministic_unet_uniform": "Plain U-Net",
    "epistemic_upweighting": "Epistemic up-weighting",
    "stochastic_head_uniform": "Dropout U-Net, uniform loss",
    P: "Proposed: scheduled down-weighting",
    "constant_epistemic_downweighting": "Constant down-weighting",
    "distance_to_boundary_curriculum": "Distance-based weighting",
    "predictive_entropy_weighting": "Entropy-based weighting",
}
METRICS = ["boundary_iou", "mean_iou", "interior_iou", "ece", "risk_coverage_auc",
           "error_share_20_percent_uncertain"]

data = json.loads((STORE / "results.json").read_text())
assert data["complete"] and data["scored_on"] == "test" and data["runs_done"] == 40
val = {c: {m: np.array([data["results"][c][str(s)]["metrics"][m] for s in range(5)])
           for m in METRICS} for c in NAMES}
TCRIT = stats.t.ppf(0.975, 4)


def paired(a, b, m):
    d = val[a][m] - val[b][m]
    half = TCRIT * d.std(ddof=1) / 5 ** 0.5
    return d, d.mean() - half, d.mean() + half


charts = HERE / "charts"
charts.mkdir(exist_ok=True)

# Recalculate the saved comparisons as a check.
for m in METRICS:
    for r in data["paired_vs_proposed"][m]:
        d, lo, hi = paired(P, r["baseline"], m)
        assert abs(d.mean() - r["mean_diff"]) < 1e-9 and abs(lo - r["ci95"][0]) < 1e-6

order = sorted(NAMES, key=lambda c: -val[c]["boundary_iou"].mean())
f = lambda c, m, k=3: f"{val[c][m].mean():.{k}f} $\\pm$ {val[c][m].std(ddof=1):.{k}f}"
tex = [r"\begin{table}[h]", r"\centering",
       r"\caption{SUIM test results (110 images), mean $\pm$ standard deviation over 5 seeds.}",
       r"\begin{tabular}{lrrrr}", r"\hline",
       r"Method & Boundary IoU & Mean IoU & ECE & AURC \\", r"\hline"]
tex += [f"{NAMES[c]} & {f(c,'boundary_iou')} & {f(c,'mean_iou')} & {f(c,'ece')} & {f(c,'risk_coverage_auc')} \\\\"
        for c in order]
tex += [r"\hline", r"\end{tabular}", r"\end{table}"]
(HERE / "results_table.tex").write_text("\n".join(tex), encoding="utf-8")

# ---- charts
INK, MUTED, GREY, BLUE = "#1a1a19", "#5f5e5a", "#8a8984", "#2a78d6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.edgecolor": "#c9c8c2", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False})
y = np.arange(len(order))[::-1]

fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for a, m, t in zip(ax, ("boundary_iou", "mean_iou"), ("Boundary IoU", "Mean IoU")):
    for c, yy in zip(order, y):
        col = BLUE if c == P else GREY
        a.scatter(val[c][m], [yy] * 5, s=34, color=col, alpha=.5, linewidth=0, zorder=2)
        a.plot([val[c][m].mean()] * 2, [yy - .28, yy + .28], color=col, lw=2.5, zorder=3)
    a.set_title(t, loc="left", fontsize=11)
    a.grid(axis="x", color="#e8e7e1", lw=.8); a.set_axisbelow(True); a.tick_params(length=0)
ax[0].set_yticks(y, [NAMES[c] for c in order])
for lab, c in zip(ax[0].get_yticklabels(), order):
    lab.set_fontweight("bold" if c == P else "normal")
fig.supxlabel("Dots: the 5 seeds. Bars: their mean. Axes do not start at zero.", fontsize=9, color=MUTED)
fig.tight_layout(); fig.savefig(charts / "iou_by_method.png", dpi=300); plt.close(fig)

others = sorted((c for c in NAMES if c != P), key=lambda c: paired(P, c, "boundary_iou")[0].mean())
fig, a = plt.subplots(figsize=(8.4, 4))
for i, c in enumerate(others):
    d, lo, hi = paired(P, c, "boundary_iou"); yy = len(others) - 1 - i
    a.scatter(d * 100, [yy - .2] * 5, s=20, color=GREY, alpha=.6, linewidth=0)
    a.plot([lo * 100, hi * 100], [yy, yy], color=BLUE, lw=2, solid_capstyle="round")
    a.scatter(d.mean() * 100, yy, s=60, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
a.axvline(0, color=INK, lw=1)
a.set_yticks(range(len(others)), [NAMES[c] for c in others[::-1]])
a.grid(axis="x", color="#e8e7e1", lw=.8); a.set_axisbelow(True); a.tick_params(length=0)
a.set_xlabel("Boundary IoU difference in points: proposed minus other method\n"
             "Blue: mean and 95% interval (not corrected for 7 comparisons). Grey: each seed.", fontsize=9)
a.set_title("Left of zero: the proposed method is worse", loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(charts / "paired_boundary_difference.png", dpi=300); plt.close(fig)

# ---- analysis text
g = lambda a, b, m="boundary_iou", k=1: (lambda r: f"{r[0].mean()*100:+.{k}f} points, 95% CI {r[1]*100:+.{k}f} to {r[2]*100:+.{k}f}")(paired(a, b, m))
holm = {r["baseline"]: r["p_holm"] for r in data["paired_vs_proposed"]["boundary_iou"]}
D, S, A, U = ("deterministic_unet_uniform", "stochastic_head_uniform",
              "aleatoric_loss_attenuation", "epistemic_upweighting")
C, B, E = ("constant_epistemic_downweighting", "distance_to_boundary_curriculum",
           "predictive_entropy_weighting")
rc = paired(P, S, "risk_coverage_auc")
mi = np.mean([data["results"][P][str(i)]["extra"]["error_share_20_percent_uncertain_mi"] for i in range(5)])
rows = "\n".join(f"| {NAMES[c]} | {val[c]['boundary_iou'].mean():.3f} ({val[c]['boundary_iou'].std(ddof=1):.3f}) "
                 f"| {val[c]['mean_iou'].mean():.3f} ({val[c]['mean_iou'].std(ddof=1):.3f}) "
                 f"| {val[c]['ece'].mean():.3f} | {val[c]['risk_coverage_auc'].mean():.4f} |" for c in order)
text = f"""# Result analysis

**The proposed method did not work. None of the four hypotheses was supported.**
Eight conditions, 5 seeds each (40 runs), scored once on the 110 SUIM test images.

## Verdicts by the criteria set before the runs
- **H1, better boundaries: rejected.** Against the plain U-Net: {g(P, D)}, Holm p = {holm[D]:.3f}.
- **H2, direction and schedule matter: not supported.** Up-weighting did better than the proposed method ({g(P, U)}, Holm p = {holm[U]:.3f}). The lead over constant down-weighting is not reliable ({g(P, C, k=2)}).
- **H3, epistemic signal adds value: not supported.** It lost to the aleatoric loss ({g(P, A)}, Holm p = {holm[A]:.3f}) and did not reliably beat distance-based ({g(P, B)}) or entropy-based weighting ({g(P, E)}).
- **H4, safer decisions: not supported.** Area under the risk-coverage curve against the dropout U-Net with uniform loss: {rc[0].mean():+.4f}, 95% CI {rc[1]:+.4f} to {rc[2]:+.4f} (lower is better).

## Where the loss in accuracy appears
- Weighting alone (proposed against the same dropout network with uniform loss): {g(P, S)}. Any benefit here is probably very small.
- Exploratory, added after seeing the results: the dropout U-Net with uniform loss was already below the plain U-Net ({g(S, D)}). This suggests that dropout, not the weighting, accounts for most of the gap. It was not a planned test.
- Calibration error (ECE) showed no reliable difference between the proposed method and any other.

## Results
Mean (standard deviation) over 5 seeds. Higher is better for IoU, lower for ECE and AURC.

| Method | Boundary IoU | Mean IoU | ECE | AURC |
|---|---|---|---|---|
{rows}

## The uncertainty signal
- Mutual information was higher on blurred, colour-shifted and inverted validation images than on normal ones in all 5 runs of the proposed method.
- The 20% most uncertain pixels held {mi:.0f}% of the errors by mutual information and {val[P]['error_share_20_percent_uncertain'].mean():.0f}% by predictive entropy (20% expected by chance).
- The ECE, AURC and error-share columns in the result files use predictive entropy or class probability, not mutual information.

## Statistics
Two-sided paired t-tests by seed, with Holm correction over the 7 comparisons for each metric. Confidence intervals are not corrected. With 5 seeds, small effects can be missed, so "not reliable" does not mean "equal".

## Limits
- One dataset, one network, 5 seeds. Seeds vary the training, not the test images.
- The final design was chosen using one validation seed.
- Dropout is in the three deepest decoder blocks, not after the final upsampling layer as first proposed.
- Plants scored zero IoU for seed 1 in all six dropout conditions. Leaving plants out does not change the boundary findings.
- The changed images were altered SUIM photos, not photos from another setting.
- No robot or control task was tested, so nothing here shows safer robot behaviour.
- The test images have been used. A changed method needs new test data.

## Figures
- `charts/paired_boundary_difference.png`
- `charts/iou_by_method.png`
"""
(HERE / "analysis.md").write_text(text, encoding="utf-8")
print(text)
