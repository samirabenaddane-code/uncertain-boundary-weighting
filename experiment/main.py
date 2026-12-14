"""Does down-weighting uncertain boundary pixels early in training help a small U-Net?

With no arguments: all 8 conditions x 5 seeds, scored on the SUIM test images.
For a trial that never opens the test images:
    python main.py --pilot --epochs 2 --seeds 0
Each finished run is saved, so a stopped experiment continues where it left off.
"""
import argparse
import hashlib
import json
import math
import pathlib
import time

import numpy as np
import torch
from scipy import stats

from losses import CONDITIONS, PROPOSED, class_weights, training_loss
from scoring import Scorer
from suim_data import CLASSES, augment, find_root, load_encoder, load_split, to_input
from unet import UNet, predict

CFG = {"size": 256, "width": 16, "batch": 16, "lr": 1e-3, "encoder_lr": 1e-4, "weight_decay": 1e-4, "epochs": 30,
       "passes": 8, "band_px": 5, "anneal_end": 0.6, "clip": 1.0, "signal_scale": "batch_p95"}
METRICS = {"boundary_iou": "higher", "mean_iou": "higher", "interior_iou": "higher", "ece": "lower",
           "risk_coverage_auc": "lower", "error_share_20_percent_uncertain": "higher"}


def train(cond, seed, data, cfg, device, weights):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = UNet(len(CLASSES), cfg["width"], cond["dropout"], bool(cond.get("aleatoric")), weights).to(device)
    pre = list(model.encoder.parameters())
    new = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": new, "lr": cfg["lr"]}, {"params": pre, "lr": cfg["encoder_lr"]}],
                            weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    x, y = data
    class_w = class_weights(y, len(CLASSES))
    per_epoch = len(x) // cfg["batch"]
    total = per_epoch * cfg["epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    order = torch.Generator().manual_seed(1000 + seed)  # same batches for every condition
    torch.manual_seed(2000 + seed)
    log, step = [], 0
    for epoch in range(cfg["epochs"]):
        model.train()
        losses, infos = [], []
        for ids in torch.randperm(len(x), generator=order)[: per_epoch * cfg["batch"]].view(per_epoch, -1):
            ids = ids.to(device)
            xb, yb = augment(x[ids], y[ids], order)
            loss, info = training_loss(model, xb, yb, cond, step / total, cfg, class_w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            losses.append(loss.detach())
            infos.append(info)
        mean_loss = torch.stack(losses).mean().item()
        if not math.isfinite(mean_loss):
            raise RuntimeError(f"training diverged at epoch {epoch}")
        row = {"epoch": epoch, "loss": mean_loss}
        infos = [i for i in infos if i]
        for k in (infos[0] if infos else ()):
            row[k] = float(sum(float(i[k]) for i in infos) / len(infos))
        log.append(row)
    return model, log


@torch.no_grad()
def evaluate(model, data, cfg):
    model.eval()
    torch.manual_seed(0)
    s = Scorer(len(CLASSES), cfg["band_px"])
    for i in range(0, len(data[0]), cfg["batch"]):
        y = data[1][i:i + cfg["batch"]].long()
        s.add(*predict(model, to_input(data[0][i:i + cfg["batch"]]), cfg["passes"]), y)
    return s.result()


@torch.no_grad()
def unfamiliar_check(model, x, cfg):
    """Mean mutual information on validation images, before and after changing them.

    If it does not rise on unfamiliar images, it should not be called epistemic.
    """
    if model.p == 0:
        return None
    from torchvision.transforms.functional import gaussian_blur
    model.eval()
    versions = {"normal": lambda v: v,
                "heavy_blur": lambda v: gaussian_blur(v, 41, 10.0),
                "colour_shift": lambda v: v.flip(1),
                "inverted": lambda v: -v}
    out = {}
    for name, change in versions.items():
        torch.manual_seed(0)
        vals = [predict(model, change(to_input(x[i:i + cfg["batch"]])), cfg["passes"])[2].mean((1, 2))
                for i in range(0, len(x), cfg["batch"])]
        out[name] = torch.cat(vals).mean().item()
    return out


def compare(results, metric):
    """Proposed method against every other condition, paired by seed."""
    rows = []
    for other in CONDITIONS:
        if other == PROPOSED:
            continue
        seeds = sorted(set(results.get(PROPOSED, {})) & set(results.get(other, {})), key=int)
        if len(seeds) < 2:
            continue
        d = np.array([results[PROPOSED][s]["metrics"][metric] - results[other][s]["metrics"][metric] for s in seeds])
        sd = d.std(ddof=1)
        half = stats.t.ppf(0.975, len(d) - 1) * sd / math.sqrt(len(d))
        t = d.mean() / (sd / math.sqrt(len(d))) if sd > 0 else 0.0
        p = 2 * stats.t.sf(abs(t), len(d) - 1) if sd > 0 else 1.0
        rows.append({"baseline": other, "n": len(d), "mean_diff": float(d.mean()), "std_diff": float(sd),
                     "t_stat": float(t), "p_value": float(p), "ci95": [float(d.mean() - half), float(d.mean() + half)]})
    running = 0.0
    for i, r in enumerate(sorted(rows, key=lambda r: r["p_value"])):  # Holm correction
        running = max(running, min(1.0, r["p_value"] * (len(rows) - i)))
        r["p_holm"] = running
    return rows


def report(results, cfg, expected, out_file, pilot):
    done = sum(len(v) for v in results.values())
    comparisons = {}
    for cond, runs in results.items():
        for m in METRICS:
            v = [r["metrics"][m] for r in runs.values()]
            if v:
                sd = np.std(v, ddof=1) if len(v) > 1 else 0.0
                print(f"SUMMARY condition={cond} metric={m} mean={np.mean(v):.6f} std={sd:.6f}")
    for m in METRICS:
        comparisons[m] = compare(results, m)
    for r in comparisons["boundary_iou"]:
        print(f"PAIRED: {PROPOSED} vs {r['baseline']} mean_diff={r['mean_diff']:.6f} std_diff={r['std_diff']:.6f} "
              f"t_stat={r['t_stat']:.4f} p_value={r['p_value']:.6f} ci95=({r['ci95'][0]:.6f},{r['ci95'][1]:.6f}) "
              f"p_holm={r['p_holm']:.6f}")
    out_file.write_text(json.dumps({
        "pilot": pilot, "scored_on": "validation" if pilot else "test", "complete": done == expected,
        "runs_done": done, "runs_expected": expected, "config": cfg, "metric_direction": METRICS,
        "results": results, "paired_vs_proposed": comparisons}, indent=1), encoding="utf-8")
    print(f"Finished {done} of {expected} runs.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="score on validation images; never opens the test images")
    ap.add_argument("--epochs", type=int, default=CFG["epochs"])
    ap.add_argument("--signal-scale", default=CFG["signal_scale"], choices=["batch_p95", "log_classes"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--budget", type=float, default=20400, help="start no new run that would pass this many seconds")
    a = ap.parse_args()
    if not torch.cuda.is_available() and not a.pilot:
        raise SystemExit("No CUDA graphics card found; the full experiment would take days on the processor.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    cfg = {**CFG, "epochs": a.epochs, "signal_scale": a.signal_scale}

    # Saved runs are reused only if the code, settings and split are all unchanged.
    root, here = find_root(), pathlib.Path(__file__).resolve().parent
    h = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode())
    for f in ("losses.py", "main.py", "scoring.py", "suim_data.py", "unet.py"):
        h.update((here / f).read_bytes())
    h.update((root / "data" / "SUIM" / "split.json").read_bytes())
    store = root / "runs" / f"suim_{'pilot' if a.pilot else 'final'}_{h.hexdigest()[:10]}"
    store.mkdir(parents=True, exist_ok=True)
    print(f"Settings {json.dumps(cfg)}")
    print(f"Saving runs in {store}")

    start = time.time()
    weights = load_encoder(root)
    data_train = load_split(root, "train", cfg["size"], device)
    data_val = load_split(root, "val", cfg["size"], device)
    data_test = None if a.pilot else load_split(root, "test", cfg["size"], device)
    print(f"Loaded {len(data_train[0])} train and {len(data_val[0])} val images in {time.time() - start:.0f}s")

    for m, d in METRICS.items():
        print(f"METRIC_DEF: {m} | direction={d} | desc=see scoring.py")
    results = {c: {} for c in a.conditions}
    slowest = 0.0
    out_of_time = False
    for seed in a.seeds:  # one seed for all conditions first, so a partial result is still balanced
        for name in a.conditions:
            f = store / f"{name}_seed{seed}.json"
            if f.is_file():
                r = json.loads(f.read_text(encoding="utf-8"))
            elif out_of_time or time.time() - start + slowest > a.budget:
                out_of_time = True
                continue
            else:
                t = time.time()
                model, log = train(CONDITIONS[name], seed, data_train, cfg, device, weights)
                train_s = time.time() - t
                val, _ = evaluate(model, data_val, cfg)
                metrics, extra = evaluate(model, data_val if a.pilot else data_test, cfg)
                r = {"condition": name, "seed": seed, "metrics": metrics, "extra": extra, "val_metrics": val,
                     "unfamiliar_images_mi": unfamiliar_check(model, data_val[0], cfg),
                     "log": log, "train_seconds": train_s, "seconds": time.time() - t}
                slowest = max(slowest, r["seconds"])
                tmp = f.with_suffix(".tmp")
                tmp.write_text(json.dumps(r), encoding="utf-8")
                tmp.replace(f)
                torch.save(model.state_dict(), store / f"{name}_seed{seed}.pt")
                del model
            results[name][str(seed)] = r
            for m in METRICS:
                print(f"condition={name} seed={seed} {m}: {r['metrics'][m]:.6f}")
            print(f"run finished in {r['seconds']:.0f}s, total {time.time() - start:.0f}s", flush=True)
    expected = len(a.seeds) * len(a.conditions)
    report(results, cfg, expected, store / "results.json", a.pilot)
    (pathlib.Path.cwd() / "results.json").write_bytes((store / "results.json").read_bytes())


if __name__ == "__main__":
    main()
