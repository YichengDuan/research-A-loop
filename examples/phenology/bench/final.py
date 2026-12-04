"""Refit locked models, then evaluate the three disjoint transfer sets once."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

from prepare import digest, group, split
from run import HERE, check, fit, inputs, load, predict


def disable(model, column):
    """Ablate one gate of the archived first revision, refitting all remaining parameters."""
    def margin(x, u):
        masked = u.clone()
        masked[:, column] = 0
        return model(x, masked)
    return margin


def summarize(rows):
    """Equal site weights, with paired resampling of entire geographic cells."""
    sites = defaultdict(list)
    for r in rows:
        sites[(r["block"], r["site"])].append(r)
    cells = sorted({b for b, _ in sites})
    counts = np.array([sum(b == cell for b, _ in sites) for cell in cells])
    rng = np.random.default_rng(12012)
    samples = rng.integers(0, len(cells), size=(2000, len(cells)))
    result = dict(rows=len(rows), sites=len(sites), blocks=len(cells), models={})
    for name in rows[0]["pred"]:
        sums = np.zeros((len(cells), 5))
        for (block, site), group in sites.items():
            err = np.array([r["pred"][name] - r["day"] for r in group])
            ref = np.array([r["pred"]["heat"] - r["day"] for r in group])
            light = np.array([r["pred"].get("light_only", r["pred"]["heat"]) - r["day"] for r in group])
            shift = np.array([r["warm"][name] - r["pred"][name] for r in group])
            sums[cells.index(block)] += [abs(err).mean(), err.mean(),
                                         (abs(ref)-abs(err)).mean(), shift.mean(),
                                         (abs(light)-abs(err)).mean()]
        point = sums.sum(axis=0) / len(sites)
        boot = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)[:, None]
        result["models"][name] = {
            key: dict(days=float(point[i]), interval95=np.percentile(boot[:, i], [2.5, 97.5]).tolist())
            for i, key in enumerate(("mae", "bias", "gain_over_heat", "prior_warming_shift",
                                     "gain_over_light")) if i < 4 or "light_only" in rows[0]["pred"]}
        result["models"][name]["no_crossing"] = sum(r["pred"][name] == 182 for r in rows)
    return result


@torch.no_grad()
def score(root, lock, out, device):
    hashes = json.loads((root / "manifest.json").read_text())["hashes"]
    paths = dict(heat=HERE/"gdd.py", chill=HERE/"chill.py", selected=lock/"model.py")
    expected = json.loads((lock/"lock.json").read_text())
    if "first" in expected["models"]:
        paths["first"] = lock/"first.py"
    actual = {name: digest(path) for name, path in paths.items()}
    if actual != expected["models"] or any(hashes[k] != expected["data"][k] for k in ("data/dev.json", "holdout/test.json")):
        raise ValueError("Source or data manifest differs from the selection lock")
    dev = root/"data/dev.json"
    if digest(dev) != hashes["data/dev.json"]:
        raise ValueError("Development data changed")
    train = json.loads(dev.read_text())
    if any(r["split"] != "dev" or r["year"] > 2020 for r in train):
        raise ValueError("Unexpected training row")
    models = {name: load(path) for name, path in paths.items()}
    if "first" in models:
        models["light_only"] = disable(models["first"], 3)
        models["cold_only"] = disable(models["first"], 4)
    params = {}
    for name, model in models.items():
        check(model, device)
        params[name] = fit(model, train, 12000, device)
    constant = median(r["day"] for r in train)
    out.mkdir(parents=True, exist_ok=False)
    (out/"fit.json").write_text(json.dumps(dict(lock=expected, seed=12000, median=constant,
        parameters={k: v[0].tolist() for k,v in params.items()}), indent=2) + "\n")
    test = root/"holdout/test.json"
    if digest(test) != hashes["holdout/test.json"]:
        raise ValueError("Holdout changed")
    rows = json.loads(test.read_text())
    dev_blocks = {r["block"] for r in train}
    for r in rows:
        block, spatial, _ = group(r["lat"], r["lon"])
        if block != r["block"] or (spatial and block in dev_blocks):
            raise ValueError("Geographic overlap or incorrect cell")
        if r["split"] == "dev" or r["split"] != split(spatial, r["year"]):
            raise ValueError("Invalid transfer partition")
    x = inputs(rows, device)
    warm = x.clone()
    warm[:, :91, 0] += 2
    for key, weather in (("pred", x), ("warm", warm)):
        preds = {name: predict(model, weather, params[name])[0].tolist() for name, model in models.items()}
        for i, r in enumerate(rows):
            r[key] = {"median": constant, **{name: p[i] for name, p in preds.items()}}
    for r in rows:
        del r["x"]
    report = {k: summarize([r for r in rows if r["split"] == k]) for k in ("joint", "space", "time")}
    for name, data in (("predictions", rows), ("summary", report)):
        (out/f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    for k, info in report.items():
        print(k, {name: round(m["mae"]["days"], 3) for name, m in info["models"].items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "lock", "out"):
        ap.add_argument(key, type=Path)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = ap.parse_args()
    score(args.root, args.lock, args.out, args.device)
