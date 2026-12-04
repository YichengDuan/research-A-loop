"""Frozen blocked evaluation for retrospective spring green-up models."""
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import time

import torch

HERE = Path(__file__).resolve().parent
DRAWS = 4096


def load(path):
    spec = importlib.util.spec_from_file_location("phenology_model", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.margin


def seed_for(eid):
    if eid.endswith("-baseline"):
        return 12000
    m = re.search(r"-it(\d+)-r(\d+)(?:-L4-p(\d+)-(?:ref|cand))?$", eid)
    if not m:
        raise ValueError(f"Unknown measurement ID {eid}")
    return int.from_bytes(hashlib.sha256("/".join(m.groups("0")).encode()).digest()[:4], "big") % 2147483647


def inputs(rows, device):
    return torch.tensor([r["x"] for r in rows], dtype=torch.float32, device=device)


def labels(rows, device):
    counts = Counter(r["site"] for r in rows)
    y = torch.tensor([r["day"] for r in rows], dtype=torch.float32, device=device)
    w = torch.tensor([1 / counts[r["site"]] / len(counts) for r in rows], device=device)
    return y, w


def predict(model, x, u):
    z = model(x, u)
    if z.shape != (len(u), len(x), 181) or z.device != x.device or not torch.isfinite(z).all():
        raise ValueError("Expected finite daily margins [parameters, observations, 181]")
    hit = z >= 0
    return torch.where(hit.any(-1), hit.int().argmax(-1) + 1, 182).float()


def check(model, device="cpu"):
    gen = torch.Generator().manual_seed(82)
    x = torch.rand((5, 272, 3), generator=gen).to(device)
    x[..., 0] = x[..., 0] * 40 - 10
    x[..., 1] = x[..., 1] * 8 + 8
    u = torch.rand((7, 6), generator=gen).to(device)
    predict(model, x, u)
    ref = model(x, u)
    torch.testing.assert_close(model(x[:1], u[:1]), ref[:1, :1], atol=0.001, rtol=1e-5)
    for day in (1, 48, 121, 180):
        changed = x.clone()
        changed[:, 91+day:, 0] += 8
        changed[:, 91+day:, 1:] *= 0.7
        torch.testing.assert_close(model(changed, u)[..., :day], ref[..., :day], atol=0.001, rtol=1e-5)


def fit(model, rows, seed, device, draws=DRAWS):
    x = inputs(rows, device)
    y, w = labels(rows, device)
    u = torch.quasirandom.SobolEngine(6, scramble=True, seed=seed).draw(draws).to(device)
    scores = torch.cat([((predict(model, x, batch) - y).abs() * w).sum(-1)
                        for batch in u.split(128)])
    return u[scores.argmin().item()].view(1, 6)


def folds(rows):
    for fold in range(5):
        train = [r for r in rows if r["fold"] != fold and r["year"] <= 2017]
        valid = [r for r in rows if r["fold"] == fold and 2018 <= r["year"] <= 2020]
        if not train or not valid or {r["block"] for r in train} & {r["block"] for r in valid}:
            raise ValueError("Invalid spatial or temporal fold")
        yield train, valid


@torch.no_grad()
def evaluate(model, rows, seed, device, draws=DRAWS):
    if any(r["split"] != "dev" or r["year"] > 2020 for r in rows):
        raise ValueError("Only development data may enter search")
    records = []
    for train, valid in folds(rows):
        u = fit(model, train, seed, device, draws)
        pred = predict(model, inputs(valid, device), u)[0].tolist()
        for r, p in zip(valid, pred):
            records.append(dict(site=r["site"], year=r["year"], day=r["day"], pred=p,
                                fold=r["fold"], parameters=u[0].tolist()))
    y, w = labels(records, "cpu")
    pred = torch.tensor([r["pred"] for r in records])
    return dict(mae_days=float(((pred-y).abs()*w).sum()), bias_days=float(((pred-y)*w).sum()),
                missed=int((pred == 182).sum()), observations=len(records),
                sites=len({r["site"] for r in records}), seed=seed, draws=draws,
                correctness_passed=True), records


def main():
    src = Path.cwd() / "model.py"
    model = load(src)
    check(model)
    check(model, "cuda")
    seed = seed_for(os.environ["RL_EXPERIMENT_ID"])
    rows = json.loads(Path(os.environ["PHENO_DEV"]).read_text())
    start = time.perf_counter()
    metrics, records = evaluate(model, rows, seed, "cuda")
    metrics["evaluation_seconds"] = time.perf_counter() - start
    out = Path(os.environ["RL_ARTIFACT_DIR"])
    shutil.copyfile(src, out / "model.py")
    (out / "predictions.json").write_text(json.dumps(records))
    Path(os.environ["RL_METRICS_FILE"]).write_text(json.dumps(metrics, allow_nan=False))
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
