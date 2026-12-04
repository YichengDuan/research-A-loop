"""Fixed next-byte training clock, paired seeds, validation and checkpoint export."""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import time

import torch
import torch.nn.functional as F

LENGTH = 256


def module(path):
    spec = importlib.util.spec_from_file_location("candidate", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def seed_for(eid):
    # The first full candidate uses the short -itN-rN ID. Its reference has an L4 suffix.
    if eid.endswith("-baseline"):
        return 11000
    m = re.search(r"-it(\d+)-r(\d+)(?:-L(\d+)-p(\d+)-(?:ref|cand))?$", eid)
    if not m:
        raise ValueError(f"unknown experiment ID {eid}")
    iteration, attempt, level, pair = m.groups()
    # Supplemental pairs continue the pair index. A retry with pair zero starts a fresh sequence.
    key = (iteration, attempt, level or "4", pair or "0")
    return int.from_bytes(hashlib.sha256("/".join(key).encode()).digest()[:4], "little")


def data(path):
    return torch.from_file(str(path), size=path.stat().st_size, dtype=torch.uint8).to("cuda")


@torch.no_grad()
def check(model, device):
    g = torch.Generator(device=device).manual_seed(911)
    x = torch.randint(256, (2, LENGTH), generator=g, device=device)
    a = model(x).float()
    if a.shape != (2, LENGTH, 256) or not torch.isfinite(a).all():
        raise ValueError("invalid logits")
    x[0, 113:] = (x[0, 113:] + 97) % 256
    x[1] = (x[1] + 73) % 256
    torch.testing.assert_close(model(x).float()[0, :113], a[0, :113], atol=1e-4, rtol=1e-4)
    if model(x[:, :17]).shape != (2, 17, 256):
        raise ValueError("short context unsupported")


@torch.no_grad()
def score(model, buf):
    # Each target byte is scored once. Reset context every 256 bytes, including the tail.
    n = len(buf) - 1
    total = 0.0
    for start in range(0, n, 32 * LENGTH):
        stop = min(n, start + 32 * LENGTH)
        xy = buf[start:stop + 1].long()
        pad = (start - stop) % LENGTH
        x = F.pad(xy[:-1], (0, pad)).view(-1, LENGTH)
        logits = model(x).float().reshape(-1, 256)[:stop-start]
        total += F.cross_entropy(logits, xy[1:], reduction="sum").item()
    return total / (n * math.log(2))


def main():
    params = json.loads(Path(os.environ["RL_PARAMS_FILE"]).read_text())
    budget = float(params["seconds"])
    seed = seed_for(os.environ["RL_EXPERIMENT_ID"])
    out = Path(os.environ["RL_ARTIFACT_DIR"])
    root = Path(os.environ["LM_DATA"])
    source = Path.cwd() / "train.py"
    train = module(source)
    buf = data(root / "train.bin")
    torch.manual_seed(seed)
    gen = torch.Generator(device="cuda").manual_seed(seed + 1)
    offsets = torch.arange(LENGTH + 1, device="cuda")
    torch.cuda.synchronize()
    start = time.monotonic()
    model = train.Model().cuda().train()
    count = sum(p.numel() for p in model.parameters())
    if not 10_000_000 <= count <= 30_000_000:
        raise ValueError(f"parameter count outside 10M to 30M: {count}")
    opt = train.optimizer(model)
    elapsed = time.monotonic() - start
    steps = seen = 0
    next_log = 0
    while elapsed < budget:
        starts = torch.randint(len(buf) - LENGTH, (train.BATCH, 1), generator=gen, device="cuda")
        xy = buf[starts + offsets].long()
        loss = float(train.step(model, opt, xy[:, :-1], xy[:, 1:], elapsed / budget))
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        if not math.isfinite(loss):
            raise ValueError("nonfinite training loss")
        steps += 1
        seen += xy[:, 1:].numel()
        if elapsed >= next_log:
            print(json.dumps(dict(seconds=round(elapsed, 2), steps=steps, bytes=seen, loss=loss)), flush=True)
            next_log += 10
    if not steps or elapsed > budget + max(2, budget * 0.01):
        raise ValueError(f"training clock overrun or no steps: {elapsed}")
    shutil.copyfile(source, out / "train.py")
    torch.save(model.state_dict(), out / "weights.pt")
    del opt, model, buf
    restored = train.Model().cuda()
    restored.load_state_dict(torch.load(out / "weights.pt", map_location="cpu", weights_only=True))
    restored.eval()
    check(restored, "cuda")
    val = data(root / "validation.bin")
    bpb = score(restored, val)
    if not math.isfinite(bpb):
        raise ValueError("nonfinite validation score")
    metrics = dict(val_bpb=bpb, correctness_passed=True, params=count, seed=seed, steps=steps,
                   train_seconds=elapsed, train_bytes=seen, bytes_per_sec=seen/elapsed,
                   validation_bytes=len(val)-1, peak_alloc_mb=torch.cuda.max_memory_allocated()/2**20)
    Path(os.environ["RL_METRICS_FILE"]).write_text(json.dumps(metrics, allow_nan=False))
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
