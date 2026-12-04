"""Time the same complete development search on CPU and CUDA after warm-up."""
import argparse
import json
from pathlib import Path
from statistics import median
import time

import torch
from run import HERE, evaluate, load


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dev", type=Path)
    args = ap.parse_args()
    rows = json.loads(args.dev.read_text())
    model = load(HERE / "gdd.py")
    torch.set_num_threads(2)
    results = dict(cpu=[], cuda=[])
    errors = []
    for i in range(4):
        predictions = {}
        for device in (("cpu", "cuda") if i % 2 else ("cuda", "cpu")):
            start = time.perf_counter()
            metrics, records = evaluate(model, rows, 12000, device)
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if i:
                results[device].append(elapsed)
            predictions[device] = [r["pred"] for r in records]
        errors.append(max(abs(a-b) for a,b in zip(predictions["cpu"], predictions["cuda"])))
    print(json.dumps(dict(seconds=results, max_prediction_difference_days=errors,
                          cpu_threads=torch.get_num_threads(), gpu=torch.cuda.get_device_name(),
                          torch=torch.__version__, seed=12000, mae_days_cuda=metrics["mae_days"],
                          speedup=median(results["cpu"])/median(results["cuda"])), indent=2))


if __name__ == "__main__":
    main()
