"""Generate from a trusted local artifact containing train.py and weights.pt."""
import argparse
from pathlib import Path

import torch
from run import module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--bytes", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.prompt:
        parser.error("supply a non-empty prompt")
    torch.set_num_threads(4)
    model = module(args.artifact / "train.py").Model()
    model.load_state_dict(torch.load(args.artifact / "weights.pt", map_location="cpu", weights_only=True))
    model.eval()
    torch.manual_seed(args.seed)
    ids = list(args.prompt.encode())
    with torch.no_grad():
        for _ in range(args.bytes):
            logits = model(torch.tensor([ids[-256:]]))[0, -1].float()
            ids.append(torch.multinomial(logits.softmax(0), 1).item())
    print(bytes(ids).decode(errors="replace"))


if __name__ == "__main__":
    main()
