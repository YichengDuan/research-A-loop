from pathlib import Path

import torch
from run import check, module

if __name__ == "__main__":
    torch.set_num_threads(2)
    model = module(Path.cwd() / "train.py").Model().eval()
    check(model, "cpu")
