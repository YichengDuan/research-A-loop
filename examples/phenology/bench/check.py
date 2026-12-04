from pathlib import Path
from run import check, load

if __name__ == "__main__":
    check(load(Path.cwd() / "model.py"))
