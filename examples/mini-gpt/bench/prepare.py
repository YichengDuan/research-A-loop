"""Materialize the pinned WikiText-103 raw training and validation splits as UTF-8."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

import pyarrow.parquet as pq

REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
BASE = f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/{REV}/wikitext-103-raw-v1"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(root):
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    manifest = dict(source=BASE, files={})
    for split, count in (("train", 2), ("validation", 1)):
        out = root / (split + ".bin")
        tmp = out.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            for i in range(count):
                p = raw / f"{split}-{i:05d}-of-{count:05d}.parquet"
                if not p.exists():
                    part = p.with_suffix(".part")
                    with urllib.request.urlopen(f"{BASE}/{p.name}", timeout=120) as src, part.open("wb") as f:
                        shutil.copyfileobj(src, f)
                    part.replace(p)
                manifest["files"][p.name] = digest(p)
                for batch in pq.ParquetFile(p).iter_batches(columns=["text"]):
                    stream.write("".join(batch.column(0).to_pylist()).encode("utf-8"))
        if not tmp.stat().st_size:
            raise ValueError(f"empty split {split}")
        tmp.replace(out)
        manifest["files"][out.name] = digest(out)
        print(split, out.stat().st_size, "bytes", flush=True)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    prepare(parser.parse_args().directory)
