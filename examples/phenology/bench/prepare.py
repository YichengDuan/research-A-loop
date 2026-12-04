"""Snapshot public provisional PhenoCam records and Daymet V4 daily weather."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

ROSTER = "https://phenocam.nau.edu/api/roilists/?limit=2000"
DAYMET = "https://daymet.ornl.gov/single-pixel/api/data"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(url, dest):
    if dest.exists():
        return
    for i in range(4):
        try:
            with urlopen(url, timeout=100) as response:
                data = response.read()
            if not data or b"<html" in data[:500].lower():
                raise ValueError(f"Invalid data for {dest.name}")
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return
        except (HTTPError, URLError, TimeoutError, ValueError):
            if i == 3:
                raise
            time.sleep(2 ** (i + 1))


def sources(raw):
    fetch(ROSTER, raw / "roster.json")
    roster = json.loads((raw / "roster.json").read_text())
    if roster["next"]:
        raise ValueError("Incomplete roster")
    sites = {}
    for r in roster["results"]:
        site, lat, lon = r["site"], r["lat"], r["lon"]
        url = r["one_day_transition_dates"]
        if (r["roitype"] != "DB" or not (35 <= lat <= 50 and -100 <= lon <= -65)
                or r["first_date"] >= "2021" or not url or site == "harvard"):
            continue
        s = sites.setdefault(site, dict(lat=lat, lon=lon, rois={}, weather=(
            f"{DAYMET}?lat={lat}&lon={lon}&vars=tmax,tmin,dayl,prcp"
            "&start=1999-01-01&end=2023-12-31")))
        if (lat, lon) != (s["lat"], s["lon"]):
            raise ValueError(f"Site coordinates changed for {site}")
        s["rois"][r["roi_name"]] = url.replace("http://", "https://")
    return sites


def download(raw, sites):
    jobs = []
    for site, s in sites.items():
        jobs.extend((url, raw / (roi + ".csv")) for roi, url in s["rois"].items())
        jobs.append((s["weather"], raw / (site + ".weather.csv")))
    def get(job):
        try:
            fetch(*job)
        except Exception as exc:
            print(job[1].name, exc, flush=True)
            return False
        return True
    with ThreadPoolExecutor(3) as pool:
        ok = sum(pool.map(get, jobs))
    print(f"Downloaded or cached {ok}/{len(jobs)} files", flush=True)
    if ok != len(jobs):
        raise RuntimeError("Incomplete download. Retry with the same cache.")


def transitions(lines):
    events = defaultdict(list)
    for row in csv.DictReader(line for line in lines if not line.startswith("#")):
        if row["direction"] != "rising" or row["gcc_value"] != "gcc_mean":
            continue
        try:
            day, low, high = (date.fromisoformat(row["transition_25" + suffix])
                              for suffix in ("", "_lower_ci", "_upper_ci"))
        except ValueError:
            continue
        doy = day.timetuple().tm_yday
        if 2000 <= day.year <= 2023 and doy <= 181 and low <= day <= high and (high-low).days <= 21:
            events[day.year].append(doy)
    return {year: days[0] for year, days in events.items() if len(days) == 1}


def weather(lines):
    start = next(i for i, line in enumerate(lines) if line.startswith("year,yday,"))
    out = {}
    for r in csv.DictReader(lines[start:]):
        key = int(r["year"]), int(r["yday"])
        lo, hi, light, rain = (float(r[k]) for k in
                               ("tmin (deg c)", "tmax (deg c)", "dayl (s)", "prcp (mm/day)"))
        if key in out:
            raise ValueError(f"Duplicate Daymet date {key}")
        if -90 <= lo <= hi <= 65 and 0 <= light <= 86400 and 0 <= rain < 2000:
            out[key] = [(lo + hi) / 2, light / 3600, rain]
    return out


def group(lat, lon):
    block = f"{math.floor(lat/2)},{math.floor(lon/2)}"
    n = int(hashlib.sha256(("phenology-v1/" + block).encode()).hexdigest()[:8], 16)
    return block, n % 5 == 0, (n // 5) % 5


def split(spatial, year):
    if spatial:
        return "joint" if year >= 2021 else "space"
    return "time" if year >= 2021 else "dev"


def prepare(root):
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    sites = sources(raw)
    download(raw, sites)
    rows = []
    for site, s in sorted(sites.items()):
        by_year = defaultdict(list)
        for roi in s["rois"]:
            path = raw / (roi + ".csv")
            for year, day in transitions(path.read_text().splitlines()).items():
                by_year[year].append(day)
        w = weather((raw / (site + ".weather.csv")).read_text().splitlines())
        block, spatial, fold = group(s["lat"], s["lon"])
        for year, days in sorted(by_year.items()):
            keys = [(year-1, d) for d in range(275, 366)] + [(year, d) for d in range(1, 182)]
            if not all(k in w for k in keys):
                continue
            rows.append(dict(site=site, lat=s["lat"], lon=s["lon"], year=year, block=block,
                             fold=fold, split=split(spatial, year), day=median(days),
                             x=[w[k] for k in keys]))
    outputs = [root / "data/dev.json", root / "holdout/test.json"]
    for path, dev in zip(outputs, (True, False)):
        path.parent.mkdir(exist_ok=True)
        content = json.dumps([r for r in rows if (r["split"] == "dev") == dev], allow_nan=False)
        if path.exists() and path.read_text() != content:
            raise ValueError("Data changed. Use a fresh study root.")
        path.write_text(content)
    counts = {k: dict(rows=n, sites=len({r["site"] for r in rows if r["split"] == k}),
                      blocks=len({r["block"] for r in rows if r["split"] == k}))
              for k,n in Counter(r["split"] for r in rows).items()}
    manifest = dict(roster=ROSTER, sites=sites, counts=counts, hashes={
        str(p.relative_to(root)): digest(p) for p in [raw/"roster.json", *sorted(raw.glob("*.csv")), *outputs]})
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(counts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    prepare(ap.parse_args().root)
