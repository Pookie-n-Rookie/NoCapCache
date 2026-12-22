#!/usr/bin/env python3
"""Download Binance public USD-M futures aggTrades files, politely, with checksum verification.

Data: https://data.binance.vision (CC BY-NC-SA 4.0 plus the Binance Vision dataset terms).
Raw files are for local use only and must never be committed or redistributed.

Usage:
    python tools/download_data.py --start 2023-06-01 --end 2023-06-07 --out data/raw

Politeness: one connection, a short pause between files, a retry limit, and no attempt to
get around any limit. Standard library only.
"""
import argparse
import datetime as dt
import hashlib
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://data.binance.vision/data/futures/um/daily/aggTrades"
HEADERS = {"User-Agent": "nocapcache-downloader/0.1"}


def fetch(url: str, dest: Path, retries: int = 3) -> bool:
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            if e.code in (429, 418, 403):
                print(f"  rate limited or refused ({e.code}); stopping to stay polite", file=sys.stderr)
                sys.exit(3)
            time.sleep(2 * attempt)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(2 * attempt)
    return False


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verified(zip_path: Path, sum_path: Path) -> bool:
    if not (zip_path.exists() and sum_path.exists()):
        return False
    want = sum_path.read_text().split()[0].strip().lower()
    return sha256(zip_path) == want


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--symbols", default="tools/symbols.txt")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--pause", type=float, default=0.15, help="seconds between requests")
    args = ap.parse_args()

    symbols = [s.strip() for s in Path(args.symbols).read_text().split() if s.strip()]
    d0 = dt.date.fromisoformat(args.start)
    d1 = dt.date.fromisoformat(args.end)
    days = [d0 + dt.timedelta(days=i) for i in range((d1 - d0).days + 1)]
    out = Path(args.out)

    total = len(symbols) * len(days)
    done = bad = skipped = 0
    for sym in symbols:
        (out / sym).mkdir(parents=True, exist_ok=True)
        for d in days:
            name = f"{sym}-aggTrades-{d.isoformat()}.zip"
            z = out / sym / name
            c = out / sym / (name + ".CHECKSUM")
            if verified(z, c):
                skipped += 1
                continue
            ok = fetch(f"{BASE}/{sym}/{name}", z)
            time.sleep(args.pause)
            ok = ok and fetch(f"{BASE}/{sym}/{name}.CHECKSUM", c)
            time.sleep(args.pause)
            if ok and verified(z, c):
                done += 1
            else:
                bad += 1
                print(f"  FAILED or missing: {name}", file=sys.stderr)
                z.unlink(missing_ok=True)
        print(f"{sym}: ok so far {done}, skipped {skipped}, failed {bad}, of {total}", flush=True)
    print(f"finished: downloaded {done}, already present {skipped}, failed {bad}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
