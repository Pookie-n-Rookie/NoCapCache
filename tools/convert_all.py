#!/usr/bin/env python3
"""Convert downloaded aggTrades zips into binary event files using the nc_convert tool.

Streams each zip's CSV straight into nc_convert (no extracted CSV on disk).
Layout: data/raw/SYMBOL/SYMBOL-aggTrades-DAY.zip -> data/events/SYMBOL/SYMBOL-DAY.nce

Usage (run where nc_convert was built, e.g. in WSL):
    python3 tools/convert_all.py --converter /root/nocapcache-build/concepts/00-foundations/data-pipeline/nc_convert
"""
import argparse
import concurrent.futures as cf
import subprocess
import sys
import zipfile
from pathlib import Path


def convert_one(converter: str, zpath: Path, out_dir: Path):
    sym = zpath.parent.name
    day = zpath.stem.split("-aggTrades-")[-1]
    out = out_dir / sym / f"{sym}-{day}.nce"
    if out.exists():
        return sym, day, "skipped", ""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".nce.part")
    try:
        with zipfile.ZipFile(zpath) as z:
            names = [n for n in z.namelist() if n.endswith(".csv")]
            if len(names) != 1:
                return sym, day, "FAILED", f"expected one csv in zip, found {len(names)}"
            p = subprocess.Popen([converter, sym, str(tmp)], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            with z.open(names[0]) as src:
                try:
                    while True:
                        chunk = src.read(1 << 20)
                        if not chunk:
                            break
                        p.stdin.write(chunk)
                except BrokenPipeError:
                    pass
            try:
                p.stdin.close()
            except BrokenPipeError:
                pass
            stdout = p.stdout.read().decode(errors="replace").strip()
            stderr = p.stderr.read().decode(errors="replace").strip()
            rc = p.wait()
    except (zipfile.BadZipFile, OSError) as e:
        tmp.unlink(missing_ok=True)
        return sym, day, "FAILED", str(e)
    if rc != 0:
        tmp.unlink(missing_ok=True)
        return sym, day, "FAILED", stdout or stderr
    tmp.rename(out)
    return sym, day, "ok", stdout


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--converter", required=True)
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/events")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    zips = sorted(Path(args.raw).glob("*/*-aggTrades-*.zip"))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {"ok": 0, "skipped": 0, "FAILED": 0}
    lines = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for sym, day, status, info in ex.map(lambda z: convert_one(args.converter, z, out_dir), zips):
            counts[status] += 1
            lines.append(f"{status:8} {sym} {day} {info}")
            if status == "FAILED":
                print(f"FAILED {sym} {day}: {info}", file=sys.stderr)
    (out_dir / "convert_report.txt").write_text("\n".join(lines) + "\n")
    print(f"converted {counts['ok']}, skipped {counts['skipped']}, failed {counts['FAILED']} of {len(zips)} zips")
    return 0 if counts["FAILED"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
