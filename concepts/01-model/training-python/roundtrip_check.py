"""Cross-language round trip: Python reads a weight file, the C++ tool reads the same file and prints hashes,
and the two must agree line by line. The C++ tool then rewrites the file with its own writer and Python reads that.
Usage: python roundtrip_check.py FILE.ncw /path/to/nc_weights_dump"""
import subprocess
import sys
import tempfile
import os

import numpy as np

from nc_model.weights_io import dump_lines, read_weights


def main(path, tool):
    meta, tensors = read_weights(path)
    py = dump_lines(meta, tensors)
    res = subprocess.run([tool, path], capture_output=True, text=True)
    cpp = [l for l in res.stdout.splitlines() if not l.startswith("shapes=")]
    shapes = [l for l in res.stdout.splitlines() if l.startswith("shapes=")]
    ok = True
    if res.returncode != 0 or shapes != ["shapes=ok"]:
        print("C++ loader or shape check failed:", res.stdout, res.stderr)
        ok = False
    if py != cpp:
        ok = False
        print("MISMATCH between Python and C++ views")
        for a, b in zip(py, cpp):
            if a != b:
                print("  py :", a)
                print("  c++:", b)
    with tempfile.TemporaryDirectory() as d:
        back = os.path.join(d, "back.ncw")
        r2 = subprocess.run([tool, path, "--rewrite", back], capture_output=True, text=True)
        if r2.returncode != 0:
            ok = False
            print("rewrite failed", r2.stderr)
        else:
            m2, t2 = read_weights(back)
            same = (set(t2) == set(tensors)) and all(np.array_equal(t2[k], tensors[k]) for k in tensors)
            same = same and all(np.array_equal(np.asarray(m2[k]), np.asarray(meta[k])) for k in meta)
            with open(path, "rb") as a, open(back, "rb") as b:
                same_bytes = a.read() == b.read()
            print(f"C++ rewrite read back by Python: tensors and header equal = {same}; file byte-identical = {same_bytes}")
            ok = ok and same and same_bytes
    print(f"{len(tensors)} tensors compared; {'OK' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
