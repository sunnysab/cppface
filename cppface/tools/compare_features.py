#!/usr/bin/env python3
"""
Compare two identities in faces/features_antelopev2.bin (default) and print cosine similarity.

Usage:
  python tools/compare_features.py --name1 sab --name2 unknown_46 [--bin ../faces/features_antelopev2.bin]
"""
import argparse
import math
import struct
import sys
from pathlib import Path


def load_vecs(bin_path):
    vecs = {}
    with open(bin_path, "rb") as f:
        if f.read(4) != b"FTDB":
            raise RuntimeError("Bad magic")
        ver, = struct.unpack("<I", f.read(4))
        cnt, = struct.unpack("<I", f.read(4))
        for _ in range(cnt):
            nlen, = struct.unpack("<I", f.read(4))
            name = f.read(nlen).decode()
            feat = struct.unpack("<512f", f.read(4 * 512))
            vecs[name] = feat
    return vecs


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb + 1e-9)


def main():
    ap = argparse.ArgumentParser(description="Compare two stored face embeddings.")
    ap.add_argument("--name1", required=True)
    ap.add_argument("--name2", required=True)
    ap.add_argument("--bin", default="../faces/features_antelopev2.bin")
    args = ap.parse_args()

    bin_path = Path(args.bin)
    vecs = load_vecs(bin_path)
    if args.name1 not in vecs or args.name2 not in vecs:
        missing = [n for n in (args.name1, args.name2) if n not in vecs]
        print("Missing:", ", ".join(missing))
        sys.exit(1)
    sim = cosine(vecs[args.name1], vecs[args.name2])
    print(f"cosine similarity {args.name1} vs {args.name2}: {sim:.6f}")


if __name__ == "__main__":
    main()
