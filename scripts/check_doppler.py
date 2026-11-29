"""Colour-Doppler content of the KMVE frames (rebuttal R3-C2).

A frame counts as colour Doppler when pixels whose RGB channel spread exceeds 40 cover more than 1% of it.
  python scripts/check_doppler.py --kmve $KMVE                       # per-organ frame counts
  python scripts/check_doppler.py --kmve $KMVE --per-study out.json  # {uid: has a Doppler frame} for analysis.py
Only the frames listed in the official KMVE split files are counted.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "uttar"))
from data import load_cases


def is_doppler(path, spread=40, frac=0.01):
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)
    return bool(((a.max(2) - a.min(2)) > spread).mean() > frac)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kmve", required=True)
    ap.add_argument("--per-study", default="")
    args = ap.parse_args()
    frames, colour, study = Counter(), Counter(), {}
    for c in load_cases(args.kmve):
        flags = [is_doppler(p) for p in c["paths"]]
        frames[c["organ"]] += len(flags); colour[c["organ"]] += sum(flags)
        study[c["uid"]] = any(flags)
    for o in frames:
        print(f"{o}: {frames[o]} frames, {colour[o]} colour Doppler ({100 * colour[o] / frames[o]:.1f}%)")
    tot, col = sum(frames.values()), sum(colour.values())
    print(f"All: {tot} frames, {col} colour Doppler ({100 * col / tot:.1f}%); grey-scale {100 - 100 * col / tot:.1f}%")
    if args.per_study:
        Path(args.per_study).write_text(json.dumps(study))


if __name__ == "__main__":
    main()
