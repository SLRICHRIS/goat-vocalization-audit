"""Sensitivity: one observed 350 ms high-energy segment from each recording, no padding."""

import argparse
import io
from concurrent.futures import ProcessPoolExecutor
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
from extract import load_it, load_uk, loadwav, out, work
from scipy import signal
from scipy.io import wavfile


def segment(item):
    meta, b = item
    sr, x, ch, bits = loadwav(b)
    if sr != 16000:
        x = signal.resample_poly(x, 16000 // gcd(sr, 16000), sr // gcd(sr, 16000))
    n = 5600
    if len(x) < n:
        raise ValueError("recording shorter than 350 ms")
    s = np.r_[0, np.cumsum(x * x)]
    start = int(np.argmax(s[n:] - s[:-n]))
    clip = x[start : start + n]
    buf = io.BytesIO()
    wavfile.write(buf, 16000, clip)
    return work((dict(**meta, start_sample_16k=start, end_sample_16k=start + n), buf.getvalue()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("zip", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    for tag, items in [("UK", load_uk()), ("IT", load_it(args.zip))]:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            ds = pd.DataFrame(ex.map(segment, items, chunksize=16))
        assert (ds.clip_s == 0.35).all()
        ds.to_csv(out / (tag + "_peak350.csv"), index=False)
        print(tag, len(ds), ds.f0_hz.count(), ds.praat_hz.count(), flush=True)
