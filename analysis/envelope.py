"""Supplementary envelope measurement on original 350-ms peak-energy segments.
The band is inspired by human roughness research (Arnal et al. 2015).
This descriptor is not perceptual roughness or evidence of arousal in goats.
"""

import sys
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
from extract import load_it, load_uk, loadwav, out
from scipy import signal


def main():
    rows = []
    for db, items in [("UK", load_uk()), ("IT", load_it(Path(sys.argv[1])))]:
        s = pd.read_csv(out / (db + "_peak350.csv")).set_index("file")
        for m, b in items:
            sr, x, _, _ = loadwav(b)
            if sr != 16000:
                x = signal.resample_poly(x, 16000 // gcd(16000, sr), sr // gcd(16000, sr))
            i = int(s.loc[m["file"], "start_sample_16k"])
            x = x[i : i + 5600]
            env = np.abs(signal.hilbert(x - x.mean()))
            f, p = signal.periodogram(env, fs=16000, window="hann", detrend="constant")
            fast = p[(f >= 30) & (f <= 150)].sum() / p[(f >= 2) & (f <= 200)].sum()
            rows.append(dict(study=db, **m, fast_AM_share=fast))
    d = pd.DataFrame(rows)
    d.to_csv(out / "envelope_350ms.csv", index=False)
    assert len(d) == 4508 and d.fast_AM_share.between(0, 1).all()
    d.groupby(["study", "context"]).fast_AM_share.agg(["count", "median", "mean"]).to_csv(
        out / "envelope_summary.csv"
    )


if __name__ == "__main__":
    main()
