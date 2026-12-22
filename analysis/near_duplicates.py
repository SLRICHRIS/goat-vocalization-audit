"""Whole-recording similarity check for the 361 OpenFARM goat WAVs.

Run from the project root with python analysis/near_duplicates.py
Requires numpy, scipy and pyarrow. Input: data/{train_raw,test_raw}.parquet.

For each pair maximize |sum_t x[t] y[t-lag]| over all integer lags after
centering each *whole* waveform and dividing each by its full L2 norm.
This penalizes tiny overlaps and is invariant to gain and polarity. Zero
extension for the FFT gives linear, not circular, correlation. A positive
lag means the peak of x is later relative to y.

Screen at 4000 Hz, re-check every score >= .70 plus the 50 largest scores
at 44100 Hz. At full rate flag >= .95 as potential whole-call near copies,
and .80 to < .95 for review. As an additional post-screening diagnostic,
scan the entire shorter signal against every length-matched window of the
longer signal using absolute Pearson correlation. Also recheck containment
scores >= .80 at 44.1 kHz and flag those >= .999 at that rate. These are
heuristic QC rules, not significance tests. This is not guaranteed to find
partial reuse, time scaling, pitch shifting, nonlinear edits, repeated bouts,
or matches lost in low-pass resampling. Waveform agreement cannot establish
whether calls are independent or which animal is making a sound.
"""

import csv
import io
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import fft, signal
from scipy.io import wavfile

RAW_SR, SCREEN_SR = 44100, 4000
SCREEN_MIN, REVIEW, FLAG, TOP = 0.70, 0.80, 0.95, 50
CONTAIN_SCREEN, CONTAIN_FLAG = 0.80, 0.999


def unit(samples):
    y = samples - samples.mean()
    scale = np.sqrt(np.sum(y * y))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Missing, invalid or constant audio")
    return y / scale


def load(folder):
    records = []
    for split in ("train_raw", "test_raw"):
        df = pq.read_table(
            folder / (split + ".parquet"),
            filters=[("species", "=", "Goat")],
            columns=["animal_id", "context_code", "audio", "audio_filename", "audio_sha256"],
        )
        for row in df.to_pylist():
            raw = row["audio"]["bytes"]
            if sha256(raw).hexdigest() != row["audio_sha256"]:
                raise ValueError("Invalid file hash for " + row["audio_filename"])
            sr, wave = wavfile.read(io.BytesIO(raw))
            if sr != RAW_SR or wave.ndim != 1:
                raise ValueError("Unexpected sample rate/channels")
            records.append(
                (
                    row["audio_filename"],
                    str(row["animal_id"]),
                    row["context_code"],
                    split,
                    wave.astype(float),
                )
            )
    return sorted(records, key=lambda r: (len(r[-1]), r[0]))


def contained_score(x, length, raw_correlation):
    """Every shorter signal fully contained in x. Scores for x and y unit-normalized.

    raw_correlation[k] is sum(x[k:k+length] * y). Since y has mean zero,
    subtracting the window mean from x does not change that dot product.
    """
    xs = np.r_[0.0, np.cumsum(x)]
    x2 = np.r_[0.0, np.cumsum(x * x)]
    variance_sums = x2[length:] - x2[:-length] - (xs[length:] - xs[:-length]) ** 2 / length
    corr = raw_correlation[: len(variance_sums)] / np.sqrt(np.maximum(variance_sums, 1e-12))
    lag = np.argmax(abs(corr))
    return float(corr[lag]), int(lag)


def screen(waves):
    n = len(waves)
    decimated = [unit(signal.resample_poly(x, SCREEN_SR, RAW_SR)) for x in waves]
    nfft = fft.next_fast_len(2 * max(map(len, decimated)) - 1, real=True)
    spectra = np.stack([fft.rfft(y, n=nfft, workers=1) for y in decimated])
    values = np.zeros((n, n))
    contained = np.zeros((n, n))
    size = np.array([len(x) for x in decimated])
    for i in range(1, n):
        x = decimated[i]
        xs = np.r_[0.0, np.cumsum(x)]
        x2 = np.r_[0.0, np.cumsum(x * x)]
        # Each chunk fits in a few MiB even on machines with many FFT threads.
        for j in range(0, i, 48):
            end = min(j + 48, i)
            products = spectra[j:end].conj() * spectra[i]
            xcorr = fft.irfft(products, n=nfft, axis=1, workers=1)
            values[i, j:end] = np.max(np.abs(xcorr), axis=1)
            for k in range(j, end):
                width = size[k]
                var_sum = x2[width:] - x2[:-width] - (xs[width:] - xs[:-width]) ** 2 / width
                contained[i, k] = np.max(
                    np.abs(xcorr[k - j, : len(var_sum)]) / np.sqrt(np.maximum(var_sum, 1e-12))
                )
    i, j = np.tril_indices(n, -1)
    return i, j, values[i, j], contained[i, j]


def main():
    out = Path("results")
    out.mkdir(exist_ok=True)
    rows = load(Path("data"))
    if len(rows) != 361 or len({r[0] for r in rows}) != 361:
        raise ValueError("This script targets the audited 361-file release")
    waves = [unit(r[-1]) for r in rows]
    i, j, scores, contained = screen(waves)
    assert len(scores) == len(rows) * (len(rows) - 1) // 2
    assert np.all(np.isfinite(scores)) and scores.max() <= 1 + 1e-10
    assert np.all(np.isfinite(contained)) and contained.max() <= 1 + 1e-8
    order = np.argsort(-scores, kind="stable")
    n_high = int((scores >= SCREEN_MIN).sum())
    checked = []
    for rank, k in enumerate(order, 1):
        if rank > max(TOP, n_high) and contained[k] < CONTAIN_SCREEN:
            continue
        a, b = i[k], j[k]
        cross = signal.correlate(waves[a], waves[b], mode="full", method="fft")
        peak = int(np.argmax(np.abs(cross)))
        lag = peak - len(waves[b]) + 1
        val = float(abs(cross[peak]))
        # Confirm the selected lag by direct scalar products, independent of FFT.
        start_x, start_y = max(0, lag), max(0, -lag)
        n = min(len(waves[a]) - start_x, len(waves[b]) - start_y)
        direct = np.sum(waves[a][start_x : start_x + n] * waves[b][start_y : start_y + n])
        assert np.isclose(cross[peak], direct, rtol=1e-10, atol=1e-10)
        width = len(waves[b])
        c, offset = contained_score(waves[a], width, cross[width - 1 :])
        ref = np.corrcoef(waves[a][offset : offset + width], waves[b])[0, 1]
        assert np.isclose(c, ref, rtol=1e-8, atol=1e-8)
        rec = dict(
            screen_rank=rank,
            screen_abs_corr=float(scores[k]),
            original_abs_corr=val,
            original_lag_samples=lag,
            original_lag_ms=lag * 1000 / RAW_SR,
            polarity=int(np.sign(cross[peak])),
            whole_flag="potential_copy"
            if val >= FLAG
            else "review"
            if val >= REVIEW
            else "below_review",
            screen_containment_abs_r=float(contained[k]),
            containment_pearson_r=ref,
            contained_samples=width,
            contained_duration_s=width / RAW_SR,
            start_in_file_a_samples=offset,
            contained_flag=int(abs(ref) >= CONTAIN_FLAG),
        )
        for key, idx in [("a", a), ("b", b)]:
            rec.update(
                {
                    name + "_" + key: v
                    for name, v in zip(("file", "animal_id", "context", "split"), rows[idx][:4])
                }
            )
        checked.append(rec)
    checked.sort(key=lambda x: -x["original_abs_corr"])
    with (out / "UK_near_duplicates.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(checked[0]))
        writer.writeheader()
        writer.writerows(checked)
    summary = dict(
        calls=len(rows),
        pairs_screened=len(scores),
        screen_sr_hz=SCREEN_SR,
        original_sr_hz=RAW_SR,
        coarse_cutoff=SCREEN_MIN,
        pairs_at_or_above_cutoff=n_high,
        minimum_rechecks=TOP,
        original_rate_checks=len(checked),
        original_review_cutoff=REVIEW,
        original_flag_cutoff=FLAG,
        original_review_only=sum(c["whole_flag"] == "review" for c in checked),
        original_potential_copies=sum(c["whole_flag"] == "potential_copy" for c in checked),
        full_containment_screen_cutoff=CONTAIN_SCREEN,
        full_containment_screen_hits=int((contained >= CONTAIN_SCREEN).sum()),
        full_containment_flag_cutoff=CONTAIN_FLAG,
        full_containment_hits=sum(c["contained_flag"] for c in checked),
        flagged_contained_pairs=[c for c in checked if c["contained_flag"]],
        screen_abs_corr={str(p): float(np.percentile(scores, p)) for p in [50, 95, 99, 99.9, 100]},
        highest_rechecked_pair=checked[0],
        note="Only the screened candidates were rechecked at full sample rate. "
        "For containment, file B is aligned to a same-length interval of A. "
        "The containment test was added after inspecting whole-signal scores. Partial reuse, "
        "time-stretched or pitch-modified copies and shared bouts can evade this check.",
    )
    result = json.dumps(summary, indent=2, allow_nan=False)
    (out / "UK_near_duplicates.json").write_text(result + "\n", encoding="utf8")
    print(result)


if __name__ == "__main__":
    main()
